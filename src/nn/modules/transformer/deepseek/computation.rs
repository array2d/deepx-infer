use super::experts::{ACTIVE, COUNT, ExpertTile, INTERMEDIATE, WIDTH};
use super::{dspark, structure::RoutedPrecision};
use crate::{
    nn::modules::linear::float8::{Plan, project_grouped_float8},
    storage::{
        DeviceMapping,
        cuda_memory::{self, DeviceBuffer, check},
    },
};
use anyhow::{Context, Result, ensure};

pub(super) use crate::rwkernel::quantize_vector;
use crate::rwkernel::{
    gate_expert, project_grouped_down, project_grouped_gate_up, project_router,
    project_tiled_experts_bfloat16_16, project_tiled_experts_bfloat16_32, sum_experts,
};

fn route_words(assignments: usize) -> usize {
    let groups = |rows| (COUNT.min(assignments) + assignments.div_ceil(rows)) * (rows + 1);
    let words = groups(16).max(groups(32));
    #[cfg(feature = "experts-64")]
    let words = words.max(groups(64));
    (assignments + 1) * 3 + words.div_ceil(2)
}

pub(super) struct ExpertWorkspace<const ROUTES: usize = ACTIVE> {
    device: i32,
    pub(super) records: DeviceBuffer<u64>,
    pub(super) indices: DeviceBuffer<i32>,
    pub(super) endpoints: DeviceBuffer<u64>,
    pub(super) input: DeviceBuffer<u16>,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    activated: DeviceBuffer,
    partial: DeviceBuffer,
    pub(super) sum: DeviceBuffer,
}

impl<const ROUTES: usize> ExpertWorkspace<ROUTES> {
    pub(super) fn new(device: i32, batch: usize) -> Result<Self> {
        Self::allocate(device, batch, batch * ROUTES)
    }

    fn allocate(device: i32, batch: usize, activation_rows: usize) -> Result<Self> {
        cuda_memory::select(device)?;
        let assignments = batch * ROUTES;
        Ok(Self {
            device,
            records: DeviceBuffer::new(route_words(assignments))?,
            indices: DeviceBuffer::new(batch * ACTIVE)?,
            endpoints: DeviceBuffer::new(batch * 8 * 2)?,
            input: DeviceBuffer::new(batch * WIDTH)?,
            gate: DeviceBuffer::new(activation_rows * INTERMEDIATE)?,
            up: DeviceBuffer::new(activation_rows * INTERMEDIATE)?,
            activated: DeviceBuffer::new(activation_rows * INTERMEDIATE)?,
            partial: DeviceBuffer::new(assignments * WIDTH)?,
            sum: DeviceBuffer::new(batch * WIDTH)?,
        })
    }

    pub(super) fn reserve(&mut self, batch: usize, activation_rows: usize) -> Result<()> {
        if batch * WIDTH > self.input.size {
            *self = Self::allocate(self.device, batch, activation_rows)?;
        }
        Ok(())
    }

    pub(super) fn scores(
        &mut self,
        weights: &DeviceMapping,
        input: &DeviceBuffer,
        batch: usize,
    ) -> Result<&DeviceBuffer> {
        cuda_memory::select(self.device)?;
        ensure!(batch * WIDTH <= input.size, "router input length");
        let offset = weights
            .elements()
            .checked_sub(WIDTH * COUNT)
            .context("router weights")?;
        check(unsafe {
            project_router(
                weights.address().add(offset),
                input.address,
                self.sum.address,
                batch.try_into()?,
            )
        })?;
        Ok(&self.sum)
    }

    fn activate(&mut self, count: i32, shared: bool) -> Result<()> {
        check(unsafe {
            gate_expert(
                self.gate.address,
                self.up.address,
                self.records.address,
                self.activated.address,
                count,
                shared.into(),
            )
        })
    }

    pub(super) fn shared(
        &mut self,
        weights: &DeviceMapping,
        offset: usize,
        batch: usize,
        plan: &Plan,
    ) -> Result<()> {
        self.shared_inner(
            weights,
            offset,
            batch,
            plan,
            #[cfg(feature = "prefill-cublas")]
            None,
        )
    }

    #[cfg(feature = "prefill-cublas")]
    pub(super) fn packed_shared(&self, plan: &Plan, batch: usize) -> Result<bool> {
        Ok(batch >= 1024
            && batch % 128 == 0
            && matches!(plan.kernel(INTERMEDIATE, WIDTH, 1, batch), (1.., 0))
            && matches!(plan.kernel(WIDTH, INTERMEDIATE, 1, batch), (1.., 0))
            && cuda_memory::compute_capability(self.device)? == 80)
    }

    pub(super) fn shared_inner(
        &mut self,
        weights: &DeviceMapping,
        offset: usize,
        batch: usize,
        plan: &Plan,
        #[cfg(feature = "prefill-cublas")] cache: Option<(
            &crate::storage::cuda_graph::Recording,
            &super::prefill::Prefill,
            bool,
        )>,
    ) -> Result<()> {
        measure!("shared_expert");
        let elements = WIDTH * INTERMEDIATE;
        let stride = elements + elements / 1024;
        ensure!(
            offset + 3 * stride <= weights.bytes(),
            "shared expert range"
        );
        #[cfg(feature = "prefill-cublas")]
        let packed = cache.is_some_and(|(_, _, packed)| packed);
        let projection = |part: usize,
                          input: &DeviceBuffer,
                          output: &DeviceBuffer,
                          rows: usize,
                          columns: usize| {
            let weight = weights
                .address()
                .cast::<u8>()
                .wrapping_add(offset + part * stride);
            let scale = weight.wrapping_add(elements);
            #[cfg(feature = "prefill-cublas")]
            if let Some((recording, cache, _)) = cache
                && batch >= 1024
            {
                let (minimum, narrow) = plan.kernel(rows, columns, 1, batch);
                let mut chain = crate::storage::cuda_graph::KernelChain {
                    graph: recording.graph,
                    previous: recording.last(),
                };
                if minimum > 0
                    && narrow == 0
                    && cache.append(
                        &mut chain,
                        "shared",
                        weight,
                        scale,
                        input.address,
                        output.address,
                        rows as i32,
                        columns as i32,
                        batch as i32,
                        1,
                        packed,
                        packed && part != 1,
                    )?
                {
                    recording.resume(chain.previous);
                    return Ok(());
                }
            }
            #[cfg(feature = "prefill-cublas")]
            ensure!(!packed, "packed shared expert requires BF16 projections");
            check(unsafe {
                project_grouped_float8(
                    weight,
                    scale,
                    input.address,
                    output.address,
                    rows as i32,
                    columns as i32,
                    1,
                    batch as i32,
                    plan.kernel(rows, columns, 1, batch).0,
                )
            })
        };
        projection(0, &self.sum, &self.gate, INTERMEDIATE, WIDTH)?;
        projection(2, &self.sum, &self.up, INTERMEDIATE, WIDTH)?;
        #[cfg(feature = "prefill-cublas")]
        if let Some((recording, _, _)) = cache.filter(|_| packed) {
            let mut last = recording.last();
            check(unsafe {
                super::prefill::append_pack_activations(
                    recording.graph,
                    &mut last,
                    self.gate.address.cast(),
                    self.up.address.cast(),
                    self.activated.address.cast(),
                    (batch * INTERMEDIATE).try_into()?,
                )
            })?;
            recording.resume(last);
            return projection(1, &self.activated, &self.sum, WIDTH, INTERMEDIATE);
        }
        self.activate(batch.try_into()?, true)?;
        projection(1, &self.activated, &self.sum, WIDTH, INTERMEDIATE)
    }

    pub(super) fn destinations(&self) -> [u64; 6] {
        [
            self.records.address as u64,
            self.indices.address as u64,
            self.endpoints.address as u64,
            self.input.address as u64,
            self.sum.address as u64,
            self.partial.address as u64,
        ]
    }

    pub(super) fn project_routes(
        &mut self,
        batch: usize,
        tile: ExpertTile,
        _packed_rows: bool,
        precision: RoutedPrecision,
    ) -> Result<()> {
        measure!("routed_experts");
        const { assert!(ROUTES == dspark::ROUTES || ROUTES == ACTIVE) }
        let assignments = batch * ROUTES;
        let count = assignments.try_into()?;
        let project = match (precision, tile) {
            (RoutedPrecision::W4A16, ExpertTile::Scalar) => crate::rwkernel::project_a16_scalar,
            (RoutedPrecision::W4A16, ExpertTile::Rows16) => crate::rwkernel::project_a16_16,
            (RoutedPrecision::W4A16, ExpertTile::Rows32) => crate::rwkernel::project_a16_32,
            #[cfg(feature = "experts-64")]
            (RoutedPrecision::W4A16, ExpertTile::Rows64) if _packed_rows => {
                crate::rwkernel::project_packed_a16_64
            }
            #[cfg(feature = "experts-64")]
            (RoutedPrecision::W4A16, ExpertTile::Rows64) => crate::rwkernel::project_a16_64,
            (RoutedPrecision::Checkpoint, ExpertTile::Scalar) => return self.project_scalar(count),
            (RoutedPrecision::Checkpoint, ExpertTile::Rows16) => project_tiled_experts_bfloat16_16,
            (RoutedPrecision::Checkpoint, ExpertTile::Rows32) => project_tiled_experts_bfloat16_32,
            #[cfg(feature = "experts-64")]
            (RoutedPrecision::Checkpoint, ExpertTile::Rows64) if _packed_rows => {
                crate::rwkernel::project_packed_64
            }
            #[cfg(feature = "experts-64")]
            (RoutedPrecision::Checkpoint, ExpertTile::Rows64) => {
                crate::rwkernel::project_tiled_experts_bfloat16_64
            }
        };
        check(unsafe {
            project(
                self.records.address,
                self.input.address,
                self.gate.address.cast(),
                self.up.address.cast(),
                self.activated.address.cast(),
                self.partial.address,
                count,
            )
        })
    }

    fn project_scalar(&mut self, count: i32) -> Result<()> {
        check(unsafe {
            project_grouped_gate_up(
                self.records.address,
                self.input.address,
                self.gate.address,
                self.up.address,
                count,
            )
        })?;
        self.activate(count, false)?;
        check(unsafe {
            project_grouped_down(
                self.records.address,
                self.activated.address,
                self.partial.address,
                count,
            )
        })
    }

    pub(super) fn reduce(
        &mut self,
        batch: usize,
        shared: bool,
        tile: ExpertTile,
        precision: RoutedPrecision,
    ) -> Result<()> {
        self.project_routes(batch, tile, false, precision)?;
        check(unsafe {
            sum_experts(
                self.partial.address,
                self.indices.address,
                self.sum.address,
                (batch * ROUTES).try_into()?,
                batch.try_into()?,
                shared.into(),
            )
        })
    }
}

#[test]
fn route_words_cover_each_expert_tail() {
    for batch in 1..=16384 {
        let assignments = batch * ACTIVE;
        let available = (route_words(assignments) - (assignments + 1) * 3) * 2;
        for rows in [
            16,
            32,
            #[cfg(feature = "experts-64")]
            64,
        ] {
            for experts in 1..=COUNT.min(assignments) {
                let tiles = experts + (assignments - experts) / rows;
                assert!(tiles * (rows + 1) <= available);
            }
        }
    }
}

#[cfg(all(test, feature = "experts-64"))]
#[test]
fn routed_tile64_matches_tile32_with_partial_group() -> Result<()> {
    cuda_memory::select(0)?;
    if cuda_memory::compute_capability(0)? != 80 {
        return Ok(());
    }
    // In tile order: one full pair, two full tiles with different weights,
    // and an unpaired tail. Reverse the record order to test both index lists.
    const M: usize = 4 * 64 + 9;
    const MATRIX: usize = INTERMEDIATE * WIDTH;
    const STRIDE: usize = MATRIX * 17 / 32;
    let mut w = DeviceBuffer::<u8>::new(6 * STRIDE)?;
    let mut x = DeviceBuffer::<u16>::new(M * WIDTH)?;
    let mut state = 21u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as u8
    };
    w.upload(
        0,
        &(0..w.size)
            .map(|i| {
                if i % STRIDE < MATRIX / 2 {
                    next()
                } else {
                    116 + next() % 10
                }
            })
            .collect::<Vec<_>>(),
    )?;
    x.upload(
        0,
        &(0..x.size)
            .map(|_| half::bf16::from_f32((next() as f32 - 128.) / 128.).to_bits())
            .collect::<Vec<_>>(),
    )?;
    let run = |tile: usize, capacity: usize| -> Result<_> {
        let mut table = vec![0u64; route_words(capacity)];
        table[0] = M as u64;
        table[1] = M.div_ceil(tile) as u64;
        for i in 0..M {
            let expert = usize::from(M - 1 - i >= 3 * 64);
            table[3 * i + 3] = w.address.wrapping_add(expert * 3 * STRIDE) as u64;
            table[3 * i + 4] = ((i * 37) % M) as u64;
            table[3 * i + 5] = (0.25f32 + (i % 4) as f32 / 16.).to_bits() as u64;
        }
        let slots: &mut [i32] = bytemuck::cast_slice_mut(&mut table[(capacity + 1) * 3..]);
        for i in 0..M {
            let base = i / tile * (tile + 1);
            slots[base] += 1;
            slots[base + i % tile + 1] = (M - i) as i32;
        }
        let mut records = DeviceBuffer::<u64>::new(table.len())?;
        records.upload(0, &table)?;
        let gate = DeviceBuffer::<u16>::new(M * INTERMEDIATE)?;
        let up = DeviceBuffer::<u16>::new(M * INTERMEDIATE)?;
        let activated = DeviceBuffer::<u16>::new(M * INTERMEDIATE)?;
        let result = DeviceBuffer::<f32>::new(M * WIDTH)?;
        let project = if tile == 64 {
            crate::rwkernel::project_tiled_experts_bfloat16_64
        } else {
            project_tiled_experts_bfloat16_32
        };
        check(unsafe {
            project(
                records.address,
                x.address,
                gate.address,
                up.address,
                activated.address,
                result.address,
                capacity as i32,
            )
        })?;
        if tile == 64 {
            let packed = DeviceBuffer::<f32>::new(M * WIDTH)?;
            check(unsafe {
                crate::rwkernel::project_packed_64(
                    records.address,
                    x.address,
                    gate.address,
                    up.address,
                    activated.address,
                    packed.address,
                    capacity as i32,
                )
            })?;
            let bytes = packed.download(packed.size)?;
            let codes: &[u16] = bytemuck::cast_slice(&bytes);
            for (i, value) in result.download(result.size)?.into_iter().enumerate() {
                assert_eq!(
                    value,
                    half::bf16::from_bits(codes[i / WIDTH * WIDTH * 2 + i % WIDTH]).to_f32(),
                    "packed output {i}"
                );
            }
            let actual = DeviceBuffer::<f32>::new(M * WIDTH)?;
            let reference = DeviceBuffer::<f32>::new(M * WIDTH)?;
            let addresses = |source: *mut f32| -> Result<_> {
                let mut host = vec![0u64; M * 7];
                for j in 0..M {
                    host[j * 7] = result.address.wrapping_add(j * WIDTH) as u64;
                    for k in 0..6 {
                        host[j * 7 + k + 1] = source.wrapping_add((j + 5 * k) % M * WIDTH) as u64
                            | [0, 0, 1, 2, 2, 7][k];
                    }
                }
                let mut buffer = DeviceBuffer::<u64>::new(host.len())?;
                buffer.upload(0, &host)?;
                Ok(buffer)
            };
            let a = addresses(result.address)?;
            let b = addresses(packed.address)?;
            for rank in 0..8 {
                unsafe {
                    check(crate::rwkernel::combine_balanced(
                        a.address,
                        reference.address,
                        M as i32,
                        8,
                        rank,
                    ))?;
                    check(crate::rwkernel::combine_packed_64(
                        b.address,
                        actual.address,
                        M as i32,
                        rank,
                    ))?;
                }
            }
            for (i, (x, y)) in reference
                .download(reference.size)?
                .into_iter()
                .zip(actual.download(actual.size)?)
                .enumerate()
            {
                assert_eq!(x, y, "combine {i}");
            }
        }
        Ok((
            gate.download(gate.size)?,
            up.download(up.size)?,
            activated.download(activated.size)?,
            result.download(result.size)?,
        ))
    };
    let expected = run(32, M)?;
    let single = run(64, M)?;
    // The graph is sized for the full batch, with only M assignments on this rank.
    let actual = run(64, 16384 * ACTIVE)?;
    assert!(single == actual, "paired and single tile results differ");
    for (label, a, b) in [
        ("gate", &expected.0, &actual.0),
        ("up", &expected.1, &actual.1),
        ("activation", &expected.2, &actual.2),
    ] {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x, y, "{label} index {i}");
        }
    }
    for (i, (x, y)) in expected.3.iter().zip(actual.3.iter()).enumerate() {
        assert_eq!(x, y, "down index {i}");
    }
    Ok(())
}

#[test]
fn routed_a16_preserves_bf16_at_both_projection_inputs() -> Result<()> {
    use crate::rwkernel::{distribute_channels, distribute_channels_a16};
    use half::bf16;
    cuda_memory::select(0)?;
    if cuda_memory::compute_capability(0)? != 80 {
        return Ok(());
    }

    // A single nonzero FP4 weight (1.0) per output reads channel zero.
    // 137/128 survives BF16 but would be rounded on the dynamic FP8 path.
    const X: f32 = 137. / 128.;
    const STRIDE: usize = INTERMEDIATE * WIDTH * 17 / 32;
    let mut bytes = vec![0u8; STRIDE * 3];
    for (w, columns) in bytes
        .chunks_exact_mut(STRIDE)
        .zip([WIDTH, INTERMEDIATE, WIDTH])
    {
        let (codes, scales) = w.split_at_mut(WIDTH * INTERMEDIATE / 2);
        scales.fill(127);
        for row in codes.chunks_exact_mut(columns / 2) {
            row[0] = 2;
        }
    }
    let mut weights = DeviceBuffer::new(bytes.len())?;
    weights.upload(0, &bytes)?;
    let mut input = DeviceBuffer::new(WIDTH)?;
    input.upload(0, &[X; WIDTH])?;
    let mut work = ExpertWorkspace::<ACTIVE>::new(0, 1)?;
    work.endpoints
        .upload(0, &[work.input.address as u64, work.sum.address as u64])?;
    let distribute = |a16| {
        let kernel = if a16 {
            distribute_channels_a16
        } else {
            distribute_channels
        };
        check(unsafe { kernel(input.address, work.endpoints.address, 1, 1, 0) })
    };
    distribute(false)?;
    let shared = work.sum.download(WIDTH)?;
    assert_ne!(shared[0], X);
    distribute(true)?;
    assert_eq!(work.sum.download(WIDTH)?, shared);
    assert!(
        work.input
            .download(WIDTH)?
            .iter()
            .all(|&x| bf16::from_bits(x).to_f32() == X)
    );

    let expected = bf16::from_f32(0.5 * (X / (1. + (-X).exp())) * X);
    let mut table = vec![0u64; route_words(ACTIVE)];
    table[..6].copy_from_slice(&[1, 1, 0, weights.address as u64, 0, 0.5f32.to_bits() as u64]);
    let tile: &mut [i32] = bytemuck::cast_slice_mut(&mut table[(ACTIVE + 1) * 3..]);
    tile[..2].copy_from_slice(&[1, 1]);
    work.records.upload(0, &table)?;
    for (tile, packed) in [
        (ExpertTile::Scalar, false),
        (ExpertTile::Rows16, false),
        (ExpertTile::Rows32, false),
        #[cfg(feature = "experts-64")]
        (ExpertTile::Rows64, false),
        #[cfg(feature = "experts-64")]
        (ExpertTile::Rows64, true),
    ] {
        work.partial.upload(0, &[f32::NAN; WIDTH])?;
        work.activated.upload(0, &[f32::NAN; INTERMEDIATE / 2])?;
        work.project_routes(1, tile, packed, RoutedPrecision::W4A16)?;
        let activated = work.activated.download(INTERMEDIATE / 2)?;
        for &value in bytemuck::cast_slice::<_, u16>(&activated) {
            assert_eq!(value, expected.to_bits(), "{tile:?} gated input");
        }
        let result = work.partial.download(WIDTH)?;
        if packed {
            for &value in bytemuck::cast_slice::<_, u16>(&result)[..WIDTH].iter() {
                assert_eq!(value, expected.to_bits(), "{tile:?} packed output");
            }
        } else {
            for value in result {
                assert_eq!(value, expected.to_f32(), "{tile:?} output");
            }
        }
    }
    Ok(())
}

#[test]
fn grouped_decode_preserves_scalar_reduction_order() -> Result<()> {
    cuda_memory::select(0)?;
    if cuda_memory::compute_capability(0)? != 80 {
        return Ok(());
    }
    const BATCH: usize = 64;
    const CAPACITY: usize = BATCH * ACTIVE;
    const MATRIX: usize = INTERMEDIATE * WIDTH;
    const STRIDE: usize = MATRIX * 17 / 32;
    let mut weights = DeviceBuffer::<u8>::new(3 * STRIDE)?;
    let mut state = 123u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as u8
    };
    weights.upload(
        0,
        &(0..weights.size)
            .map(|i| {
                if i % STRIDE < MATRIX / 2 {
                    next()
                } else {
                    116 + next() % 16
                }
            })
            .collect::<Vec<_>>(),
    )?;
    let mut workspace = ExpertWorkspace::<ACTIVE>::new(0, BATCH)?;
    workspace.input.upload(
        0,
        &(0..BATCH * WIDTH)
            .map(|_| half::bf16::from_f32((next() as f32 - 128.) / 128.).to_bits())
            .collect::<Vec<_>>(),
    )?;

    // Mix non-adjacent groups of one through four, including a final
    // partial grid stride. Only the launch capacity changes for the reference.
    const COUNT: usize = 70;
    let mut records = vec![0u64; route_words(CAPACITY)];
    records[0] = COUNT as u64;
    let mut first = 0;
    for length in (1usize..=4).cycle().take(28) {
        let entry = |i| 1 + (first + i) * 13 % COUNT;
        for i in 0..length {
            let item = entry(i);
            let second = if i != 0 {
                item
            } else if length > 1 {
                entry(1)
            } else {
                0
            };
            let next_pair = if i + 2 < length { entry(i + 2) } else { 0 };
            records[3 * item] = weights.address as u64;
            records[3 * item + 1] = ((next_pair as u64) << 32) | (item % BATCH) as u64;
            records[3 * item + 2] = ((second as u64) << 32) | 0.25f32.to_bits() as u64;
        }
        first += length;
    }
    workspace.records.upload(0, &records)?;
    let mut run = |capacity| -> Result<_> {
        let sentinel = vec![f32::NAN; (COUNT + 1) * WIDTH];
        workspace.gate.upload(0, &sentinel)?;
        workspace.up.upload(0, &sentinel)?;
        workspace.partial.upload(0, &sentinel)?;
        workspace.project_scalar(capacity)?;
        let read = |buffer: &DeviceBuffer, width: usize| -> Result<_> {
            let mut data = buffer.download((COUNT + 1) * width)?;
            assert!(data[COUNT * width..].iter().all(|v| v.is_nan()));
            data.truncate(COUNT * width);
            assert!(data.iter().all(|v| v.is_finite()));
            Ok(data)
        };
        Ok([
            read(&workspace.gate, INTERMEDIATE)?,
            read(&workspace.up, INTERMEDIATE)?,
            read(&workspace.partial, WIDTH)?,
        ])
    };
    let reference = run((CAPACITY - ACTIVE) as i32)?;
    let actual = run(CAPACITY as i32)?;
    for (matrix, (expected, result)) in reference.iter().zip(&actual).enumerate() {
        for (i, (a, b)) in expected.iter().zip(result).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "projection {matrix}, element {i}");
        }
    }
    Ok(())
}
