use crate::storage::{
    DeviceMapping,
    cuda_graph::{Handle, KernelChain},
    cuda_memory::{self, check},
};
use anyhow::Result;
use std::{cell::RefCell, collections::BTreeMap, ptr::null_mut};

unsafe extern "C" {
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_residual_mixing(
        graph: Handle,
        last: *mut Handle,
        w: *const f32,
        packed: *const u16,
        coeff: *mut f32,
        rows: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_residual_expand(
        graph: Handle,
        last: *mut Handle,
        wide: *mut f32,
        packed: *mut u16,
        coeff: *const f32,
        update: *const std::ffi::c_void,
        next: *mut f32,
        rows: i32,
        from_packed: i32,
        attention: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_sharded_dispatch(
        graph: Handle,
        last: *mut Handle,
        routes: *const f32,
        destinations: *const [u64; 6],
        statistics: *mut i32,
        placement: *const u64,
        outputs: *mut u64,
        scratch: *mut f32,
        rows: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_selected_residuals(
        graph: Handle,
        last: *mut Handle,
        hidden: *const *const f32,
        coefficients: *const *const f32,
        indices: *const i32,
        output: *mut f32,
        rows: i32,
        scored: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_cache_keys(
        graph: Handle,
        last: *mut Handle,
        records: *const u64,
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        compressed: *const f32,
        batch: i32,
        layer: i32,
        ratio: i32,
        source: i32,
        write: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_stage_index(
        graph: Handle,
        last: *mut Handle,
        records: *const u64,
        local: *mut u64,
        keys: *mut u32,
        source: i32,
        ratio: i32,
        rows: i32,
        extent: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_sparse_mla(
        graph: Handle,
        last: *mut Handle,
        query: *const u16,
        history: *const u64,
        sink: *const f32,
        rotations: *const f32,
        positions: *const u64,
        result: *mut u16,
        batch: i32,
    ) -> i32;
    #[cfg(feature = "prefill-replicas")]
    pub(super) fn append_route_counts(
        graph: Handle,
        last: *mut Handle,
        routes: *const f32,
        totals: *mut i32,
        report: *mut i32,
        n: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    pub(super) fn append_local_history(
        graph: Handle,
        last: *mut Handle,
        records: *const u64,
        selected: *const i32,
        out: *mut u64,
        rank: i32,
        layer: i32,
        ratio: i32,
        source: i32,
        rows: i32,
        refresh: i32,
    ) -> i32;
    pub(super) fn append_pack_activations(
        graph: Handle,
        last: *mut Handle,
        x: *const std::ffi::c_void,
        up: *const u16,
        result: *mut u16,
        count: i32,
    ) -> i32;
    pub(super) fn append_latent(
        graph: Handle,
        last: *mut Handle,
        input: *const f32,
        dest: *const u64,
        rows: i32,
        primary_bytes: i32,
    ) -> i32;
    pub(super) fn append_ordered_rms(
        graph: Handle,
        last: *mut Handle,
        input: *const f32,
        sums: *mut f32,
        rows: i32,
    ) -> i32;
    pub(super) fn append_unpack_rows(
        graph: Handle,
        last: *mut Handle,
        input: *const u16,
        output: *mut f32,
        rows: i32,
    ) -> i32;
    pub(super) fn append_mapped_engram(
        graph: Handle,
        last: *mut Handle,
        src: *const u8,
        output: *mut std::ffi::c_void,
        elements: i32,
        scale_offset: i32,
        packed: i32,
    ) -> i32;
    fn open_projection(p: *mut Handle) -> i32;
    fn close_projection(p: Handle);
    fn expand_mxfp8(w: *const u8, scales: *const u8, dst: *mut u16, rows: i32, columns: i32)
    -> i32;
    fn append_bf16(
        p: Handle,
        graph: Handle,
        last: *mut Handle,
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
        partitions: i32,
        scratch: *mut u16,
        packed_input: i32,
        packed_output: i32,
    ) -> i32;
    #[cfg(feature = "parallel-router")]
    pub(super) fn append_router_scatter(
        graph: Handle,
        last: *mut Handle,
        local: *const f32,
        shared: *mut f32,
        endpoints: *const u64,
        rows: i32,
        packed: i32,
        a16: i32,
    ) -> i32;
    pub(super) fn append_packed_gather(
        graph: Handle,
        last: *mut Handle,
        input: *const f32,
        destinations: *const u64,
        batch: i32,
        rank: i32,
        packed: i32,
        local_rows: i32,
    ) -> i32;
}

struct Backend {
    device: i32,
    handle: Handle,
    // The owner is a single decoder. Weight mappings stay immutable while
    // its graphs are live. These process-private addresses never enter STORE.
    weights: BTreeMap<(usize, i32, i32), DeviceMapping>,
    scratch: BTreeMap<(&'static str, usize), DeviceMapping>,
}
impl Drop for Backend {
    fn drop(&mut self) {
        let _ = cuda_memory::on_device(self.device, || {
            unsafe { close_projection(self.handle) };
            Ok(())
        });
    }
}

#[derive(Default)]
pub(super) struct Prefill {
    backends: RefCell<BTreeMap<i32, Backend>>,
    pub(super) residual: std::cell::Cell<Option<[u64; 8]>>,
}

impl Prefill {
    // A branch can overlap another branch, but layers are ordered by their
    // residual dependencies. Keep old allocations alive for cached graphs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append(
        &self,
        chain: &mut KernelChain,
        branch: &'static str,
        w: *const u8,
        scale: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
        partitions: i32,
        packed_input: bool,
        packed_output: bool,
    ) -> Result<bool> {
        if batch
            < (if matches!(branch, "local_engram" | "local_output") {
                512
            } else {
                1024
            })
            || rows < 512
            || batch % 128 != 0
            || rows % 32 != 0
            || columns % 256 != 0
            || chain.graph.is_null()
        {
            return Ok(false);
        }
        let device = cuda_memory::current_device()?;
        let mut devices = self.backends.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = devices.entry(device) {
            if cuda_memory::compute_capability(device)? != 80 {
                return Ok(false);
            }
            let mut handle = null_mut();
            check(unsafe { open_projection(&mut handle) })?;
            entry.insert(Backend {
                device,
                handle,
                weights: BTreeMap::new(),
                scratch: BTreeMap::new(),
            });
        }
        let backend = devices.get_mut(&device).unwrap();
        let key = (w as usize, rows, columns);
        if let std::collections::btree_map::Entry::Vacant(entry) = backend.weights.entry(key) {
            let weight = DeviceMapping::allocate_bytes(rows as usize * columns as usize * 2)?;
            check(unsafe { expand_mxfp8(w, scale, weight.address().cast(), rows, columns) })?;
            entry.insert(weight);
        }
        let staging_rows = if packed_output { 0 } else { rows };
        let bytes =
            (staging_rows + if packed_input { 0 } else { columns }) as usize * batch as usize * 2;
        let slot = (branch, bytes.next_power_of_two());
        if let std::collections::btree_map::Entry::Vacant(entry) = backend.scratch.entry(slot) {
            entry.insert(DeviceMapping::allocate_bytes(slot.1 + (4 << 20))?);
        }
        check(unsafe {
            append_bf16(
                backend.handle,
                chain.graph,
                &mut chain.previous,
                backend.weights[&key].address().cast(),
                x,
                y,
                rows,
                columns,
                batch,
                partitions,
                backend.scratch[&slot].address().cast(),
                packed_input.into(),
                packed_output.into(),
            )
        })?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{cuda_graph::Graph, cuda_memory::DeviceBuffer};

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn sharded_dispatch_preserves_routes_on_graph_replay() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 4096;
        const SLOTS: usize = B * 6;
        const WORDS: usize = 3 * (SLOTS + 1);
        const TILES: usize = 384 + SLOTS / 64;
        const STRIDE: usize = WORDS + (TILES * 65).div_ceil(2);
        let records = DeviceBuffer::<u64>::new(8 * STRIDE)?;
        let endpoints = DeviceBuffer::<u64>::new(8 * B * 16)?;
        let outputs = DeviceBuffer::<u64>::new(B * 7)?;
        let statistics = DeviceBuffer::<i32>::new(16)?;
        let scratch = DeviceBuffer::<f32>::new(B * 384)?;
        let mut routes = DeviceBuffer::<f32>::new(SLOTS * 2)?;
        let mut placement = DeviceBuffer::<u64>::new(384 * 8)?;
        let dst: [[u64; 6]; 8] = std::array::from_fn(|i| {
            let base = (i as u64 + 1) << 36;
            [
                records.address.wrapping_add(i * STRIDE) as u64,
                0,
                endpoints.address.wrapping_add(i * B * 16) as u64,
                base,
                base + (1 << 31),
                base + (1 << 32),
            ]
        });
        let graph = Graph::define(|r| unsafe {
            let mut last = r.last();
            check(append_sharded_dispatch(
                r.graph,
                &mut last,
                routes.address,
                dst.as_ptr(),
                statistics.address,
                placement.address,
                outputs.address,
                scratch.address,
                B as i32,
            ))
        })?;
        for mode in 0..3 {
            // Include replicated experts, partial tiles, an empty rank and a
            // replay where every assignment goes to a single physical rank.
            let weights: Vec<u64> = (0..384 * 8)
                .map(|i| {
                    let rank = if mode == 1 { 5 } else { (i / 8 + i % 8) % 7 };
                    ((i / 8 + 1) as u64) << 8 | rank as u64
                })
                .collect();
            placement.upload(0, &weights)?;
            let values: Vec<f32> = (0..SLOTS)
                .flat_map(|slot| {
                    let expert = (slot / 6 * 17 + slot % 6 * 53 + mode) % 384;
                    let coefficient = if mode == 2 && slot == 91 {
                        f32::NAN
                    } else {
                        slot as f32 * 0.125
                    };
                    [expert as f32, coefficient]
                })
                .collect();
            routes.upload(0, &values)?;
            graph.launch()?;
            let counters = statistics.download(16)?;
            let addresses = outputs.download(B * 7)?;
            let scatter = endpoints.download(8 * B * 16)?;
            let data = records.download(8 * STRIDE)?;
            let mut seen = vec![false; SLOTS * 8];
            let mut counts = [0; 8];
            let mut samples = [0; 8];
            for row in 0..B {
                let owner = row / (B / 8);
                assert_eq!(
                    addresses[row * 7],
                    dst[owner][4] + (row % (B / 8)) as u64 * 20480
                );
                let mut used = [false; 8];
                for p in 0..6 {
                    let slot = row * 6 + p;
                    let expert = values[slot * 2] as usize;
                    let weight = weights[expert * 8 + slot / 32 % 8];
                    let rank = (weight & 7) as usize;
                    let address = addresses[row * 7 + 1 + p];
                    assert_eq!(address & 7, (expert / 48) as u64);
                    let offset = (address & !7) - dst[rank][5];
                    assert_eq!(offset % 20480, 0);
                    let item = (offset / 20480) as usize;
                    assert!(item < SLOTS && !seen[rank * SLOTS + item]);
                    seen[rank * SLOTS + item] = true;
                    let at = rank * STRIDE + 3 * (item + 1);
                    assert_eq!(data[at], weight & !7);
                    assert_eq!(data[at + 1], row as u64);
                    assert_eq!(data[at + 2], values[slot * 2 + 1].to_bits() as u64);
                    counts[rank] += 1;
                    used[rank] = true;
                }
                for rank in 0..8 {
                    samples[rank] += i32::from(used[rank]);
                    let target = if used[rank] {
                        dst[rank][3] + row as u64 * 10240
                    } else {
                        0
                    };
                    assert_eq!(scatter[(owner * B + row) * 16 + rank * 2], target);
                }
            }
            for rank in 0..8 {
                let rec = &data[rank * STRIDE..(rank + 1) * STRIDE];
                assert_eq!(rec[0], counts[rank] as u64);
                assert_eq!(
                    counters[2 * rank],
                    if mode == 2 { -1 } else { counts[rank] }
                );
                assert_eq!(counters[2 * rank + 1], samples[rank]);
                let tiles: &[u32] = bytemuck::cast_slice(&rec[WORDS..]);
                for tile in tiles[..rec[1] as usize * 65].chunks_exact(65) {
                    assert!((1..=64).contains(&tile[0]));
                    for &entry in &tile[1..=tile[0] as usize] {
                        assert!((1..=rec[0]).contains(&(entry as u64)));
                        assert_eq!(rec[entry as usize * 3], rec[tile[1] as usize * 3]);
                        let index = rank * SLOTS + entry as usize - 1;
                        assert!(seen[index]);
                        seen[index] = false;
                    }
                }
            }
            assert!(!seen.contains(&true));
        }
        Ok(())
    }

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn selected_residuals_match_contiguous_streams_on_graph_replay() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const ROWS: usize = 3;
        const WIDTH: usize = 5120;
        const BATCH: usize = ROWS * 8;
        const SCORED: usize = 8;
        let data = |len: usize, step: usize| -> Result<DeviceBuffer> {
            let mut buffer = DeviceBuffer::new(len)?;
            let values: Vec<_> = (0..len)
                .map(|i| ((i * step % 1021) as f32 - 510.) / 231.)
                .collect();
            buffer.upload(0, &values)?;
            Ok(buffer)
        };
        let hidden = data(BATCH * 4 * WIDTH, 47)?;
        let coefficients = data(BATCH * 24, 17)?;
        let mut indices = DeviceBuffer::<i32>::mapped(BATCH)?;
        let selected = DeviceBuffer::<f32>::new(SCORED * WIDTH)?;
        let contiguous = DeviceBuffer::<f32>::new(SCORED * WIDTH)?;
        let graph = Graph::define(|r| unsafe {
            check(crate::rwkernel::collapse_streams(
                hidden.address,
                hidden.address,
                coefficients.address,
                indices.address,
                contiguous.address,
                BATCH as i32,
                SCORED as i32,
                0,
                1,
            ))?;
            let h: [_; 8] =
                std::array::from_fn(|i| hidden.address.add(i * ROWS * 4 * WIDTH).cast_const());
            let c: [_; 8] =
                std::array::from_fn(|i| coefficients.address.add(i * ROWS * 24).cast_const());
            let mut last = r.last();
            check(append_selected_residuals(
                r.graph,
                &mut last,
                h.as_ptr(),
                c.as_ptr(),
                indices.address,
                selected.address,
                ROWS as i32,
                SCORED as i32,
            ))
        })?;
        for ids in [[0, 4, 8, 9, 13, 17, 18, 23], [22, 3, 2, 1, 11, 6, 20, 15]] {
            indices.host_mut(SCORED)?.copy_from_slice(&ids);
            graph.launch()?;
            assert_eq!(
                selected.download(SCORED * WIDTH)?,
                contiguous.download(SCORED * WIDTH)?
            );
        }
        Ok(())
    }

    #[cfg(feature = "prefill-replicas")]
    #[test]
    fn route_histogram_accumulates_and_stops_on_replay() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        let n = 4096 * 6;
        let mut routes = DeviceBuffer::new(2 * n)?;
        let mut totals = DeviceBuffer::<i32>::new(385)?;
        let mut report = DeviceBuffer::<i32>::mapped(384)?;
        routes.upload(
            0,
            &(0..n)
                .flat_map(|i| [(i % 384) as f32, 1.])
                .collect::<Vec<_>>(),
        )?;
        totals.upload(0, &[0; 385])?;
        totals.upload(384, &[1])?;
        let graph = Graph::define(|r| unsafe {
            let mut last = r.last();
            check(append_route_counts(
                r.graph,
                &mut last,
                routes.address,
                totals.address,
                report.address,
                n as i32,
            ))
        })?;
        graph.launch()?;
        graph.launch()?;
        assert_eq!(report.host_mut(384)?, &[128; 384]);
        totals.upload(384, &[0])?;
        graph.launch()?;
        assert_eq!(report.host_mut(384)?, &[128; 384]);
        assert_eq!(totals.download(384)?, vec![128; 384]);
        Ok(())
    }

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn sparse_mla_matches_native_for_partial_tiles() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        let lengths = [1usize, 63, 64, 65, 128, 511, 639, 640];
        let n = lengths.len();
        let bf16 = |len: usize| {
            (0..len)
                .map(|i| half::bf16::from_f32(((i * 137 % 991) as f32 - 495.) / 300.).to_bits())
                .collect::<Vec<_>>()
        };
        let mut query = DeviceBuffer::new(n * 4096)?;
        query.upload(0, &bf16(n * 4096))?;
        let mut keys = DeviceBuffer::new(640 * 512)?;
        keys.upload(0, &bf16(640 * 512))?;
        let mut history = DeviceBuffer::new(641 * n)?;
        let mut positions = DeviceBuffer::new(n * 2)?;
        let mut angles = DeviceBuffer::new(n * 64)?;
        let mut sink = DeviceBuffer::new(8)?;
        sink.upload(0, &[-2., -1., 0., 1., 2., 3., 4., 5.])?;
        for (i, len) in lengths.into_iter().enumerate() {
            history.upload(641 * i, &[len as u64])?;
            history.upload(
                641 * i + 1,
                &(0..len)
                    .map(|j| keys.address.wrapping_add((j * 137 % 640) * 512) as u64)
                    .collect::<Vec<_>>(),
            )?;
            positions.upload(2 * i, &[0, i as u64])?;
            angles.upload(64 * i, &super::super::attention::rotations(i, true))?;
        }
        let reference = DeviceBuffer::<u16>::new(n * 4096)?;
        let output = DeviceBuffer::<u16>::new(n * 4096)?;
        let graph = Graph::define(|r| unsafe {
            let mut chain = KernelChain {
                graph: r.graph,
                previous: r.last(),
            };
            check(crate::rwkernel::prepare_history_matrix())?;
            check(crate::rwkernel::append_packed_history(
                &mut chain,
                query.address,
                history.address,
                sink.address,
                angles.address,
                positions.address,
                reference.address,
                n as i32,
                8,
            ))?;
            check(append_sparse_mla(
                r.graph,
                &mut chain.previous,
                query.address,
                history.address,
                sink.address,
                angles.address,
                positions.address,
                output.address,
                n as i32,
            ))
        })?;
        graph.launch()?;
        for (i, (x, y)) in reference
            .download(n * 4096)?
            .into_iter()
            .zip(output.download(n * 4096)?)
            .enumerate()
        {
            assert_eq!(x, y, "attention element {i}");
        }
        Ok(())
    }

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn replicated_keys_match_ordered_reference() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 8;
        let mut keys = DeviceBuffer::new(B * 512)?;
        keys.upload(0, &activations(B * 512))?;
        let mut gain = DeviceBuffer::new(512)?;
        gain.upload(0, &vec![1f32; 512])?;
        let mut angles = DeviceBuffer::new(B * 64)?;
        for i in 0..B {
            angles.upload(64 * i, &super::super::attention::rotations(i, true))?;
        }
        for ratio in [1, 2] {
            let size = (B + B / ratio) * 512;
            let mut outputs = Vec::new();
            for reference in [true, false] {
                let data = DeviceBuffer::<u16>::new(8 * size)?;
                let mut table = DeviceBuffer::new(8 * 384)?;
                for rank in 0..8 {
                    table.upload(rank * 384, &[data.address.wrapping_add(rank * size) as u64])?;
                    table.upload(
                        rank * 384 + 128,
                        &[data.address.wrapping_add(rank * size + B * 512) as u64],
                    )?;
                }
                let mut records = DeviceBuffer::new(2 * B)?;
                records.upload(
                    0,
                    &(0..B)
                        .flat_map(|i| [table.address as u64, i as u64])
                        .collect::<Vec<_>>(),
                )?;
                let graph = Graph::define(|r| unsafe {
                    if reference {
                        crate::rwkernel::set_reduction_order(1);
                        check(crate::rwkernel::store_replicated_keys(
                            records.address,
                            keys.address,
                            gain.address,
                            angles.address,
                            keys.address,
                            B as i32,
                            0,
                            ratio as i32,
                            40,
                            1,
                        ))
                    } else {
                        let mut last = r.last();
                        check(append_cache_keys(
                            r.graph,
                            &mut last,
                            records.address,
                            keys.address,
                            gain.address,
                            angles.address,
                            keys.address,
                            B as i32,
                            0,
                            ratio as i32,
                            0,
                            1,
                        ))
                    }
                })?;
                graph.launch()?;
                outputs.push(data.download(8 * size)?);
            }
            for (i, (x, y)) in outputs[0].iter().zip(&outputs[1]).enumerate() {
                assert_eq!(x, y, "cache element {i} at ratio {ratio}");
            }
        }
        Ok(())
    }

    fn activations(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let value = (i * 157 % 1024) as f32 - 512.;
                value * 2f32.powi(((i / 32) % 35) as i32 - 25)
            })
            .collect()
    }

    #[test]
    fn packed_qkv_and_shared_gate_match_native() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 8;
        const N: usize = B * 2304;
        let mut gate = DeviceBuffer::<f32>::new(N)?;
        let mut up = DeviceBuffer::<f32>::new(N)?;
        let mut g16 = DeviceBuffer::<u16>::new(N)?;
        let mut u16s = DeviceBuffer::<u16>::new(N)?;
        let expected = DeviceBuffer::<f32>::new(2 * N)?;
        let result = DeviceBuffer::<u16>::new(2 * N)?;
        for (seed, f, b) in [(23, &mut gate, &mut g16), (47, &mut up, &mut u16s)] {
            let values: Vec<_> = (0..N)
                .map(|i| ((i * seed % 511) as f32 - 255.) / 16.)
                .collect();
            f.upload(0, &values)?;
            b.upload(
                0,
                &values
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>(),
            )?;
        }
        let graph = Graph::define(|r| unsafe {
            check(crate::rwkernel::quantize_vector(
                gate.address,
                expected.address,
                N as i32,
            ))?;
            check(crate::rwkernel::gate_expert(
                gate.address,
                up.address,
                std::ptr::null(),
                expected.address.add(N),
                B as i32,
                1,
            ))?;
            let mut last = r.last();
            check(append_pack_activations(
                r.graph,
                &mut last,
                gate.address.cast(),
                std::ptr::null(),
                result.address,
                N as i32,
            ))?;
            check(append_pack_activations(
                r.graph,
                &mut last,
                g16.address.cast(),
                u16s.address,
                result.address.add(N),
                N as i32,
            ))
        })?;
        graph.launch()?;
        for (i, (got, want)) in result
            .download(2 * N)?
            .into_iter()
            .zip(expected.download(2 * N)?)
            .enumerate()
        {
            assert_eq!(half::bf16::from_bits(got).to_f32(), want, "element {i}");
        }
        Ok(())
    }

    #[test]
    fn packed_engram_matches_scaled_bf16_quantization() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const N: usize = 6144 * 3;
        let mut data = DeviceBuffer::<u8>::mapped(N + N / 32)?;
        let mut unpacked = DeviceBuffer::<u16>::new(N)?;
        let native = DeviceBuffer::<f32>::new(N)?;
        let actual = DeviceBuffer::<f32>::new(N)?;
        let encoded = DeviceBuffer::<u16>::new(N)?;
        let bytes = data.host_mut(N + N / 32)?;
        let mut values = vec![0; N];
        for i in 0..N {
            let code = ((i * 47 + i / 127) % 254) as u8;
            let code = code + u8::from(code >= 127);
            let e = 100 + (i / 32 % 47) as u8;
            bytes[i] = code;
            bytes[N + i / 32] = e;
            let mag = code & 127;
            let v = if mag < 8 {
                f32::from(mag) / 512.
            } else {
                f32::from_bits(((mag as u32) + 960) << 20)
            };
            let scale = f32::from_bits((e as u32) << 23);
            values[i] = half::bf16::from_f32(if code & 128 != 0 {
                -v * scale
            } else {
                v * scale
            })
            .to_bits();
        }
        unpacked.upload(0, &values)?;
        let graph = Graph::define(|recording| unsafe {
            check(crate::rwkernel::quantize_engram(
                unpacked.address,
                native.address,
                N as i32,
            ))?;
            let mut last = recording.last();
            check(append_mapped_engram(
                recording.graph,
                &mut last,
                data.address,
                actual.address.cast(),
                N as i32,
                N as i32,
                0,
            ))?;
            check(append_mapped_engram(
                recording.graph,
                &mut last,
                data.address,
                encoded.address.cast(),
                N as i32,
                N as i32,
                1,
            ))
        })?;
        graph.launch()?;
        let bits = encoded.download(N)?;
        for (i, (a, b)) in actual
            .download(N)?
            .into_iter()
            .zip(native.download(N)?)
            .enumerate()
        {
            assert_eq!(a, b, "engram index {i}");
            assert_eq!(half::bf16::from_bits(bits[i]).to_f32(), b, "BF16 index {i}");
        }
        Ok(())
    }

    #[test]
    fn ordered_mixing_and_latent_broadcast_match_native_values() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 32;
        let mut input = DeviceBuffer::<f32>::new(B * 20480)?;
        let expected = DeviceBuffer::<f32>::new(B)?;
        let actual = DeviceBuffer::<f32>::new(B)?;
        let packed = DeviceBuffer::<u16>::new(B * 1280 * 8)?;
        let wide = DeviceBuffer::<f32>::new(B * 1280)?;
        let mut dest = [0u64; 8];
        for i in 0..7 {
            dest[i + 1] = packed.address.wrapping_add((i + 1) * B * 1280) as u64;
        }
        let values = activations(input.size);
        input.upload(0, &values)?;
        let graph = Graph::define(|r| unsafe {
            crate::rwkernel::set_reduction_order(1);
            check(crate::rwkernel::mixing_squared_norm(
                input.address,
                expected.address,
                B as i32,
            ))?;
            let mut last = r.last();
            check(append_ordered_rms(
                r.graph,
                &mut last,
                input.address,
                actual.address,
                B as i32,
            ))?;
            check(append_latent(
                r.graph,
                &mut last,
                input.address,
                dest.as_ptr(),
                B as i32,
                0,
            ))?;
            dest[0] = wide.address as u64;
            check(append_latent(
                r.graph,
                &mut last,
                input.address,
                dest.as_ptr(),
                B as i32,
                4,
            ))?;
            dest[0] = packed.address as u64;
            check(append_latent(
                r.graph,
                &mut last,
                input.address,
                dest.as_ptr(),
                B as i32,
                2,
            ))
        })?;
        graph.launch()?;
        assert_eq!(wide.download(B * 1280)?, &values[..B * 1280]);
        assert_eq!(expected.download(B)?, actual.download(B)?);
        for (i, v) in packed.download(packed.size)?.into_iter().enumerate() {
            assert_eq!(v, half::bf16::from_f32(values[i % (B * 1280)]).to_bits());
        }
        Ok(())
    }

    #[test]
    fn packed_gather_matches_native_quantization_and_stripes() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 3;
        let mut input = DeviceBuffer::<f32>::new(B * 1024)?;
        let expected = DeviceBuffer::<f32>::new(B * 8192 * 8)?;
        let packed = DeviceBuffer::<u16>::new(B * 8192 * 8)?;
        let native: [u64; 8] =
            std::array::from_fn(|i| expected.address.wrapping_add(i * B * 8192) as u64);
        let dst: [u64; 8] =
            std::array::from_fn(|i| packed.address.wrapping_add(i * B * 8192) as u64);
        let graph = Graph::define(|r| {
            let mut chain = KernelChain {
                graph: r.graph,
                previous: r.last(),
            };
            for rank in 0..8 {
                unsafe {
                    check(crate::rwkernel::append_attention_gather(
                        &mut chain,
                        input.address,
                        &native,
                        B as i32,
                        8,
                        rank,
                        1024,
                    ))?;
                    check(append_packed_gather(
                        chain.graph,
                        &mut chain.previous,
                        input.address,
                        dst.as_ptr(),
                        B as i32,
                        rank,
                        0,
                        0,
                    ))?;
                }
            }
            Ok(())
        })?;
        input.upload(0, &activations(input.size))?;
        graph.launch()?;
        for (a, b) in packed
            .download(packed.size)?
            .into_iter()
            .zip(expected.download(expected.size)?)
        {
            assert_eq!(half::bf16::from_bits(a).to_f32(), b);
        }
        Ok(())
    }

    #[cfg(feature = "parallel-router")]
    #[test]
    fn router_scatter_quantizes_in_place_and_skips_unselected_peers() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const N: usize = 3 * 5120;
        let mut input = DeviceBuffer::<f32>::new(N)?;
        let expected = DeviceBuffer::<f32>::new(N)?;
        let mut packed = DeviceBuffer::<u16>::new(8 * N)?;
        let mut endpoints = DeviceBuffer::<u64>::new(3 * 16)?;
        let mut table = [0u64; 48];
        for row in 0..3 {
            for rank in 0..8 {
                if row != rank {
                    table[16 * row + rank * 2] =
                        packed.address.wrapping_add(rank * N + row * 5120) as u64;
                }
            }
        }
        let original = activations(N);
        for a16 in [false, true] {
            input.upload(0, &original)?;
            endpoints.upload(0, &table)?;
            packed.upload(0, &vec![0xffff; packed.size])?;
            let graph = Graph::define(|r| unsafe {
                check(crate::rwkernel::quantize_vector(
                    input.address,
                    expected.address,
                    N as i32,
                ))?;
                let mut last = r.last();
                check(append_router_scatter(
                    r.graph,
                    &mut last,
                    input.address,
                    input.address,
                    endpoints.address,
                    3,
                    0,
                    a16.into(),
                ))
            })?;
            graph.launch()?;
            let wanted = expected.download(N)?;
            for (a, b) in input.download(N)?.iter().zip(&wanted) {
                assert_eq!(a, b);
            }
            for (i, a) in packed.download(packed.size)?.into_iter().enumerate() {
                if i / N == (i % N) / 5120 {
                    assert_eq!(a, 0xffff);
                } else {
                    let value = if a16 {
                        half::bf16::from_f32(original[i % N]).to_f32()
                    } else {
                        wanted[i % N]
                    };
                    assert_eq!(half::bf16::from_bits(a).to_f32(), value);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn packed_residuals_preserve_every_stage_on_replay() -> Result<()> {
        use crate::rwkernel;
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 16;
        const N: usize = B * 5120;
        let values = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed % 1009) as f32 - 504.) / 511.)
                .collect::<Vec<_>>()
        };
        let data = |input: &[f32]| -> Result<DeviceBuffer<f32>> {
            let mut v = DeviceBuffer::new(input.len())?;
            v.upload(0, input)?;
            Ok(v)
        };
        let mut native = DeviceBuffer::new(4 * N)?;
        let mut wide = DeviceBuffer::new(4 * N)?;
        let packed = DeviceBuffer::<u16>::new(4 * N)?;
        let delta = values(N, 37);
        let update = data(&delta)?;
        let mut attn = DeviceBuffer::<u16>::new(N)?;
        attn.upload(
            0,
            &delta
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let w = data(&values(24 * 20480, 113))?;
        let c = data(&values(B * 24, 57))?;
        let ref_mix = DeviceBuffer::<f32>::new(B * 25)?;
        let test_mix = DeviceBuffer::new(B * 25)?;
        let expected = DeviceBuffer::new(N)?;
        let actual = DeviceBuffer::new(N)?;
        let stages = [
            (false, true, true),
            (true, true, false),
            (true, true, true),
            (true, false, false),
        ];
        let graphs = stages
            .map(|(from, to, attention)| {
                Graph::define(|r| unsafe {
                    rwkernel::set_reduction_order(1);
                    if attention {
                        check(rwkernel::expand_and_collapse_streams_bf16(
                            native.address,
                            c.address,
                            attn.address,
                            expected.address,
                            B as i32,
                        ))?;
                    } else if to {
                        check(rwkernel::expand_and_collapse_streams(
                            native.address,
                            c.address,
                            update.address,
                            expected.address,
                            B as i32,
                        ))?;
                    } else {
                        check(rwkernel::expand_streams(
                            native.address,
                            c.address,
                            update.address,
                            B as i32,
                        ))?;
                    }
                    let mut last = r.last();
                    check(append_residual_expand(
                        r.graph,
                        &mut last,
                        wide.address,
                        packed.address,
                        c.address,
                        if attention {
                            attn.address.cast()
                        } else {
                            update.address.cast()
                        },
                        if to { actual.address } else { null_mut() },
                        B as i32,
                        from.into(),
                        attention.into(),
                    ))?;
                    if to {
                        r.resume(last);
                        check(rwkernel::mixing_squared_norm(
                            native.address,
                            ref_mix.address.add(B * 24),
                            B as i32,
                        ))?;
                        check(rwkernel::project_mixing(
                            w.address,
                            native.address,
                            ref_mix.address,
                            B as i32,
                        ))?;
                        last = r.last();
                        check(append_residual_mixing(
                            r.graph,
                            &mut last,
                            w.address,
                            packed.address,
                            test_mix.address,
                            B as i32,
                        ))?;
                    }
                    Ok(())
                })
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        for step in [11, 59] {
            let input = values(4 * N, step);
            native.upload(0, &input)?;
            wide.upload(0, &input)?;
            for ((_, to, _), graph) in stages.iter().zip(&graphs) {
                graph.launch()?;
                let target = native.download(4 * N)?;
                if *to {
                    for (i, (a, b)) in packed.download(4 * N)?.into_iter().zip(target).enumerate() {
                        assert_eq!(half::bf16::from_bits(a).to_f32(), b, "column {i}");
                    }
                    assert_eq!(expected.download(N)?, actual.download(N)?);
                    assert_eq!(ref_mix.download(B * 25)?, test_mix.download(B * 25)?);
                } else {
                    assert_eq!(target, wide.download(4 * N)?);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn packed_mixing_matches_widened_bf16() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        const B: usize = 3;
        const N: usize = B * 5120;
        let values = |n: usize| {
            (0..n)
                .map(|i| ((i * 127 % 251) as f32 - 125.) / 128.)
                .collect::<Vec<_>>()
        };
        let mut a = DeviceBuffer::new(4 * N)?;
        let mut b = DeviceBuffer::new(4 * N)?;
        a.upload(0, &values(4 * N))?;
        b.upload(0, &values(4 * N))?;
        let mut weights = DeviceBuffer::new(4 * 5120)?;
        weights.upload(0, &values(4 * 5120))?;
        let mut coeff = DeviceBuffer::new(B * 24)?;
        coeff.upload(0, &values(B * 24))?;
        let mut wide = DeviceBuffer::new(5 * N)?;
        let mut packed = DeviceBuffer::new(5 * N)?;
        let v = values(5 * N);
        wide.upload(0, &v)?;
        packed.upload(
            0,
            &v.iter()
                .map(|&x| half::bf16::from_f32(x).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let x = DeviceBuffer::new(N)?;
        let y = DeviceBuffer::new(N)?;
        let inject = Graph::define(|_| unsafe {
            check(crate::rwkernel::inject_engram(
                a.address,
                wide.address,
                weights.address,
                B as i32,
            ))?;
            check(crate::rwkernel::inject_engram_bf16(
                b.address,
                packed.address,
                weights.address,
                B as i32,
            ))
        })?;
        let mix = Graph::define(|_| unsafe {
            check(crate::rwkernel::expand_and_collapse_streams(
                a.address,
                coeff.address,
                wide.address,
                x.address,
                B as i32,
            ))?;
            check(crate::rwkernel::expand_and_collapse_streams_bf16(
                b.address,
                coeff.address,
                packed.address,
                y.address,
                B as i32,
            ))
        })?;
        for _ in 0..2 {
            inject.launch()?;
            assert_eq!(a.download(4 * N)?, b.download(4 * N)?);
            mix.launch()?;
            assert_eq!(a.download(4 * N)?, b.download(4 * N)?);
            assert_eq!(x.download(N)?, y.download(N)?);
        }
        Ok(())
    }

    #[test]
    fn cached_gemm_matches_native_projection_with_strided_output() -> Result<()> {
        cuda_memory::select(0)?;
        if cuda_memory::compute_capability(0)? != 80 {
            return Ok(());
        }
        let cache = Prefill::default();
        let (rows, columns, batch) = (1280usize, 5120usize, 2048usize);
        let mut w = DeviceBuffer::<u8>::new(rows * columns)?;
        let mut scales = DeviceBuffer::<u8>::new(rows * columns / 1024)?;
        let mut x = DeviceBuffer::<f32>::new(columns * batch)?;
        let values = (0..w.size)
            .map(|i| ((i * 137 + i / 29) % 256) as u8)
            .collect::<Vec<_>>();
        w.upload(0, &values)?;
        scales.upload(
            0,
            &(0..scales.size)
                .map(|i| 115 + (i % 15) as u8)
                .collect::<Vec<_>>(),
        )?;
        let mut dst = DeviceBuffer::<f32>::new(batch * rows * 2)?;
        let reference = DeviceBuffer::<f32>::new(batch * rows)?;
        let output = dst.address.wrapping_add(rows);
        let mut packed = DeviceBuffer::<u16>::new(batch * rows * 2)?;
        let graph = Graph::define(|recording| {
            let mut chain = KernelChain {
                graph: recording.graph,
                previous: recording.last(),
            };
            check(unsafe {
                crate::rwkernel::append_grouped(
                    &mut chain,
                    w.address,
                    scales.address,
                    x.address,
                    reference.address,
                    rows as i32,
                    columns as i32,
                    1,
                    batch as i32,
                    1,
                    128,
                    0,
                )
            })?;
            assert!(cache.append(
                &mut chain,
                "wo_b",
                w.address,
                scales.address,
                x.address,
                output,
                rows as i32,
                columns as i32,
                batch as i32,
                2,
                false,
                false,
            )?);
            assert!(cache.append(
                &mut chain,
                "packed_stripe",
                w.address,
                scales.address,
                x.address,
                packed.address.wrapping_add(rows).cast(),
                rows as i32,
                columns as i32,
                batch as i32,
                2,
                false,
                true,
            )?);
            Ok(())
        })?;
        for seed in [1, 37] {
            x.upload(
                0,
                &(0..x.size)
                    .map(|i| ((i * seed + i / 31) % 211) as f32 - 105.)
                    .collect::<Vec<_>>(),
            )?;
            dst.upload(0, &vec![f32::NAN; dst.size])?;
            packed.upload(0, &vec![0xffff; packed.size])?;
            graph.launch()?;
            let expected = reference.download(reference.size)?;
            let actual = dst.download(dst.size)?;
            for (stripe, row) in packed
                .download(packed.size)?
                .chunks_exact(2 * rows)
                .zip(expected.chunks_exact(rows))
            {
                assert!(stripe[..rows].iter().all(|&x| x == 0xffff));
                for (&bits, &value) in stripe[rows..].iter().zip(row) {
                    assert_eq!(half::bf16::from_bits(bits).to_f32(), value);
                }
            }
            for (stripe, row) in actual
                .chunks_exact(2 * rows)
                .zip(expected.chunks_exact(rows))
            {
                assert!(stripe[..rows].iter().all(|x| x.is_nan()));
                assert_eq!(&stripe[rows..], row);
            }
        }
        Ok(())
    }
}
