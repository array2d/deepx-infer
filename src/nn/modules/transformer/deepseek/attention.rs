use super::super::{TokenBlock, Workspace};
use super::{
    computation::quantize_vector,
    experts::{LAYERS, WIDTH},
    projection::{Projections, SOURCES, quantize},
    text::{normalize, round, vector},
};
use crate::{
    nn::functional::sigmoid,
    storage::{
        Store,
        cuda_memory::{DeviceBuffer, check},
        session::Session,
    },
};
use anyhow::Result;

const HEAD: usize = 512;
const LATENT: usize = 1280;
const HISTORY: usize = 1 + 128 + super::index::SELECTED_ROWS;

unsafe extern "C" {
    fn cache_shared(
        records: *const u64,
        keys: *const f32,
        compressed: *const f32,
        history: *mut u64,
        batch: i32,
        layer: i32,
        ratio: i32,
        source: i32,
        write_compressed: i32,
    ) -> i32;
    pub(super) fn normalize_projection(
        values: *mut f32,
        gain: *const f32,
        batch: i32,
        width: i32,
    ) -> i32;
    fn rotate_heads(
        values: *mut f32,
        rotations: *const f32,
        batch: i32,
        heads: i32,
        direction: f32,
    ) -> i32;
    fn attend_shared(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        batch: i32,
    ) -> i32;
}

fn rotations(position: usize, compressed: bool) -> [f32; 64] {
    let base: f32 = if compressed { 160000.0 } else { 10000.0 };
    let correction =
        |rotations: f32| 32.0 * (65536.0 / (rotations * std::f32::consts::TAU)).ln() / base.ln();
    let low = correction(32.0).floor();
    let high = correction(1.0).ceil();
    let mut pairs = [0.; 64];
    for index in 0..32 {
        let mut frequency = base.powf(-(index as f32) / 32.0);
        if compressed {
            let ramp = ((index as f32 - low) / (high - low)).clamp(0.0, 1.0);
            frequency = frequency / 16.0 * ramp + frequency * (1.0 - ramp);
        }
        let (sine, cosine) = (position as f32 * frequency).sin_cos();
        pairs[index * 2] = sine;
        pairs[index * 2 + 1] = cosine;
    }
    pairs
}

fn rotate(row: &mut [f32], pairs: &[f32; 64]) {
    for (values, &[sine, cosine]) in row[HEAD - 64..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(pairs.as_chunks::<2>().0)
    {
        let [left, right] = *values;
        *values = [
            round(left * cosine - right * sine),
            round(left * sine + right * cosine),
        ];
    }
}

fn quantize_compressed(values: &mut [f32]) {
    for block in values.as_chunks_mut::<16>().0 {
        let maximum = block.iter().map(|value| value.abs()).fold(0.0, f32::max);
        let raw = (maximum / 6.0).clamp(1.0 / 512.0, 448.0);
        let step = f32::from_bits((raw.to_bits() & 0x7f800000) - (3 << 23)).max(1.0 / 512.0);
        let scale = (raw / step).round_ties_even() * step;
        for value in block {
            let scaled = (*value / scale).clamp(-6.0, 6.0);
            let spacing = if scaled.abs() < 2.0 {
                0.5
            } else if scaled.abs() < 4.0 {
                1.0
            } else {
                2.0
            };
            *value = round((scaled / spacing).round_ties_even() * spacing * scale);
        }
    }
}

fn pool_pair(state: &mut [f32], position: usize, row: &mut [f32], score: &[f32]) -> bool {
    let (previous, gate) = state.split_at_mut(HEAD);
    if position.is_multiple_of(2) {
        previous.copy_from_slice(row);
        gate.copy_from_slice(score);
        return false;
    }
    for index in 0..HEAD {
        let delta = gate[index] - score[index];
        row[index] = previous[index] * sigmoid(delta) + row[index] * sigmoid(-delta);
    }
    true
}

fn compress(
    store: &mut Store,
    session: &mut Session,
    layer: usize,
    position: usize,
    row: &mut [f32],
    score: Option<&[f32]>,
    gain: &[f32],
) -> Result<()> {
    let mut start = position;
    if let Some(score) = score {
        let state = session.state_at(store, &format!("compressor/{layer}"), 2 * HEAD, position)?;
        if !pool_pair(state, position, row, score) {
            row.fill(0.0);
            return Ok(());
        }
        start -= 1;
    }
    for value in &mut *row {
        *value = round(*value);
    }
    normalize(row, gain);
    rotate(row, &rotations(start, true));
    quantize_compressed(row);
    Ok(())
}

pub(super) struct Attention {
    sink: DeviceBuffer,
    records: DeviceBuffer<u64>,
    query_gain: DeviceBuffer,
    key_gain: DeviceBuffer,
    keys: DeviceBuffer,
    compressed: DeviceBuffer,
    gates: DeviceBuffer,
    rotations: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
}

impl Attention {
    pub(super) fn new(store: &mut Store) -> Result<Self> {
        let mut sink = DeviceBuffer::new(LAYERS * 64)?;
        let mut query_gain = DeviceBuffer::new(LAYERS * LATENT)?;
        let mut key_gain = DeviceBuffer::new(LAYERS * HEAD)?;
        for layer in 0..LAYERS {
            let data = store.weight_page(&format!("deepseek/layers/{layer}/attn/attn_sink"), 0)?;
            anyhow::ensure!(data.len() == 64 * 4, "attention sink length");
            sink.upload(layer * 64, bytemuck::cast_slice(data))?;
            let root = format!("layers/{layer}/attn");
            query_gain.upload(
                layer * LATENT,
                &vector(store, &format!("{root}/q_norm/weight"), LATENT)?,
            )?;
            key_gain.upload(
                layer * HEAD,
                &vector(store, &format!("{root}/kv_norm/weight"), HEAD)?,
            )?;
        }
        Ok(Self {
            sink,
            records: DeviceBuffer::new(2)?,
            query_gain,
            key_gain,
            keys: DeviceBuffer::new(HEAD)?,
            compressed: DeviceBuffer::mapped(HEAD)?,
            gates: DeviceBuffer::mapped(HEAD)?,
            rotations: DeviceBuffer::new(128)?,
            addresses: DeviceBuffer::new(HISTORY)?,
        })
    }

    pub(super) fn prepare(&mut self, blocks: &[TokenBlock<'_>]) -> Result<()> {
        let records: Vec<_> = blocks
            .iter()
            .flat_map(|block| {
                let table = block.session.history.table();
                block
                    .positions()
                    .map(move |position| [table, position as u64])
            })
            .collect();
        if records.len() * HISTORY > self.addresses.size {
            self.addresses = DeviceBuffer::new(records.len() * HISTORY)?;
            self.records = DeviceBuffer::new(records.len() * 2)?;
            self.keys = DeviceBuffer::new(records.len() * HEAD)?;
            self.compressed = DeviceBuffer::mapped(records.len() * HEAD)?;
            self.gates = DeviceBuffer::mapped(records.len() * HEAD)?;
            self.rotations = DeviceBuffer::new(records.len() * 128)?;
        }
        let pairs: Vec<_> = [false, true]
            .into_iter()
            .flat_map(|compressed| {
                records
                    .iter()
                    .map(move |record| rotations(record[1] as usize, compressed))
            })
            .collect();
        self.rotations.upload(0, pairs.as_flattened())?;
        self.records.upload(0, records.as_flattened())
    }

    pub(super) fn forward(
        &mut self,
        store: &mut Store,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
        projections: &Projections,
        layer: usize,
        batch: usize,
    ) -> Result<()> {
        measure!("attention");
        let root = format!("layers/{layer}/attn");
        let elements = batch * WIDTH;
        let count = batch.try_into()?;
        let rotations = self
            .rotations
            .address
            .wrapping_add(usize::from(layer >= 2) * batch * 64);
        let sources = SOURCES.partition_point(|&first| first <= layer);
        let source = if sources == 0 {
            0
        } else {
            LAYERS + sources - 1
        };
        let write_compressed = SOURCES.contains(&layer);
        let ratio = if layer < 20 { 2 } else { 1 };
        if write_compressed {
            let path = format!("{root}/compressor");
            let length = batch * HEAD;
            measure!("mapped_write", length * size_of::<f32>() * ratio as usize);
            projections.project(
                &format!("{path}/wkv"),
                &work.input,
                &mut self.compressed,
                elements,
            )?;
            let scores = if ratio == 2 {
                projections.project(
                    &format!("{path}/wgate"),
                    &work.input,
                    &mut self.gates,
                    elements,
                )?;
                Some(self.gates.host_mut(length)?)
            } else {
                None
            };
            let rows = self.compressed.host_mut(length)?;
            let gain = vector(store, &format!("{path}/norm/weight"), HEAD)?;
            let mut pairs = rows.as_chunks_mut::<HEAD>().0.iter_mut().enumerate();
            for block in blocks.iter_mut() {
                for position in block.positions() {
                    let (index, row) = pairs.next().unwrap();
                    let score = scores
                        .as_ref()
                        .map(|values| &values[index * HEAD..(index + 1) * HEAD]);
                    compress(store, block.session, layer, position, row, score, &gain)?;
                }
            }
        }
        quantize(work, elements)?;
        let keys = projections.project(
            &format!("{root}/wkv"),
            &work.input,
            &mut self.keys,
            elements,
        )?;
        let latent = projections.project(
            &format!("{root}/wq_a"),
            &work.input,
            &mut work.output,
            elements,
        )?;
        check(unsafe {
            normalize_projection(
                self.keys.address,
                self.key_gain.address.add(layer * HEAD),
                count,
                HEAD as i32,
            )
        })?;
        check(unsafe { rotate_heads(self.keys.address, rotations, count, 1, 1.0) })?;
        {
            measure!("cache_batch");
            check(unsafe {
                quantize_vector(self.keys.address, work.input.address, keys.try_into()?)
            })?;
            measure!(
                "mapped_read",
                usize::from(write_compressed) * keys * size_of::<f32>()
            );
            check(unsafe {
                cache_shared(
                    self.records.address,
                    work.input.address,
                    self.compressed.address,
                    self.addresses.address,
                    count,
                    layer as i32,
                    ratio,
                    source as i32,
                    write_compressed.into(),
                )
            })?;
        }
        std::mem::swap(&mut work.input, &mut work.output);
        check(unsafe {
            normalize_projection(
                work.input.address,
                self.query_gain.address.add(layer * LATENT),
                count,
                LATENT as i32,
            )
        })?;
        let length = projections.forward_device(work, &format!("{root}/wq_b"), latent)?;
        {
            measure!("attention_batch");
            check(unsafe { rotate_heads(work.input.address, rotations, count, 64, 1.0) })?;
            check(unsafe {
                attend_shared(
                    work.input.address,
                    self.addresses.address,
                    self.sink.address.add(layer * 64),
                    work.output.address,
                    count,
                )
            })?;
            check(unsafe { rotate_heads(work.output.address, rotations, count, 64, -1.0) })?;
            std::mem::swap(&mut work.input, &mut work.output);
        }
        let length = projections.forward_device(work, &format!("{root}/wo_a"), length)?;
        projections.forward_device(work, &format!("{root}/wo_b"), length)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compressed_rounding() {
        let mut row = [
            0., 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., -6., -1.25, 1., 2., 3., 4., 6., -5.,
        ];
        quantize_compressed(&mut row);
        assert_eq!(
            row,
            [
                0., 0., 1., 1., 2., 2., 4., 4., -6., -1., 1., 2., 3., 4., 6., -4.
            ]
        );
    }

    #[test]
    fn rotation_matches_position_511() {
        for (compressed, expected) in [
            (
                false,
                [
                    [0.86328125, 0.5078125],
                    [-0.96484375, 0.265625],
                    [0.3515625, 0.9375],
                ],
            ),
            (
                true,
                [
                    [-0.28320313, 0.9609375],
                    [0.90625, 0.41992188],
                    [0.99609375, 0.0859375],
                ],
            ),
        ] {
            let mut row = [0.; HEAD];
            for index in (0..HEAD).step_by(2) {
                row[index] = 1.;
            }
            rotate(&mut row, &rotations(511, compressed));
            assert_eq!(row[446], 1.);
            for (index, pair) in [15, 18, 21].into_iter().zip(expected) {
                assert_eq!(row[448 + 2 * index..450 + 2 * index], pair);
            }
        }
    }

    #[test]
    fn device_projection_preparation_matches_host() -> Result<()> {
        let positions = [0, 1, 127, 128, 511, 65536, 1048575];
        let batch = positions.len();
        let mut values = DeviceBuffer::new(batch * 64 * HEAD)?;
        let mut gain = DeviceBuffer::new(LATENT)?;
        let mut angles = DeviceBuffer::new(batch * 64)?;
        let samples = |count| {
            (0..count)
                .map(|index| round((index as f32 * 0.017).sin()))
                .collect::<Vec<_>>()
        };
        for width in [HEAD, LATENT] {
            let mut input = samples(batch * width);
            input[..width].fill(0.);
            let weight = samples(width);
            values.upload(0, &input)?;
            gain.upload(0, &weight)?;
            check(unsafe {
                normalize_projection(values.address, gain.address, batch as i32, width as i32)
            })?;
            for row in input.chunks_exact_mut(width) {
                normalize(row, &weight);
            }
            assert_eq!(values.download(input.len())?, input);
        }
        for (heads, direction) in [(1, 1.), (64, 1.), (64, -1.)] {
            let mut input = samples(batch * heads * HEAD);
            let mut pairs = positions.map(|position| rotations(position, heads == 64));
            values.upload(0, &input)?;
            angles.upload(0, pairs.as_flattened())?;
            check(unsafe {
                rotate_heads(
                    values.address,
                    angles.address,
                    batch as i32,
                    heads as i32,
                    direction,
                )
            })?;
            for (sample, rotations) in input.chunks_exact_mut(heads * HEAD).zip(&mut pairs) {
                for sine in rotations.iter_mut().step_by(2) {
                    *sine *= direction;
                }
                for row in sample.as_chunks_mut::<HEAD>().0 {
                    rotate(row, rotations);
                }
            }
            assert_eq!(values.download(input.len())?, input);
        }
        Ok(())
    }

    #[test]
    fn unfinished_pair_survives_session_reopen() -> Result<()> {
        use crate::storage::session::{Layout, Restoration, Session};
        let directory = tempfile::tempdir()?;
        let layout = Layout {
            layers: 1,
            stride: HEAD,
            restoration: Restoration::Checkpoint { resident_rows: 512 },
        };
        {
            let mut store = Store::open(directory.path())?;
            let mut session = Session::start(&mut store, "pair", &[12], 2, layout, true)?;
            let pending = session.state(&mut store, "compressor/2", 2 * HEAD)?;
            assert!(!pool_pair(pending, 0, &mut [2.; HEAD], &[3f32.ln(); HEAD]));
            session.append(&mut store, 0, &[0.; HEAD])?;
            session.advance(12);
            session.commit(&mut store)?;
        }
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "pair", &[12, 13], 3, layout, true)?;
        assert_eq!(session.position(), 1);
        let pending = session.state(&mut store, "compressor/2", 2 * HEAD)?;
        let mut row = [6.; HEAD];
        assert!(pool_pair(pending, 1, &mut row, &[0.; HEAD]));
        assert!(row.iter().all(|value| (value - 3.).abs() < 1e-6));
        Ok(())
    }
}
