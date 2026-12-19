use super::super::{TokenBlock, Workspace};
use super::{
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
    fn attend_shared(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        batch: i32,
    ) -> i32;
}

fn rotate(values: &mut [f32], position: usize, compressed: bool, inverse: bool) {
    let base: f32 = if compressed { 160000.0 } else { 10000.0 };
    let correction =
        |rotations: f32| 32.0 * (65536.0 / (rotations * std::f32::consts::TAU)).ln() / base.ln();
    let low = correction(32.0).floor();
    let high = correction(1.0).ceil();
    for index in 0..32 {
        let mut frequency = base.powf(-(index as f32) / 32.0);
        if compressed {
            let ramp = ((index as f32 - low) / (high - low)).clamp(0.0, 1.0);
            frequency = frequency / 16.0 * ramp + frequency * (1.0 - ramp);
        }
        let (sine, cosine) = (position as f32 * frequency).sin_cos();
        let sine = if inverse { -sine } else { sine };
        for head in values.as_chunks_mut::<HEAD>().0 {
            let offset = HEAD - 64 + index * 2;
            let (left, right) = (head[offset], head[offset + 1]);
            head[offset] = round(left * cosine - right * sine);
            head[offset + 1] = round(left * sine + right * cosine);
        }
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
    rotate(row, start, true, false);
    quantize_compressed(row);
    Ok(())
}

pub(super) struct Attention {
    sink: DeviceBuffer,
    records: DeviceBuffer<u64>,
    addresses: DeviceBuffer<u64>,
}

impl Attention {
    pub(super) fn new(store: &mut Store) -> Result<Self> {
        let mut sink = DeviceBuffer::new(LAYERS * 64)?;
        for layer in 0..LAYERS {
            let data = store.weight_page(&format!("deepseek/layers/{layer}/attn/attn_sink"), 0)?;
            anyhow::ensure!(data.len() == 64 * 4, "attention sink length");
            sink.upload(layer * 64, bytemuck::cast_slice(data))?;
        }
        Ok(Self {
            sink,
            records: DeviceBuffer::new(2)?,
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
        }
        self.records.upload(0, records.as_flattened())
    }

    pub(super) fn forward(
        &mut self,
        store: &mut Store,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
        projections: &Projections,
        layer: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        measure!("attention");
        let root = format!("layers/{layer}/attn");
        let mut latent = projections.forward(work, &format!("{root}/wq_a"), input)?;
        let gain = vector(store, &format!("{root}/q_norm/weight"), 1280)?;
        for row in latent.as_chunks_mut::<1280>().0 {
            normalize(row, &gain);
        }
        let mut queries = projections.forward(work, &format!("{root}/wq_b"), &latent)?;
        let mut keys = projections.forward(work, &format!("{root}/wkv"), input)?;
        let gain = vector(store, &format!("{root}/kv_norm/weight"), HEAD)?;
        let batch = input.len() / WIDTH;
        for ((row, query), position) in keys
            .as_chunks_mut::<HEAD>()
            .0
            .iter_mut()
            .zip(queries.as_chunks_mut::<{ 64 * HEAD }>().0)
            .zip(blocks.iter().flat_map(TokenBlock::positions))
        {
            normalize(row, &gain);
            rotate(row, position, layer >= 2, false);
            rotate(query, position, layer >= 2, false);
        }
        let sources = SOURCES.partition_point(|&first| first <= layer);
        let source = if sources == 0 {
            0
        } else {
            LAYERS + sources - 1
        };
        let write_compressed = SOURCES.contains(&layer);
        let ratio = if layer < 20 { 2 } else { 1 };
        let compressed = if write_compressed {
            let path = format!("{root}/compressor");
            let mut rows = projections.forward(work, &format!("{path}/wkv"), input)?;
            let scores = (ratio == 2)
                .then(|| projections.forward(work, &format!("{path}/wgate"), input))
                .transpose()?;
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
            Some(rows)
        } else {
            None
        };
        {
            measure!("cache_batch");
            work.input.upload(0, &keys)?;
            quantize(work, keys.len())?;
            if let Some(rows) = compressed {
                work.output.upload(0, &rows)?;
            }
            check(unsafe {
                cache_shared(
                    self.records.address,
                    work.input.address,
                    work.output.address,
                    self.addresses.address,
                    batch.try_into()?,
                    layer as i32,
                    ratio,
                    source as i32,
                    write_compressed.into(),
                )
            })?;
        }
        {
            measure!("attention_batch");
            work.input.upload(0, &queries)?;
            check(unsafe {
                attend_shared(
                    work.input.address,
                    self.addresses.address,
                    self.sink.address.add(layer * 64),
                    work.output.address,
                    batch.try_into()?,
                )
            })?;
            queries = work.output.download(queries.len())?;
        }
        for (query, position) in queries
            .as_chunks_mut::<{ 64 * HEAD }>()
            .0
            .iter_mut()
            .zip(blocks.iter().flat_map(TokenBlock::positions))
        {
            rotate(query, position, layer >= 2, true);
        }
        let output = projections.forward(work, &format!("{root}/wo_a"), &queries)?;
        projections.forward(work, &format!("{root}/wo_b"), &output)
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
            rotate(&mut row, 511, compressed, false);
            assert_eq!(row[446], 1.);
            for (index, pair) in [15, 18, 21].into_iter().zip(expected) {
                assert_eq!(row[448 + 2 * index..450 + 2 * index], pair);
            }
        }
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
