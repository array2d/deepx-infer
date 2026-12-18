use super::super::{TokenBlock, Workspace};
use super::{
    experts::{LAYERS, WIDTH},
    projection::{Projections, SOURCES, window_rows},
    text::{normalize, round, vector},
};
use crate::storage::session::Session;
use crate::{
    nn::functional::sigmoid,
    storage::{
        Store,
        cuda_memory::{DeviceBuffer, check},
    },
};
use anyhow::Result;

const HEAD: usize = 512;
const WINDOW: usize = 128;

unsafe extern "C" {
    fn attend_shared(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        length: i32,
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

fn visible(layer: usize, length: usize) -> impl Iterator<Item = (usize, usize)> {
    let source = SOURCES.partition_point(|&start| start <= layer);
    let ratio = if layer < 20 { 2 } else { 1 };
    let count = if source == 0 { 0 } else { length / ratio };
    (length.saturating_sub(WINDOW)..length)
        .map(move |position| (layer, position))
        .chain((1..=count).map(move |group| (LAYERS + source - 1, group * ratio - 1)))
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

struct Compressed {
    source: usize,
    rows: Vec<f32>,
    scores: Option<Vec<f32>>,
    gain: Vec<f32>,
}

pub(super) struct Attention {
    sink: DeviceBuffer,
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
            addresses: DeviceBuffer::new(WINDOW + 512)?,
        })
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
        let mut compressed = if let Ok(source) = SOURCES.binary_search(&layer) {
            let path = format!("{root}/compressor");
            Some(Compressed {
                source: LAYERS + source,
                rows: projections.forward(work, &format!("{path}/wkv"), input)?,
                scores: (layer < 20)
                    .then(|| projections.forward(work, &format!("{path}/wgate"), input))
                    .transpose()?,
                gain: vector(store, &format!("{path}/norm/weight"), HEAD)?,
            })
        } else {
            None
        };
        let positions = blocks.iter().flat_map(|block| {
            block.session.position()..block.session.position() + block.tokens.len()
        });
        for (row, position) in keys.as_chunks_mut::<HEAD>().0.iter_mut().zip(positions) {
            normalize(row, &gain);
            rotate(row, position, layer >= 2, false);
        }
        let keys = window_rows(work, &keys)?;
        let mut index = 0;
        for block in blocks {
            for offset in 0..block.tokens.len() {
                measure!("attention_position");
                let position = block.session.position() + offset;
                let range = index * HEAD..(index + 1) * HEAD;
                block
                    .session
                    .append_at(store, layer, position, &keys[range.clone()])?;
                if let Some(cache) = &mut compressed {
                    let row = &mut cache.rows[range.clone()];
                    let score = cache.scores.as_ref().map(|scores| &scores[range]);
                    compress(
                        store,
                        block.session,
                        layer,
                        position,
                        row,
                        score,
                        &cache.gain,
                    )?;
                    block
                        .session
                        .append_at(store, cache.source, position, row)?;
                }
                let pointers = visible(layer, position + 1)
                    .map(|(source, row)| block.session.history.row_address(source, row))
                    .collect::<Vec<_>>();
                self.addresses.upload(0, &pointers)?;
                let query = &mut queries[index * 64 * HEAD..(index + 1) * 64 * HEAD];
                rotate(query, position, layer >= 2, false);
                work.input.upload(0, query)?;
                check(unsafe {
                    attend_shared(
                        work.input.address,
                        self.addresses.address,
                        self.sink.address.add(layer * 64),
                        work.output.address,
                        pointers.len() as i32,
                    )
                })?;
                query.copy_from_slice(&work.output.download(query.len())?);
                rotate(query, position, layer >= 2, true);
                index += 1;
            }
        }
        assert_eq!(index * WIDTH, input.len());
        let output = projections.forward(work, &format!("{root}/wo_a"), &queries)?;
        projections.forward(work, &format!("{root}/wo_b"), &output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_and_finished_groups() {
        for length in [1, 2, 127, 128, 129, 511, 512] {
            for (layer, source, ratio) in [
                (0, 0, 0),
                (1, 0, 0),
                (2, 40, 2),
                (7, 40, 2),
                (8, 41, 2),
                (14, 42, 2),
                (19, 42, 2),
                (20, 43, 1),
                (39, 43, 1),
            ] {
                let mut expected = (0..length)
                    .filter(|&row| row + 128 >= length)
                    .map(|row| (layer, row))
                    .collect::<Vec<_>>();
                if ratio > 0 {
                    expected.extend(
                        (0..length)
                            .filter(|row| (row + 1) % ratio == 0)
                            .map(|row| (source, row)),
                    );
                }
                assert_eq!(visible(layer, length).collect::<Vec<_>>(), expected);
            }
        }
    }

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
