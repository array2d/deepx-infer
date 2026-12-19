use crate::storage::{
    DeviceMapping,
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::{Result, ensure};

pub const SEGMENT_ROWS: usize = 32768;
pub const WIDTH: usize = 128;
pub const KEY_BYTES: usize = WIDTH / 2 + WIDTH / 32;
pub const SELECTED_ROWS: usize = 512;
const BLOCK_ROWS: usize = 8;
const BLOCKS: usize = 2048;
pub(super) const HEADS: usize = 32;
pub(super) const LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

unsafe extern "C" {
    fn index_scores(
        table: *const u64,
        query: *const f32,
        weights: *const f32,
        blocks: *const i32,
        scores: *mut f32,
        rows: i32,
        segments: i32,
        restricted: i32,
        reduce_blocks: i32,
    ) -> i32;
}

fn quantize(row: &[f32; WIDTH]) -> impl Iterator<Item = (u8, [u8; 32])> {
    row.as_chunks::<32>().0.iter().map(|group| {
        assert!(group.iter().all(|value| value.is_finite()));
        let maximum = group
            .iter()
            .map(|value| value.abs())
            .fold(6.0 * f32::MIN_POSITIVE, f32::max);
        let exponent = (maximum / 6.0).to_bits().div_ceil(1 << 23);
        let scale = f32::from_bits(exponent << 23);
        let codes = group.map(|value| {
            let magnitude = value.abs() / scale;
            let code = (magnitude * 2.0)
                .min(magnitude + 2.0)
                .min(magnitude * 0.5 + 4.0);
            code.round_ties_even() as u8 | ((value.is_sign_negative() as u8) << 3)
        });
        (exponent as u8, codes)
    })
}

pub fn encode_key(row: &[f32; WIDTH]) -> [u8; KEY_BYTES] {
    let mut packed = [0; KEY_BYTES];
    for (group, (exponent, codes)) in quantize(row).enumerate() {
        packed[WIDTH / 2 + group] = exponent;
        for (index, &[low, high]) in codes.as_chunks::<2>().0.iter().enumerate() {
            packed[group * 16 + index] = low | (high << 4);
        }
    }
    packed
}

pub struct Query {
    pub(super) heads: [[f32; WIDTH]; HEADS],
    pub(super) weights: [f32; HEADS],
}

impl Query {
    pub fn new(mut heads: [[f32; WIDTH]; HEADS], weights: [f32; HEADS]) -> Self {
        const VALUES: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        for head in &mut heads {
            let input = *head;
            for (group, (exponent, codes)) in head
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(quantize(&input))
            {
                let scale = f32::from_bits((exponent as u32) << 23);
                *group = codes.map(|code| {
                    let value = VALUES[code as usize & 7] * scale;
                    if code < 8 { value } else { -value }
                });
            }
        }
        Self {
            heads,
            weights: weights.map(super::text::round),
        }
    }
}

enum Search {
    Rows,
    Peaks,
    Candidates,
}

pub struct Index {
    segments: Vec<DeviceMapping>,
    table: DeviceBuffer<u64>,
    query: DeviceBuffer,
    weights: DeviceBuffer,
    blocks: DeviceBuffer<i32>,
    scores: DeviceBuffer,
}

pub struct Candidates<'a> {
    index: &'a mut Index,
    blocks: Vec<usize>,
    rows: usize,
}

pub(super) fn strongest(scores: &[f32], count: usize) -> Vec<usize> {
    let mut positions: Vec<_> = (0..scores.len()).collect();
    if scores.len() > count {
        positions.select_nth_unstable_by(count, |&left, &right| {
            scores[right]
                .partial_cmp(&scores[left])
                .unwrap()
                .then(left.cmp(&right))
        });
        positions.truncate(count);
        positions.sort_unstable();
    }
    positions
}

fn candidate_blocks(mut peaks: Vec<f32>) -> Vec<usize> {
    *peaks.last_mut().unwrap() = f32::INFINITY;
    strongest(&peaks, BLOCKS)
}

impl Index {
    pub fn new(segments: Vec<DeviceMapping>) -> Result<Self> {
        ensure!(
            !segments.is_empty()
                && segments
                    .iter()
                    .all(|key| key.bytes() == SEGMENT_ROWS * KEY_BYTES),
            "invalid index segments"
        );
        let addresses: Vec<_> = segments.iter().map(|key| key.address() as u64).collect();
        let mut table = DeviceBuffer::new(segments.len())?;
        table.upload(0, &addresses)?;
        Ok(Self {
            scores: DeviceBuffer::new(
                (SEGMENT_ROWS / BLOCK_ROWS * segments.len()).max(BLOCKS * BLOCK_ROWS),
            )?,
            segments,
            table,
            query: DeviceBuffer::new(HEADS * WIDTH)?,
            weights: DeviceBuffer::new(HEADS)?,
            blocks: DeviceBuffer::new(BLOCKS)?,
        })
    }

    fn score(&mut self, rows: usize, query: &Query, search: Search) -> Result<Vec<f32>> {
        ensure!(
            (1..=self.segments.len() * SEGMENT_ROWS).contains(&rows),
            "invalid index length {rows}"
        );
        let reduce = matches!(search, Search::Peaks);
        let count = if reduce {
            rows.div_ceil(BLOCK_ROWS)
        } else {
            rows
        };
        assert!(count <= self.scores.size);
        self.query.upload(0, query.heads.as_flattened())?;
        self.weights.upload(0, &query.weights)?;
        check(unsafe {
            index_scores(
                self.table.address,
                self.query.address,
                self.weights.address,
                self.blocks.address,
                self.scores.address,
                rows.try_into()?,
                self.segments.len().try_into()?,
                matches!(search, Search::Candidates).into(),
                reduce.into(),
            )
        })?;
        let scores = self.scores.download(count)?;
        ensure!(
            scores.iter().all(|score| score.is_finite()),
            "non-finite index score"
        );
        Ok(scores)
    }

    fn restrict(&mut self, visible: usize, blocks: Vec<usize>) -> Result<Candidates<'_>> {
        let end = (blocks.last().unwrap() + 1) * BLOCK_ROWS;
        let rows = blocks.len() * BLOCK_ROWS - end.saturating_sub(visible);
        self.blocks.upload(
            0,
            &blocks.iter().map(|&block| block as i32).collect::<Vec<_>>(),
        )?;
        Ok(Candidates {
            index: self,
            blocks,
            rows,
        })
    }

    fn search(&mut self, visible: usize, query: &Query) -> Result<(Vec<usize>, Vec<f32>)> {
        if visible <= SELECTED_ROWS * BLOCK_ROWS {
            let scores = self.score(visible, query, Search::Rows)?;
            let peaks = scores
                .chunks(BLOCK_ROWS)
                .map(|block| block.iter().copied().reduce(f32::max).unwrap())
                .collect();
            return Ok((strongest(&scores, SELECTED_ROWS), peaks));
        }
        let peaks = self.score(visible, query, Search::Peaks)?;
        let blocks = strongest(&peaks, SELECTED_ROWS);
        let rows = self.restrict(visible, blocks)?.select(query)?;
        Ok((rows, peaks))
    }

    pub fn select(&mut self, visible: usize, query: &Query) -> Result<Vec<usize>> {
        if visible <= SELECTED_ROWS {
            return Ok((0..visible).collect());
        }
        Ok(self.search(visible, query)?.0)
    }

    pub fn shortlist(
        &mut self,
        visible: usize,
        query: &Query,
    ) -> Result<(Vec<usize>, Candidates<'_>)> {
        let (selected, peaks) = self.search(visible, query)?;
        Ok((selected, self.restrict(visible, candidate_blocks(peaks))?))
    }
}

impl Candidates<'_> {
    pub fn select(&mut self, query: &Query) -> Result<Vec<usize>> {
        let scores = self.index.score(self.rows, query, Search::Candidates)?;
        Ok(strongest(&scores, SELECTED_ROWS)
            .into_iter()
            .map(|slot| self.blocks[slot / BLOCK_ROWS] * BLOCK_ROWS + slot % BLOCK_ROWS)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_codes_round_to_even_and_scale_by_group() {
        let mut key = [0.; WIDTH];
        key[..10].copy_from_slice(&[0., -0.5, 1., -1.5, 2., -3., 4., -6., 0.75, 5.]);
        key[32] = 6.01;
        key[64] = -1.5;
        assert_eq!(&encode_key(&key)[..5], &[0x90, 0xb2, 0xd4, 0xf6, 0x62]);
        assert_eq!(&encode_key(&key)[64..], &[127, 128, 125, 1]);
        let query = Query::new([key; HEADS], [1.; HEADS]);
        assert_eq!(&query.heads[0][8..10], &[1., 4.]);
        assert_eq!(query.heads[0][32], 6.);
        assert_eq!(query.heads[0][64], -1.5);
    }

    #[test]
    fn rank_visible_rows_before_expanding_candidates() {
        let mut scores = vec![-2.; BLOCKS * BLOCK_ROWS + BLOCK_ROWS];
        scores[1] = -3.;
        scores[512] = -1.;
        scores[BLOCK_ROWS * (BLOCKS - 1) + 1] = -1.;
        scores[BLOCKS * BLOCK_ROWS..].fill(-10.);
        for length in [511, 512, 513] {
            let rows = strongest(&scores[..length], SELECTED_ROWS);
            assert_eq!(rows.len(), length.min(SELECTED_ROWS));
            assert_eq!(rows.contains(&1), length <= SELECTED_ROWS);
            assert_eq!(rows.last(), Some(&(length - 1)));
        }
        for length in [16383, 16384, 16385, 16392] {
            let peaks = scores[..length]
                .chunks(BLOCK_ROWS)
                .map(|block| block.iter().copied().reduce(f32::max).unwrap())
                .collect();
            let blocks = candidate_blocks(peaks);
            assert_eq!(blocks.len(), BLOCKS);
            assert_eq!(blocks[BLOCKS - 1], (length - 1) / BLOCK_ROWS);
            assert!(blocks.contains(&(BLOCKS - 1)));
            assert_eq!(blocks.contains(&(BLOCKS - 2)), length <= 16384);
        }
    }
}
