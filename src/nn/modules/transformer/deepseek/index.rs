include!(concat!(env!("OUT_DIR"), "/indexed_layout.rs"));

const _: () = {
    assert!(PAGE_ROWS == crate::storage::session::PAGE_ROWS);
    assert!(CONTEXT_TOKENS == SEGMENTS * SEGMENT_ROWS);
    assert!(INDEX_OFFSET == WINDOW_PAGES + super::SOURCES.len() * SEGMENTS);
    assert!(TABLE_SIZE == INDEX_OFFSET + super::SOURCES.len() * SEGMENTS);
    assert!(SELECTED_ROWS.is_multiple_of(ATTENTION_BLOCK_ROWS));
    assert!(SCORE_ROWS < 1 << 18);
    assert!(ROTATION_ROWS * 64 <= i32::MAX as usize);
};

pub const WIDTH: usize = 128;
pub const KEY_BYTES: usize = WIDTH / 2 + WIDTH / 32;
pub const SELECTED_ROWS: usize = 512;
pub(super) const HEADS: usize = 32;
pub(super) const LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

#[cfg(test)]
pub(crate) mod reference {
    use super::*;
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
        pub(crate) heads: [[f32; WIDTH]; HEADS],
        pub(crate) weights: [f32; HEADS],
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
                weights: weights.map(super::super::text::round),
            }
        }
    }

    pub(crate) fn strongest(scores: &[f32], count: usize) -> Vec<usize> {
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
}
