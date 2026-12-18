use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
use tokenizers::{
    NormalizedString, Normalizer, Tokenizer,
    normalizers::{
        Lowercase, NFD, NFKC, Replace, Sequence, Strip, StripAccents, replace::ReplacePattern,
    },
};

pub const LAYERS: [usize; 2] = [1, 14];
pub const ROWS: [usize; 2] = [384006168, 384016682];
const MULTIPLIERS: [[u64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];
const BUCKETS: [[u64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189,
        16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381,
        16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667,
        16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
        16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];

pub type RowNumbers = [[usize; 24]; 2];

pub fn token_map(path: &Path) -> Result<Vec<u32>> {
    let tokenizer = Tokenizer::from_file(path).map_err(anyhow::Error::from_boxed)?;
    let replace = |pattern: &str, value: &str| {
        Replace::new(ReplacePattern::Regex(pattern.into()), value)
            .map_err(anyhow::Error::from_boxed)
    };
    let normalizer = Sequence::new(vec![
        NFKC.into(),
        NFD.into(),
        StripAccents.into(),
        Lowercase.into(),
        replace(r"[ \t\r\n]+", " ")?.into(),
        replace("^ $", "\u{e000}")?.into(),
        Strip::new(true, true).into(),
        replace("\u{e000}", " ")?.into(),
    ]);
    let mut vocabulary = HashMap::new();
    let mut mapping = Vec::new();
    for token in 0..u32::try_from(tokenizer.get_vocab_size(true))? {
        let text = tokenizer
            .decode(&[token], false)
            .map_err(anyhow::Error::from_boxed)?;
        let key = if text.contains('\u{fffd}') {
            tokenizer.id_to_token(token).context("missing byte token")?
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut normalized)
                .map_err(anyhow::Error::from_boxed)?;
            match normalized.get() {
                "" => text,
                key => key.to_owned(),
            }
        };
        let next = vocabulary.len() as u32;
        mapping.push(*vocabulary.entry(key).or_insert(next));
    }
    ensure!(
        Sha256::digest(bytemuck::cast_slice(&mapping)).as_slice()
            == [
                198, 10, 134, 50, 46, 193, 123, 65, 66, 191, 239, 60, 87, 168, 216, 31, 180, 40,
                85, 12, 223, 72, 127, 136, 164, 50, 12, 181, 159, 228, 100, 129
            ],
        "expected DeepSeek-V4.1-Flash vocabulary"
    );
    Ok(mapping)
}

pub struct History([u64; 4]);

impl History {
    pub fn new(mapping: &[u32]) -> Self {
        Self([mapping[2].into(); 4])
    }

    pub fn advance(&mut self, mapping: &[u32], token: u32) -> Result<RowNumbers> {
        let current = mapping.get(token as usize).context("invalid text token")?;
        self.0.rotate_right(1);
        self.0[0] = (*current).into();
        Ok(std::array::from_fn(|layer| {
            let products: [u64; 4] = std::array::from_fn(|i| self.0[i] * MULTIPLIERS[layer][i]);
            let mut hash = products[0];
            let mut offset = 0;
            let mut rows = [0; 24];
            for (length, heads) in rows.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                hash ^= products[length + 1];
                for (head, row) in heads.iter_mut().enumerate() {
                    let size = BUCKETS[layer][length * 8 + head];
                    *row = (offset + hash % size) as usize;
                    offset += size;
                }
            }
            rows
        }))
    }
}

pub fn rows(mapping: &[u32], tokens: &[u32]) -> Result<Vec<RowNumbers>> {
    let mut history = History::new(mapping);
    tokens
        .iter()
        .map(|&token| history.advance(mapping, token))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_hash_matches_flash_rows() -> Result<()> {
        let mapping = [74, 75, 2, 76, 77, 78, 79];
        let tokens = [0, 1, 3, 4, 5, 6];
        let positions = rows(&mapping, &tokens)?;
        assert_eq!(positions[0][0][..3], [3989020, 19038837, 45135465]);
        assert_eq!(positions[5][0][..4], [400309, 17401814, 36403139, 60419715]);
        assert_eq!(
            positions[5][1][20..],
            [332026206, 347216945, 352505855, 378950875]
        );
        for (sizes, count) in BUCKETS.iter().zip(ROWS) {
            assert_eq!(sizes.iter().sum::<u64>(), count as u64);
        }
        assert_eq!(positions[5], rows(&mapping, &tokens[2..])?[3]);
        assert!(rows(&mapping, &[7]).is_err());
        Ok(())
    }
}
