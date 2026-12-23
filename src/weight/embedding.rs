use super::{
    Tensor, Weights,
    encoding::{Encoding, float8_e4_m3, float8_e8_m0},
};
use crate::storage::Store;
use anyhow::{Result, ensure};
use half::bf16 as Float16E8M7;
use rayon::prelude::*;
use std::sync::LazyLock;

static SCALED_VALUES: LazyLock<[[Float16E8M7; 256]; 256]> = LazyLock::new(|| {
    std::array::from_fn(|exponent| {
        let factor = float8_e8_m0(exponent as u8);
        std::array::from_fn(|code| Float16E8M7::from_f32(float8_e4_m3(code as u8) * factor))
    })
});

impl Tensor {
    fn row_range(&self, name: &str, row: usize) -> Result<(usize, std::ops::Range<usize>)> {
        ensure!(row < self.rows, "embedding row outside {name}");
        let capacity = self.page_rows();
        let start = row % capacity * self.stride;
        Ok((row / capacity, start..start + self.stride))
    }

    fn row_bytes<'a>(&self, store: &'a Store, name: &str, row: usize) -> Result<&'a [u8]> {
        let (page, range) = self.row_range(name, row)?;
        Ok(&store.weight_page(name, page)?[range])
    }

    fn bind_rows<'a>(
        &'a self,
        store: &'a Store,
        name: &'a str,
    ) -> impl FnMut(usize) -> Result<&'a [u8]> {
        let mut pages = vec![None; self.rows.div_ceil(self.page_rows())];
        move |row| {
            let (page, range) = self.row_range(name, row)?;
            let data = match pages[page] {
                Some(data) => data,
                None => {
                    let data = store.weight_page(name, page)?;
                    pages[page] = Some(data);
                    data
                }
            };
            Ok(&data[range])
        }
    }
}

pub(crate) struct ScaledEmbedding {
    weight: String,
    scale: String,
    codes: Tensor,
    exponents: Tensor,
}

impl Weights {
    pub(crate) fn embedding_into(
        &self,
        store: &mut Store,
        name: &str,
        row: usize,
        output: &mut [f32],
    ) -> Result<()> {
        ensure!(
            self.shape(name)?.0 == output.len()
                && self.tensors[name].format == Encoding::Float16E8M7,
            "embedding layout {name}"
        );
        let data = self.tensors[name].row_bytes(store, name, row)?;
        for (value, &bytes) in output.iter_mut().zip(data.as_chunks::<2>().0) {
            *value = Float16E8M7::from_le_bytes(bytes).to_f32();
        }
        Ok(())
    }

    #[cfg(feature = "prefill-cublas")]
    pub(crate) fn embedding_rows(
        &self,
        store: &Store,
        name: &str,
        tokens: impl Iterator<Item = u32>,
        out: &mut [f32],
    ) -> Result<()> {
        let width = self.shape(name)?.0;
        ensure!(
            width > 0 && self.tensors[name].format == Encoding::Float16E8M7,
            "embedding layout {name}"
        );
        let mut read = self.tensors[name].bind_rows(store, name);
        let selected = tokens
            .map(|token| read(token as usize))
            .collect::<Result<Vec<_>>>()?;
        ensure!(out.len() == selected.len() * width, "embedding row count");
        out.par_chunks_exact_mut(width)
            .zip(selected.par_iter())
            .with_min_len(16)
            .for_each(|(target, src)| {
                for (value, &bytes) in target.iter_mut().zip(src.as_chunks::<2>().0) {
                    *value = Float16E8M7::from_le_bytes(bytes).to_f32();
                }
            });
        Ok(())
    }

    pub(crate) fn scaled_embedding(&self, name: &str) -> Result<ScaledEmbedding> {
        let weight = format!("{name}/weight");
        let scale = format!("{name}/scale");
        let (width, count) = self.shape(&weight)?;
        ensure!(
            self.shape(&scale)? == (width / 32, count)
                && width.is_multiple_of(32)
                && self.tensors[&weight].format == Encoding::Float8E4M3
                && self.tensors[&scale].format == Encoding::Float8E8M0,
            "invalid scaled embedding {name}"
        );
        Ok(ScaledEmbedding {
            codes: self.tensors[&weight],
            exponents: self.tensors[&scale],
            weight,
            scale,
        })
    }
}

impl ScaledEmbedding {
    pub(crate) fn gather(&self, store: &Store, rows: &[usize]) -> Result<Vec<Float16E8M7>> {
        let mut values = vec![Float16E8M7::ZERO; rows.len() * self.codes.columns];
        self.gather_into(store, rows.iter().copied(), &mut values)?;
        Ok(values)
    }

    #[cfg(feature = "prefill-cublas")]
    pub(crate) fn gather_codes(
        &self,
        store: &Store,
        rows: impl Iterator<Item = usize>,
        output: &mut [u8],
    ) -> Result<()> {
        let width = self.codes.columns;
        // Bind page slices once under Store's borrow before splitting the
        // reads. Keep only row indices on the serial path.
        let rows: Vec<_> = rows.collect();
        let n = rows.len() * width;
        ensure!(
            width > 0 && output.len() == n + n / 32,
            "engram packed output size"
        );
        let (codes, scales) = output.split_at_mut(n);
        let pages = |tensor: &Tensor, name: &str| {
            (0..tensor.rows.div_ceil(tensor.page_rows()))
                .map(|i| store.weight_page(name, i))
                .collect::<Result<Vec<_>>>()
        };
        let weights = pages(&self.codes, &self.weight)?;
        let factors = pages(&self.exponents, &self.scale)?;
        let cap = self.codes.page_rows();
        let block = self.exponents.page_rows();
        codes
            .par_chunks_exact_mut(width)
            .zip(scales.par_chunks_exact_mut(width / 32))
            .zip(rows.par_iter())
            .with_min_len(256)
            .try_for_each(|((a, b), &row)| -> Result<()> {
                ensure!(row < self.codes.rows, "engram row outside table");
                let x = row % cap * width;
                let y = row % block * (width / 32);
                a.copy_from_slice(&weights[row / cap][x..x + width]);
                b.copy_from_slice(&factors[row / block][y..y + width / 32]);
                Ok(())
            })?;
        Ok(())
    }

    pub(crate) fn gather_into(
        &self,
        store: &Store,
        rows: impl Iterator<Item = usize>,
        output: &mut [Float16E8M7],
    ) -> Result<()> {
        let mut weight = self.codes.bind_rows(store, &self.weight);
        let mut scale = self.exponents.bind_rows(store, &self.scale);
        let selected = rows
            .map(|row| {
                let codes = weight(row)?;
                let scales = scale(row)?;
                Ok((codes.as_chunks::<32>().0, scales))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            output.len() == selected.len() * self.codes.columns,
            "embedding output size"
        );
        let scaled = &*SCALED_VALUES;
        output
            .par_chunks_exact_mut(self.codes.columns)
            .zip(selected.par_iter())
            .with_min_len(96)
            .for_each(|(row, &(codes, scales))| {
                for ((block, &exponent), destination) in
                    codes.iter().zip(scales).zip(row.as_chunks_mut::<32>().0)
                {
                    let values = &scaled[usize::from(exponent)];
                    for index in 0..32 {
                        destination[index] = values[usize::from(block[index])];
                    }
                }
            });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight::{PAGE_BYTES, Source};

    #[test]
    fn all_scaled_codes_match_scalar_conversion() {
        for (exponent, values) in SCALED_VALUES.iter().enumerate() {
            let factor = float8_e8_m0(exponent as u8);
            for (code, value) in values.iter().enumerate() {
                let expected = Float16E8M7::from_f32(float8_e4_m3(code as u8) * factor);
                assert_eq!(value.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn scaled_rows_across_independent_page_boundaries() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let boundary = PAGE_BYTES / 256;
        let count = boundary + 1;
        let mut data = vec![0; count * 256];
        data[PAGE_BYTES - 256..PAGE_BYTES].fill(0x38);
        data[PAGE_BYTES..].fill(0xc0);
        let mut factors = vec![127; count * 8];
        factors[boundary * 8] = 128;
        factors[boundary * 8 + 7] = 126;
        let mut source = Source::default();
        source.insert(
            "table/weight",
            Tensor::new(256, count, Encoding::Float8E4M3)?,
            &data,
        )?;
        source.insert(
            "table/scale",
            Tensor::new(8, count, Encoding::Float8E8M0)?,
            &factors,
        )?;
        let weights = source.publish(&mut Store::open(directory.path())?)?;
        let reader = Store::open(directory.path())?;
        assert_eq!(
            reader.langtype("/weights/table/weight/1")?,
            "[1,256]float8/e4m3"
        );
        assert_eq!(
            reader.langtype("/weights/table/scale/0")?,
            format!("[{count},8]float8/e8m0")
        );
        let embedding = weights.scaled_embedding("table")?;
        #[cfg(feature = "prefill-cublas")]
        {
            let mut bytes = vec![0; 3 * 264];
            embedding.gather_codes(
                &reader,
                [boundary, boundary - 1, boundary].into_iter(),
                &mut bytes,
            )?;
            assert_eq!(bytes[..256], [0xc0; 256]);
            assert_eq!(bytes[256..512], [0x38; 256]);
            assert_eq!(bytes[768], 128);
            assert_eq!(bytes[775], 126);
            assert!(
                embedding
                    .gather_codes(&reader, [count].into_iter(), &mut bytes)
                    .is_err()
            );
        }
        let values = embedding.gather(&reader, &[boundary, boundary - 1, boundary])?;
        assert_eq!(values.len(), 3 * 256);
        assert_eq!(values[..32], [Float16E8M7::from_f32(-4.0); 32]);
        assert_eq!(values[32..224], [Float16E8M7::from_f32(-2.0); 192]);
        assert_eq!(values[224..256], [Float16E8M7::from_f32(-1.0); 32]);
        assert_eq!(values[256..512], [Float16E8M7::ONE; 256]);
        assert_eq!(values[512..], values[..256]);
        let mut output = vec![Float16E8M7::NAN; 1024 * 256];
        let rows = [boundary, boundary - 1].into_iter().cycle().take(1024);
        embedding.gather_into(&reader, rows, &mut output)?;
        for pair in output.chunks_exact(512) {
            assert_eq!(pair, &values[..512]);
        }
        assert!(embedding.gather(&reader, &[count]).is_err());
        Ok(())
    }
}
