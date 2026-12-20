use super::{
    Tensor, Weights,
    encoding::{Encoding, float8_e4_m3, float8_e8_m0},
};
use crate::storage::Store;
use anyhow::{Result, ensure};
use half::bf16 as Float16E8M7;
use std::sync::LazyLock;

static SCALED_VALUES: LazyLock<[[Float16E8M7; 256]; 256]> = LazyLock::new(|| {
    std::array::from_fn(|exponent| {
        let factor = float8_e8_m0(exponent as u8);
        std::array::from_fn(|code| Float16E8M7::from_f32(float8_e4_m3(code as u8) * factor))
    })
});

impl Tensor {
    fn row_bytes<'a>(&self, store: &'a Store, name: &str, row: usize) -> Result<&'a [u8]> {
        ensure!(row < self.rows, "embedding row outside {name}");
        let page = store.weight_page(name, row / self.page_rows())?;
        let start = row % self.page_rows() * self.stride;
        Ok(&page[start..start + self.stride])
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
        let mut values = Vec::with_capacity(rows.len() * self.codes.columns);
        self.visit(store, rows, |value| values.push(value))?;
        Ok(values)
    }

    pub(crate) fn visit(
        &self,
        store: &Store,
        rows: &[usize],
        mut emit: impl FnMut(Float16E8M7),
    ) -> Result<()> {
        let scaled = &*SCALED_VALUES;
        for &row in rows {
            let factors = self.exponents.row_bytes(store, &self.scale, row)?;
            let data = self.codes.row_bytes(store, &self.weight, row)?;
            for (block, &exponent) in data.as_chunks::<32>().0.iter().zip(factors) {
                let values = &scaled[usize::from(exponent)];
                for &code in block {
                    emit(values[usize::from(code)]);
                }
            }
        }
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
        let mut reader = Store::open(directory.path())?;
        assert_eq!(
            reader.langtype("/weights/table/weight/1")?,
            "[1,256]float8/e4m3"
        );
        assert_eq!(
            reader.langtype("/weights/table/scale/0")?,
            format!("[{count},8]float8/e8m0")
        );
        let embedding = weights.scaled_embedding("table")?;
        let values = embedding.gather(&reader, &[boundary, boundary - 1, boundary])?;
        assert_eq!(values.len(), 3 * 256);
        assert_eq!(values[..32], [Float16E8M7::from_f32(-4.0); 32]);
        assert_eq!(values[32..224], [Float16E8M7::from_f32(-2.0); 192]);
        assert_eq!(values[224..256], [Float16E8M7::from_f32(-1.0); 32]);
        assert_eq!(values[256..512], [Float16E8M7::ONE; 256]);
        assert_eq!(values[512..], values[..256]);
        assert!(embedding.gather(&reader, &[count]).is_err());
        Ok(())
    }
}
