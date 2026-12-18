use super::{Weights, encoding::Encoding};
use crate::storage::Store;
use anyhow::{Result, ensure};
use half::bf16 as Float16E8M7;

impl Weights {
    pub fn gather_scaled(
        &self,
        store: &mut Store,
        name: &str,
        rows: &[usize],
    ) -> Result<Vec<Float16E8M7>> {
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
        let mut values = Vec::with_capacity(rows.len() * width);
        for &row in rows {
            let factors = self.read(store, &scale, row, 1)?;
            let data = self.read(store, &weight, row, 1)?;
            for (block, factor) in data.as_chunks::<32>().0.iter().zip(factors) {
                values.extend(
                    block
                        .iter()
                        .map(|value| Float16E8M7::from_f32(value * factor)),
                );
            }
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight::{PAGE_BYTES, Source, Tensor};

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
        let values =
            weights.gather_scaled(&mut reader, "table", &[boundary, boundary - 1, boundary])?;
        assert_eq!(values.len(), 3 * 256);
        assert_eq!(values[..32], [Float16E8M7::from_f32(-4.0); 32]);
        assert_eq!(values[32..224], [Float16E8M7::from_f32(-2.0); 192]);
        assert_eq!(values[224..256], [Float16E8M7::from_f32(-1.0); 32]);
        assert_eq!(values[256..512], [Float16E8M7::ONE; 256]);
        assert_eq!(values[512..], values[..256]);
        assert!(
            weights
                .gather_scaled(&mut reader, "table", &[count])
                .is_err()
        );
        Ok(())
    }
}
