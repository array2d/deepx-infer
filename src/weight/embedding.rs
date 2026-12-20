use super::{
    Weights,
    encoding::{Encoding, float8_e4_m3},
};
use crate::storage::Store;
use anyhow::{Result, ensure};
use half::bf16 as Float16E8M7;

impl Weights {
    fn row_bytes<'a>(&self, store: &'a mut Store, name: &str, row: usize) -> Result<&'a [u8]> {
        let tensor = &self.tensors[name];
        ensure!(row < tensor.rows, "embedding row outside {name}");
        let page = store.weight_page(name, row / tensor.page_rows())?;
        let start = row % tensor.page_rows() * tensor.stride;
        Ok(&page[start..start + tensor.stride])
    }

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
        let data = self.row_bytes(store, name, row)?;
        for (value, &bytes) in output.iter_mut().zip(data.as_chunks::<2>().0) {
            *value = Float16E8M7::from_le_bytes(bytes).to_f32();
        }
        Ok(())
    }

    pub fn gather_scaled(
        &self,
        store: &mut Store,
        name: &str,
        rows: &[usize],
    ) -> Result<Vec<Float16E8M7>> {
        let mut values = Vec::new();
        self.visit_scaled(store, name, rows, |value| values.push(value))?;
        Ok(values)
    }

    pub(crate) fn visit_scaled(
        &self,
        store: &mut Store,
        name: &str,
        rows: &[usize],
        mut emit: impl FnMut(Float16E8M7),
    ) -> Result<()> {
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
        for &row in rows {
            let factors = self.read(store, &scale, row, 1)?;
            let data = self.row_bytes(store, &weight, row)?;
            for (block, factor) in data.as_chunks::<32>().0.iter().zip(factors) {
                for &code in block {
                    emit(Float16E8M7::from_f32(float8_e4_m3(code) * factor));
                }
            }
        }
        Ok(())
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
        assert_eq!(
            reader.langtype("/weights/table/weight/1")?,
            "[1,256]float8/e4m3"
        );
        assert_eq!(
            reader.langtype("/weights/table/scale/0")?,
            format!("[{count},8]uint8")
        );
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
