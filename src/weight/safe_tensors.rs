use super::{Source, Tensor, encoding::Encoding};
use anyhow::{Result, bail, ensure};
use safetensors::{Dtype, SafeTensors};

pub fn parse(mapping: &[u8]) -> Result<Source<'_>> {
    let mut source = Source::default();
    source.insert_dense(mapping, "")?;
    Ok(source)
}

impl<'a> Source<'a> {
    pub(crate) fn insert_dense(&mut self, mapping: &'a [u8], prefix: &str) -> Result<()> {
        let archive = SafeTensors::deserialize(mapping)?;
        for (name, tensor) in archive.tensors() {
            ensure!(
                tensor.dtype() == Dtype::BF16,
                "expected float16/e8m7 for {name}"
            );
            let (rows, columns) = match *tensor.shape() {
                [length] => (1, length),
                [rows, columns] => (rows, columns),
                [2, 2, 4096] if prefix == "draft." && name.ends_with(".base_kernel") => (4, 4096),
                _ => bail!("unsupported tensor {name}"),
            };
            self.insert(
                &format!("{prefix}{name}"),
                Tensor::new(columns, rows, Encoding::Float16E8M7)?,
                tensor.data(),
            )?;
        }
        Ok(())
    }

    pub fn import_matrix(
        &mut self,
        data: &'a [u8],
        path: &str,
        shape: [usize; 2],
        dtype: Dtype,
    ) -> Result<()> {
        let format = match dtype {
            Dtype::F8_E4M3 => Encoding::Float8E4M3,
            Dtype::F8_E8M0 => Encoding::Float8E8M0,
            Dtype::BF16 => Encoding::Float16E8M7,
            _ => bail!("unsupported matrix encoding for {path}"),
        };
        self.insert(path, Tensor::new(shape[1], shape[0], format)?, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_tensor_layout_is_checked_before_publication() -> Result<()> {
        let mut source = Source::default();
        let mut insert =
            |shape, dtype| source.import_matrix(&[127; 16], "embedding/scale", shape, dtype);
        assert!(insert([2, 7], Dtype::F8_E8M0).is_err());
        assert!(insert([2, 8], Dtype::I8).is_err());
        insert([2, 8], Dtype::F8_E8M0)?;
        source.require("embedding/scale", 8, 2)
    }
}
