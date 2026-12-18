use super::{Source, Tensor, encoding::Encoding};
use anyhow::{Result, bail, ensure};
use safetensors::{Dtype, SafeTensors};

pub fn parse(mapping: &[u8]) -> Result<Source<'_>> {
    let archive = SafeTensors::deserialize(mapping)?;
    let mut source = Source::default();
    for (name, tensor) in archive.tensors() {
        ensure!(
            tensor.dtype() == Dtype::BF16,
            "expected float16/e8m7 for {name}"
        );
        let (rows, columns) = match *tensor.shape() {
            [length] => (1, length),
            [rows, columns] => (rows, columns),
            _ => bail!("unsupported rank for {name}"),
        };
        source.insert(
            &name,
            Tensor::new(columns, rows, Encoding::Float16E8M7)?,
            tensor.data(),
        )?;
    }
    Ok(source)
}

impl<'a> Source<'a> {
    pub fn import_matrix(
        &mut self,
        archive: &SafeTensors<'a>,
        name: &str,
        path: &str,
        shape: [usize; 2],
        dtype: Dtype,
    ) -> Result<()> {
        let tensor = archive.tensor(name)?;
        ensure!(
            tensor.shape() == shape && tensor.dtype() == dtype,
            "invalid matrix {name}"
        );
        let format = match dtype {
            Dtype::F8_E4M3 => Encoding::Float8E4M3,
            Dtype::F8_E8M0 => Encoding::Float8E8M0,
            Dtype::BF16 => Encoding::Float16E8M7,
            _ => bail!("unsupported matrix encoding for {name}"),
        };
        self.insert(
            path,
            Tensor::new(shape[1], shape[0], format)?,
            tensor.data(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{TensorView, serialize};

    #[test]
    fn scaled_tensor_layout_is_checked_before_publication() -> Result<()> {
        let view = TensorView::new(Dtype::F8_E8M0, vec![2, 8], &[127; 16])?;
        let bytes = serialize([("embed.scale", view)], None)?;
        let archive = SafeTensors::deserialize(&bytes)?;
        let mut source = Source::default();
        let mut insert = |shape, dtype| {
            source.import_matrix(&archive, "embed.scale", "embedding/scale", shape, dtype)
        };
        assert!(insert([8, 2], Dtype::F8_E8M0).is_err());
        assert!(insert([2, 8], Dtype::F8_E4M3).is_err());
        insert([2, 8], Dtype::F8_E8M0)?;
        source.require("embedding/scale", 8, 2)
    }
}
