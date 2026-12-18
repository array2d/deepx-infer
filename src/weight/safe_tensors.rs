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
