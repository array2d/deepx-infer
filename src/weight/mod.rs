mod embedding;
pub(crate) use embedding::ScaledEmbedding;
mod encoding;
#[cfg(test)]
pub(crate) use encoding::float8_e4_m3;
pub mod gguf;
pub mod safe_tensors;

use crate::{
    nn::{Linear, modules::linear::ProjectionFormat},
    storage::{DeviceMapping, Store},
};
use anyhow::{Context, Result, ensure};
use encoding::{Encoding, dequantize};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::rc::Rc;

pub(crate) const PAGE_BYTES: usize = 64 << 20;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Tensor {
    columns: usize,
    rows: usize,
    format: Encoding,
    stride: usize,
}

impl Tensor {
    fn new(columns: usize, rows: usize, format: Encoding) -> Result<Self> {
        let (elements, bytes) = format.block();
        ensure!(
            columns > 0 && rows > 0 && columns.is_multiple_of(elements),
            "invalid weight dimensions"
        );
        let stride = (columns / elements)
            .checked_mul(bytes)
            .context("row size")?;
        ensure!(stride <= PAGE_BYTES, "oversize weight row");
        Ok(Self {
            columns,
            rows,
            format,
            stride,
        })
    }

    fn page_rows(&self) -> usize {
        (PAGE_BYTES) / self.stride
    }
}

#[derive(Default)]
pub struct Source<'a>(BTreeMap<String, (Tensor, &'a [u8])>);

impl<'a> Source<'a> {
    fn insert(&mut self, name: &str, tensor: Tensor, data: &'a [u8]) -> Result<()> {
        ensure!(
            tensor.rows.checked_mul(tensor.stride) == Some(data.len()),
            "invalid size {name}"
        );
        ensure!(
            self.0.insert(name.into(), (tensor, data)).is_none(),
            "duplicate {name}"
        );
        Ok(())
    }

    pub fn rename_quantized(self, mut names: BTreeMap<String, String>) -> Result<Self> {
        let mut result = Self::default();
        for (name, (tensor, bytes)) in self.0 {
            let expected = if tensor.rows == 1 {
                Encoding::Float32E8M23
            } else {
                Encoding::Quantized8
            };
            ensure!(
                tensor.format == expected,
                "expected Q8_0 projections and float32 normalization for {name}"
            );
            let path = names
                .remove(&name)
                .with_context(|| format!("unexpected tensor {name}"))?;
            result.insert(&path, tensor, bytes)?;
        }
        ensure!(names.is_empty(), "missing tensors {:?}", names.keys());
        Ok(result)
    }

    pub fn require(&self, name: &str, columns: usize, rows: usize) -> Result<()> {
        let (tensor, _) = self
            .0
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            (tensor.columns, tensor.rows) == (columns, rows),
            "invalid shape {name}, expected {rows} rows of {columns}"
        );
        Ok(())
    }

    pub fn publish(self, store: &mut Store) -> Result<Weights> {
        let mut tensors = BTreeMap::new();
        for (name, (tensor, data)) in self.0 {
            for (page, chunk) in data.chunks(tensor.page_rows() * tensor.stride).enumerate() {
                let rows = chunk.len() / tensor.stride;
                let kind = match tensor.format {
                    Encoding::Float32E8M23 => "float32",
                    Encoding::Float16E5M10 => "float16",
                    Encoding::Float16E8M7 => "bfloat16",
                    Encoding::Float8E4M3 => "float8/e4m3",
                    Encoding::Float8E8M0 => "float8/e8m0",
                    _ => "uint8",
                };
                let columns = if kind == "uint8" {
                    tensor.stride
                } else {
                    tensor.columns
                };
                store.write_typed(
                    &format!("/weights/{name}/{page}"),
                    chunk,
                    &format!("[{rows},{columns}]{kind}"),
                )?;
            }
            tensors.insert(name, tensor);
        }
        Ok(Weights { tensors })
    }
}

#[derive(Serialize, Deserialize)]
pub struct Weights {
    tensors: BTreeMap<String, Tensor>,
}

impl Weights {
    pub(crate) fn publish_catalog(&self, store: &mut Store, root: &str) -> Result<()> {
        crate::catalog::fields::publish(store, root, &serde_json::to_value(&self.tensors)?)
    }

    pub(crate) fn load_catalog(store: &mut Store, root: &str) -> Result<Self> {
        Ok(Self {
            tensors: serde_json::from_value(crate::catalog::fields::read(store, root)?)?,
        })
    }

    pub fn projection_matrices(&self, store: &mut Store) -> Result<BTreeMap<String, Linear>> {
        let _guard = store.lock("device-weights")?;
        let device = crate::storage::cuda_memory::initialize()?;
        let key = format!(
            "/device/projections/{}",
            crate::storage::cuda_memory::identity(device)?
        );
        let mut bytes = 0;
        let mut layout = Vec::new();
        for (name, tensor) in &self.tensors {
            if tensor.rows > 1 && (name.ends_with(".weight") || name.ends_with("_codebook")) {
                let format = match tensor.format {
                    Encoding::Quantized8 => ProjectionFormat::Quantized8,
                    Encoding::Float16E8M7 => ProjectionFormat::Float16E8M7,
                    _ => ProjectionFormat::Float32E8M23,
                };
                layout.push((name, tensor, format, bytes));
                bytes += tensor.rows * format.stride(tensor.columns);
            }
        }
        let mapping = match store.open_device_bytes(&key, bytes)? {
            Some(mapping) => {
                eprintln!("opened shared projection weights: {bytes} bytes");
                mapping
            }
            None => {
                let mut mapping = DeviceMapping::allocate_bytes(bytes)?;
                for &(name, tensor, format, offset) in &layout {
                    for (page, first) in (0..tensor.rows).step_by(tensor.page_rows()).enumerate() {
                        let start = offset + first * format.stride(tensor.columns);
                        match format {
                            ProjectionFormat::Quantized8 | ProjectionFormat::Float16E8M7 => {
                                mapping.upload_bytes(start, store.weight_page(name, page)?)?
                            }
                            ProjectionFormat::Float32E8M23 => {
                                let rows = tensor.page_rows().min(tensor.rows - first);
                                mapping.upload(start / 4, &self.read(store, name, first, rows)?)?;
                            }
                        }
                    }
                }
                mapping.publish_typed(store, &key, &format!("[{bytes}]uint8"))?;
                eprintln!("published shared projection weights: {bytes} bytes");
                mapping
            }
        };
        let mapping = Rc::new(mapping);
        layout
            .into_iter()
            .map(|(name, tensor, format, offset)| {
                let matrix =
                    Linear::view(mapping.clone(), offset, format, tensor.columns, tensor.rows)?;
                Ok((name.clone(), matrix))
            })
            .collect()
    }

    pub fn projection_block(
        &self,
        store: &mut Store,
        name: &str,
        first: usize,
        rows: usize,
        retained_blocks: usize,
    ) -> Result<Linear> {
        let columns = self.shape(name)?.0;
        let key = format!("/device/blocks/{name}/{first}/{rows}");
        let _guard = store.lock("device-weights")?;
        let mapping = match store.open_device(&key, columns * rows)? {
            Some(mapping) => mapping,
            None => {
                let mut mapping = DeviceMapping::allocate(columns * rows)?;
                mapping.upload(0, &self.read(store, name, first, rows)?)?;
                store.publish_block(key, &mapping, retained_blocks)?;
                mapping
            }
        };
        Linear::view(
            Rc::new(mapping),
            0,
            ProjectionFormat::Float32E8M23,
            columns,
            rows,
        )
    }

    pub fn shape(&self, name: &str) -> Result<(usize, usize)> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        Ok((tensor.columns, tensor.rows))
    }

    pub fn read(
        &self,
        store: &mut Store,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Vec<f32>> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("unknown tensor {name}"))?;
        let stride = tensor.stride;
        ensure!(
            first <= tensor.rows && count <= tensor.rows - first,
            "row range {name}"
        );
        let mut output = Vec::with_capacity(count * tensor.columns);
        let mut row = first;
        while row < first + count {
            let index = row / tensor.page_rows();
            let start = row % tensor.page_rows();
            let rows = (first + count - row).min(tensor.page_rows() - start);
            let page = store.weight_page(name, index)?;
            dequantize(
                tensor.format,
                &page[start * stride..(start + rows) * stride],
                &mut output,
            )?;
            row += rows;
        }
        Ok(output)
    }

    pub fn values(&self, store: &mut Store, name: &str) -> Result<Vec<f32>> {
        self.read(store, name, 0, self.shape(name)?.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_block_eviction_skips_active_mappings() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut first = Store::open(directory.path())?;
        let mut second = Store::open(directory.path())?;
        let mut source = Source::default();
        let data = [2.0f32; 9 * 64];
        source.insert(
            "matrix",
            Tensor::new(64, 9, Encoding::Float32E8M23)?,
            bytemuck::cast_slice(&data),
        )?;
        let weights = source.publish(&mut first)?;
        weights.projection_block(&mut first, "matrix", 0, 1, 8)?;
        let imported = weights.projection_block(&mut second, "matrix", 0, 1, 8)?;
        for index in 1..9 {
            weights.projection_block(&mut first, "matrix", index, 1, 8)?;
        }
        assert!(second.contains("/device/blocks/matrix/0/1")?);
        assert!(!second.contains("/device/blocks/matrix/1/1")?);
        let mut work = crate::nn::Workspace::new(64)?;
        assert_eq!(imported.forward(&[1.0; 64], &mut work)?, [128.0]);
        drop(imported);
        weights.projection_block(&mut first, "matrix", 1, 1, 8)?;
        assert!(!second.contains("/device/blocks/matrix/0/1")?);
        Ok(())
    }

    #[test]
    fn reject_incomplete_and_duplicate_tensors() -> Result<()> {
        let mut source = Source::default();
        let tensor = || Tensor::new(32, 1, Encoding::Quantized8);
        assert!(source.insert("embedding", tensor()?, &[0; 33]).is_err());
        source.insert("embedding", tensor()?, &[0; 34])?;
        assert!(source.require("embedding", 1, 32).is_err());
        assert!(source.insert("embedding", tensor()?, &[0; 34]).is_err());
        Ok(())
    }
}
