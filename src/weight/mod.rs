mod encoding;
pub mod gguf;
pub mod safe_tensors;

use crate::storage::Store;
use anyhow::{Context, Result, ensure};
use encoding::{Encoding, dequantize};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const PAGE_BYTES: usize = 64 << 20;

#[derive(Serialize, Deserialize)]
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
                store.write(&format!("/weights/{name}/{page}"), chunk)?;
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
            let page = store.read(&format!("/weights/{name}/{index}"))?;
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
