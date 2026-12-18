use crate::{
    kernels::{Matrix, Workspace},
    shared_memory::Store,
};
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
};

#[derive(Deserialize, Serialize)]
struct Tensor {
    columns: usize,
    rows: usize,
    format: u32,
    page_rows: usize,
}

#[derive(Deserialize, Serialize, Default)]
pub struct Archive {
    tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, Vec<i64>>,
}

fn block(format: u32) -> Result<(usize, usize)> {
    Ok(match format {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        20 => (32, 18),
        _ => bail!("unsupported GGUF type {format}"),
    })
}

fn half(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

fn dequantize(format: u32, bytes: &[u8], output: &mut Vec<f32>) -> Result<()> {
    let (elements, length) = block(format)?;
    for data in bytes.chunks_exact(length) {
        match format {
            0 => output.push(f32::from_le_bytes(data.try_into()?)),
            1 => output.push(half(data)),
            30 => output.push(bf16::from_le_bytes(data.try_into()?).to_f32()),
            8 => output.extend(data[2..].iter().map(|&code| half(data) * code as i8 as f32)),
            20 => {
                let levels = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                for shift in [0, 4] {
                    output.extend(
                        data[2..].iter().map(|&code| {
                            half(data) * levels[((code >> shift) & 15) as usize] as f32
                        }),
                    );
                }
            }
            12 | 13 => {
                let scales = &data[4..16];
                let codes = &data[length - 128..];
                for group in 0..8 {
                    let (scale, minimum) = if group < 4 {
                        (scales[group] & 63, scales[group + 4] & 63)
                    } else {
                        (
                            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
                            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
                        )
                    };
                    for lane in 0..32 {
                        let low = (codes[group / 2 * 32 + lane] >> (group % 2 * 4)) & 15;
                        let high = if format == 13 {
                            ((data[16 + lane] >> group) & 1) << 4
                        } else {
                            0
                        };
                        output.push(
                            half(data) * scale as f32 * (low | high) as f32
                                - half(&data[2..]) * minimum as f32,
                        );
                    }
                }
            }
            14 => {
                for index in 0..elements {
                    let group = index / 32;
                    let lane = index % 32;
                    let low =
                        (data[group / 4 * 64 + group % 2 * 32 + lane] >> (group % 4 / 2 * 4)) & 15;
                    let high = (data[128 + group / 4 * 32 + lane] >> (group % 4 * 2)) & 3;
                    let code = (low | (high << 4)) as i32 - 32;
                    output.push(
                        half(&data[208..]) * data[192 + index / 16] as i8 as f32 * code as f32,
                    );
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        self.0.split_off(..length).context("truncated GGUF")
    }

    fn number(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn size(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?).try_into()?)
    }
    fn string(&mut self) -> Result<&'a str> {
        let length = self.size()?;
        Ok(std::str::from_utf8(self.take(length)?)?)
    }

    fn metadata(&mut self, kind: u32, keep: bool) -> Result<Vec<i64>> {
        let (kind, count) = if kind == 9 {
            (self.number()?, self.size()?)
        } else {
            (kind, 1)
        };
        if kind == 8 {
            for _ in 0..count {
                let size = self.size()?;
                self.take(size)?;
            }
            return Ok(Vec::new());
        }
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => bail!("invalid metadata type {kind}"),
        };
        let bytes = self.take(count.checked_mul(width).context("metadata size")?)?;
        let mut values = Vec::new();
        if keep {
            for chunk in bytes.chunks_exact(width) {
                let mut integer = [0; 8];
                integer[..width].copy_from_slice(chunk);
                values.push(i64::from_le_bytes(integer));
            }
        }
        Ok(values)
    }
}

impl Archive {
    fn import(&mut self, store: &mut Store, path: &str) -> Result<()> {
        let mapping = unsafe { Mmap::map(&File::open(path)?)? };
        let mut input = Reader(&mapping);
        ensure!(
            input.take(4)? == b"GGUF" && input.number()? == 3,
            "expected GGUF v3"
        );
        let count = input.size()?;
        let mut alignment = 32;
        for _ in 0..input.size()? {
            let key = input.string()?;
            let kind = input.number()?;
            let keep = key.starts_with("qwen4exp.") || key == "general.alignment";
            let values = input.metadata(kind, keep)?;
            if key == "general.alignment" {
                alignment = values[0] as usize;
            }
            if let Some(field) = key.strip_prefix("qwen4exp.") {
                self.metadata.entry(field.into()).or_insert(values);
            }
        }
        let mut directory = Vec::new();
        for _ in 0..count {
            let name = input.string()?;
            let rank = input.number()?;
            ensure!((1..=4).contains(&rank), "invalid rank {name}");
            let columns = input.size()?;
            let mut rows = 1usize;
            for _ in 1..rank {
                rows = rows.checked_mul(input.size()?).context("tensor size")?;
            }
            let format = input.number()?;
            let offset = input.size()?;
            let (elements, bytes) = block(format)?;
            ensure!(
                columns > 0 && rows > 0 && columns.is_multiple_of(elements),
                "invalid dimensions {name}"
            );
            let stride = (columns / elements)
                .checked_mul(bytes)
                .context("row size")?;
            ensure!(stride <= 64 << 20, "oversize row {name}");
            directory.push((
                name,
                Tensor {
                    columns,
                    rows,
                    format,
                    page_rows: (64 << 20) / stride,
                },
                stride,
                offset,
            ));
        }
        ensure!(alignment.is_power_of_two(), "invalid GGUF alignment");
        let base = (mapping.len() - input.0.len())
            .checked_next_multiple_of(alignment)
            .context("alignment overflow")?;
        for (name, tensor, stride, offset) in directory {
            let start = base.checked_add(offset).context("tensor offset")?;
            let size = tensor.rows.checked_mul(stride).context("tensor size")?;
            let bytes = mapping
                .get(start..)
                .and_then(|tail| tail.get(..size))
                .with_context(|| format!("truncated {name}"))?;
            for (page, chunk) in bytes.chunks(tensor.page_rows * stride).enumerate() {
                store.write(&format!("/weights/{name}/{page}"), chunk)?;
            }
            ensure!(
                self.tensors.insert(name.into(), tensor).is_none(),
                "duplicate {name}"
            );
        }
        Ok(())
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
        let (elements, bytes) = block(tensor.format)?;
        let stride = tensor.columns / elements * bytes;
        ensure!(first + count <= tensor.rows, "row range {name}");
        let mut output = Vec::with_capacity(count * tensor.columns);
        let mut row = first;
        while row < first + count {
            let index = row / tensor.page_rows;
            let start = row % tensor.page_rows;
            let rows = (first + count - row).min(tensor.page_rows - start);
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
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        self.read(store, name, 0, tensor.rows)
    }

    pub fn project(
        &self,
        store: &mut Store,
        work: &mut Workspace,
        name: &str,
        input: &[f32],
        expert: Option<usize>,
    ) -> Result<Vec<f32>> {
        let name = format!("{name}.weight");
        let tensor = self
            .tensors
            .get(&name)
            .with_context(|| format!("missing {name}"))?;
        let rows = match expert {
            Some(_) => tensor.rows / 256,
            None => tensor.rows,
        };
        ensure!(tensor.columns == input.len(), "projection width {name}");
        let mut output = Vec::with_capacity(rows);
        for first in (0..rows).step_by(4096) {
            let data = self.read(
                store,
                &name,
                expert.unwrap_or(0) * rows + first,
                (rows - first).min(4096),
            )?;
            output.extend(Matrix::new(&data, input.len())?.apply(input, work)?);
        }
        Ok(output)
    }
}

pub fn publish(store: &mut Store, tokenizer: &Path, first: &str, second: &str) -> Result<()> {
    let _guard = store.lock("catalog")?;
    ensure!(
        !store.contains("/model/published")?,
        "store already contains immutable weights"
    );
    let tokenizer = fs::read(tokenizer)?;
    tokenizers::Tokenizer::from_bytes(&tokenizer).map_err(anyhow::Error::from_boxed)?;
    let mut archive = Archive::default();
    archive.import(store, first)?;
    archive.import(store, second)?;
    for (key, value) in [
        ("embedding_length", 2048),
        ("expert_count", 256),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("ssm.state_size", 128),
        ("expert_used_count", 8),
    ] {
        ensure!(
            archive.metadata.get(key).map(Vec::as_slice) == Some(&[value]),
            "expected Qwen4-35B-A3B {key}"
        );
    }
    ensure!(
        archive.tensors.contains_key("per_layer_token_embd.weight")
            && archive.tensors.contains_key("output.weight"),
        "missing shard"
    );
    store.write("/model/tokenizer", &tokenizer)?;
    store.write("/model/config", &serde_json::to_vec(&archive)?)?;
    store.write("/model/published", &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_planes() -> Result<()> {
        for format in [8, 12, 13, 14, 20] {
            let (elements, size) = block(format)?;
            let mut data = vec![0; size];
            let offset = if format == 14 { 208 } else { 0 };
            data[offset..offset + 2].copy_from_slice(&f16::ONE.to_le_bytes());
            let mut values = Vec::new();
            match format {
                8 => data[2] = 252,
                12 | 13 => {
                    data[4] = 65;
                    data[12] = 3;
                    data[size - 128] = 5;
                    data[size - 64] = 3;
                    if format == 13 {
                        data[16] = 17;
                    }
                }
                14 => {
                    data[0] = 0x51;
                    data[128] = 0x22;
                    data[192] = 255;
                    data[196] = 3;
                }
                20 => data[2] = 0xf0,
                _ => unreachable!(),
            }
            dequantize(format, &data, &mut values)?;
            assert_eq!(values.len(), elements);
            match format {
                8 => assert_eq!(values[0], -4.0),
                12 => assert_eq!((values[0], values[128]), (5.0, 57.0)),
                13 => assert_eq!((values[0], values[128]), (21.0, 361.0)),
                14 => assert_eq!((values[0], values[64]), (-1.0, 15.0)),
                20 => assert_eq!((values[0], values[16]), (-127.0, 113.0)),
                _ => unreachable!(),
            }
        }
        Ok(())
    }
}
