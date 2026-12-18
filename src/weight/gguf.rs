use super::{Source, Tensor, encoding::Encoding};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;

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

    fn metadata(&mut self, kind: u32) -> Result<Vec<i64>> {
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
        let mut values = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(width) {
            let mut integer = [0; 8];
            integer[..width].copy_from_slice(chunk);
            values.push(i64::from_le_bytes(integer));
        }
        Ok(values)
    }
}

pub fn parse<'a>(
    mapping: &'a [u8],
    source: &mut Source<'a>,
    metadata: &mut BTreeMap<String, Vec<i64>>,
) -> Result<()> {
    let mut input = Reader(mapping);
    ensure!(
        input.take(4)? == b"GGUF" && input.number()? == 3,
        "expected GGUF v3"
    );
    let count = input.size()?;
    let mut alignment: usize = 32;
    for _ in 0..input.size()? {
        let key = input.string()?;
        let kind = input.number()?;

        let values = input.metadata(kind)?;
        if key == "general.alignment" {
            alignment = (*values.first().context("missing alignment")?).try_into()?;
        }
        metadata.insert(key.into(), values);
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
        let format = match input.number()? {
            0 => Encoding::Float32E8M23,
            1 => Encoding::Float16E5M10,
            30 => Encoding::Float16E8M7,
            8 => Encoding::Quantized8,
            12 => Encoding::Quantized4K,
            13 => Encoding::Quantized5K,
            14 => Encoding::Quantized6K,
            20 => Encoding::Nonlinear4,
            code => bail!("unsupported GGUF type {code}"),
        };
        let offset = input.size()?;

        directory.push((name, Tensor::new(columns, rows, format)?, offset));
    }
    ensure!(alignment.is_power_of_two(), "invalid GGUF alignment");
    let base = (mapping.len() - input.0.len())
        .checked_next_multiple_of(alignment)
        .context("alignment overflow")?;

    for (name, tensor, offset) in directory {
        let start = base.checked_add(offset).context("tensor offset")?;
        let size = tensor
            .rows
            .checked_mul(tensor.stride)
            .context("tensor size")?;
        let bytes = mapping
            .get(start..)
            .and_then(|tail| tail.get(..size))
            .with_context(|| format!("truncated {name}"))?;
        source.insert(name, tensor, bytes)?;
    }
    Ok(())
}
