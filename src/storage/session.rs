use super::Store;
use crate::computation::DeviceBuffer;
use anyhow::{Result, ensure};
use std::fs::File;

pub const PAGE_ROWS: usize = 128;

#[derive(Clone, Copy)]
pub enum Restoration {
    CommonPrefix,
    Checkpoint { resident_rows: usize },
}

#[derive(Clone, Copy)]
pub struct Layout {
    pub layers: usize,
    pub stride: usize,
    pub restoration: Restoration,
}

fn acquire(store: &Store, name: &str) -> Result<(File, String)> {
    ensure!(!name.is_empty() && name.len() <= 100, "invalid session");
    Ok((
        store.lock(&format!("session-{name}"))?,
        format!("/sessions/{name}"),
    ))
}

pub fn release(store: &mut Store, name: &str) -> Result<()> {
    let (_guard, prefix) = acquire(store, name)?;
    store.delete_tree(&format!("{prefix}/"))
}

pub struct Session {
    _guard: File,
    prefix: String,
    pub history: Vec<DeviceBuffer>,
    stride: usize,
    resident: usize,
    tokens: Vec<u32>,
}

impl Session {
    pub fn start(
        store: &mut Store,
        name: &str,
        prompt: &[u32],
        capacity: usize,
        layout: Layout,
    ) -> Result<Self> {
        let Layout {
            layers,
            stride,
            restoration,
        } = layout;
        let (guard, prefix) = acquire(store, name)?;
        let key = format!("{prefix}/tokens");
        let mut tokens = Vec::new();
        let committed = format!("{prefix}/committed");
        if store.contains(&committed)? {
            let existing: &[u32] = bytemuck::try_cast_slice(store.read(&key)?)
                .map_err(|_| anyhow::anyhow!("invalid token history"))?;

            let consumed = &prompt[..prompt.len() - 1];
            let length = match restoration {
                Restoration::CommonPrefix => consumed
                    .iter()
                    .zip(existing)
                    .take_while(|(left, right)| left == right)
                    .count(),
                Restoration::Checkpoint { .. } if consumed.starts_with(existing) => existing.len(),
                Restoration::Checkpoint { .. } => 0,
            };
            tokens.extend_from_slice(&existing[..length]);
            store.invalidate(&committed)?;
        }
        let position = tokens.len();
        let resident = match restoration {
            Restoration::CommonPrefix => capacity,
            Restoration::Checkpoint { resident_rows } => capacity.min(resident_rows),
        };
        let mut history = Vec::with_capacity(layers);
        for layer in 0..layers {
            let mut memory = DeviceBuffer::new(resident * stride)?;
            for start in (0..position.min(resident)).step_by(PAGE_ROWS) {
                let bytes = store.read(&format!("{prefix}/{layer}/{}", start / PAGE_ROWS))?;
                ensure!(bytes.len() == PAGE_ROWS * stride * 4, "invalid cache page");
                memory.upload(
                    start * stride,
                    bytemuck::cast_slice(
                        &bytes[..(position.min(resident) - start).min(PAGE_ROWS) * stride * 4],
                    ),
                )?;
            }
            history.push(memory);
        }
        Ok(Self {
            _guard: guard,
            prefix,
            history,
            stride,
            resident,
            tokens,
        })
    }

    pub fn append(&mut self, store: &mut Store, layer: usize, row: &[f32]) -> Result<()> {
        let position = self.position();
        ensure!(row.len() == self.stride, "cache row shape");
        let key = format!("{}/{layer}/{}", self.prefix, position / PAGE_ROWS);
        let page = store.allocate(&key, PAGE_ROWS * self.stride * 4)?;
        let start = (position % PAGE_ROWS) * self.stride * 4;
        page[start..start + self.stride * 4].copy_from_slice(bytemuck::cast_slice(row));
        if position < self.resident {
            self.history[layer].upload(position * self.stride, row)?;
        }
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    pub fn write_index(
        &self,
        store: &mut Store,
        layer: usize,
        block: usize,
        key: &[f32],
    ) -> Result<()> {
        let path = format!("{}/index/{layer}/{}", self.prefix, block / PAGE_ROWS);
        let size = std::mem::size_of_val(key);
        let page = store.allocate(&path, PAGE_ROWS * size)?;
        let start = (block % PAGE_ROWS) * size;
        page[start..start + size].copy_from_slice(bytemuck::cast_slice(key));
        Ok(())
    }

    pub fn index_page<'a>(
        &self,
        store: &'a mut Store,
        layer: usize,
        page: usize,
    ) -> Result<&'a [f32]> {
        Ok(bytemuck::cast_slice(
            store.read(&format!("{}/index/{layer}/{page}", self.prefix))?,
        ))
    }

    pub fn gather(
        &mut self,
        store: &mut Store,
        layer: usize,
        blocks: impl Iterator<Item = usize>,
        block_rows: usize,
    ) -> Result<usize> {
        assert!(PAGE_ROWS.is_multiple_of(block_rows));
        let mut selected = Vec::with_capacity(self.resident * self.stride);
        for block in blocks {
            let position = block * block_rows;
            let page = store.read(&format!("{}/{layer}/{}", self.prefix, position / PAGE_ROWS))?;
            let offset = position % PAGE_ROWS * self.stride;
            let count = (self.position() + 1 - position).min(block_rows) * self.stride;
            selected
                .extend_from_slice(&bytemuck::cast_slice::<_, f32>(page)[offset..offset + count]);
        }
        self.history[layer].upload(0, &selected)?;
        Ok(selected.len() / self.stride)
    }

    pub fn previous(&self, distance: usize, end: u32) -> u32 {
        self.tokens
            .iter()
            .rev()
            .nth(distance - 1)
            .copied()
            .unwrap_or(end)
    }

    pub fn state<'a>(
        &self,
        store: &'a mut Store,
        name: &str,
        size: usize,
    ) -> Result<&'a mut [f32]> {
        let bytes = store.allocate(&format!("{}/state/{name}", self.prefix), size * 4)?;
        if self.position() == 0 {
            bytes.fill(0);
        }
        Ok(bytemuck::cast_slice_mut(bytes))
    }

    pub fn advance(&mut self, token: u32) {
        self.tokens.push(token);
    }

    pub fn commit(self, store: &mut Store) -> Result<()> {
        store.write(
            &format!("{}/tokens", self.prefix),
            bytemuck::cast_slice(&self.tokens),
        )?;
        store.write(&format!("{}/committed", self.prefix), &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_is_scoped_to_one_session() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        store.write("/sessions/example/0/0", &[5; 8192])?;
        store.write("/sessions/example2/0/0", &[3; 8192])?;
        store.write("/weights/embedding", &[7; 8192])?;
        assert!(release(&mut store, "").is_err());
        assert!(release(&mut store, "../weights").is_err());
        release(&mut store, "example")?;
        assert!(!store.contains("/sessions/example/0/0")?);
        assert_eq!(store.read("/sessions/example2/0/0")?, &[3; 8192]);
        assert_eq!(store.read("/weights/embedding")?, &[7; 8192]);
        Ok(())
    }
}
