use crate::{kernels::Device, shared_memory::Store};
use anyhow::{Result, ensure};
use std::fs::File;

const PAGE: usize = 128;
pub const BLOCK: usize = 4;
pub const TOP: usize = 512;
const WINDOW: usize = BLOCK * TOP + BLOCK - 1;

pub struct Session {
    _guard: File,
    prefix: String,
    pub position: usize,
    pub history: Vec<Device>,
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
        layers: usize,
        stride: usize,
        recurrent: bool,
    ) -> Result<Self> {
        ensure!(!name.is_empty() && name.len() <= 100, "invalid session");
        let guard = store.lock(&format!("session-{name}"))?;
        let prefix = format!("/sessions/{name}");
        let key = format!("{prefix}/tokens");
        let mut tokens = Vec::new();
        let committed = format!("{prefix}/committed");
        if store.contains(&committed)? {
            let existing: &[u32] = bytemuck::try_cast_slice(store.read(&key)?)
                .map_err(|_| anyhow::anyhow!("invalid token history"))?;
            tokens.extend(
                prompt[..prompt.len() - 1]
                    .iter()
                    .zip(existing)
                    .take_while(|(left, right)| left == right)
                    .map(|(&token, _)| token),
            );
            if recurrent && tokens.len() != existing.len() {
                tokens.clear();
            }
            store.invalidate(&committed)?;
        }
        let position = tokens.len();
        let resident = if recurrent {
            capacity.min(WINDOW)
        } else {
            capacity
        };
        let mut history = Vec::with_capacity(layers);
        for layer in 0..layers {
            let mut memory = Device::new(resident * stride)?;
            for start in (0..position.min(resident)).step_by(PAGE) {
                let bytes = store.read(&format!("{prefix}/{layer}/{}", start / PAGE))?;
                ensure!(bytes.len() == PAGE * stride * 4, "invalid cache page");
                memory.upload(
                    start * stride,
                    bytemuck::cast_slice(
                        &bytes[..(position.min(resident) - start).min(PAGE) * stride * 4],
                    ),
                )?;
            }
            history.push(memory);
        }
        Ok(Self {
            _guard: guard,
            prefix,
            position,
            history,
            stride,
            resident,
            tokens,
        })
    }

    pub fn append(&mut self, store: &mut Store, layer: usize, row: &[f32]) -> Result<()> {
        ensure!(row.len() == self.stride, "cache row shape");
        let key = format!("{}/{layer}/{}", self.prefix, self.position / PAGE);
        let page = store.allocate(&key, PAGE * self.stride * 4)?;
        let start = (self.position % PAGE) * self.stride * 4;
        page[start..start + self.stride * 4].copy_from_slice(bytemuck::cast_slice(row));
        if self.position < self.resident {
            self.history[layer].upload(self.position * self.stride, row)?;
        }
        Ok(())
    }

    pub fn block_key(&self, store: &mut Store, layer: usize, key: &[f32]) -> Result<()> {
        let block = self.position / BLOCK;
        let name = format!("{}/index/{layer}/{}", self.prefix, block / PAGE);
        let page = store.allocate(&name, PAGE * 128 * 4)?;
        let start = (block % PAGE) * 128 * 4;
        page[start..start + 128 * 4].copy_from_slice(bytemuck::cast_slice(key));
        Ok(())
    }

    pub fn select(&mut self, store: &mut Store, layer: usize, query: &[f32]) -> Result<usize> {
        let length = self.position + 1;
        let blocks = length / BLOCK;
        let mut scores = Vec::with_capacity(blocks);
        for start in (0..blocks).step_by(PAGE) {
            let page = store.read(&format!("{}/index/{layer}/{}", self.prefix, start / PAGE))?;
            for key in bytemuck::cast_slice::<_, f32>(page)
                .chunks_exact(128)
                .take(blocks - start)
            {
                let score = query
                    .chunks_exact(128)
                    .map(|head| {
                        head.iter()
                            .zip(key)
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            .max(0.0)
                    })
                    .sum::<f32>();
                scores.push((scores.len(), score));
            }
        }
        scores.select_nth_unstable_by(TOP, |(left, a), (right, b)| {
            b.total_cmp(a).then(left.cmp(right))
        });
        scores.truncate(TOP);
        scores.sort_unstable_by_key(|entry| entry.0);
        let mut selected = Vec::with_capacity(WINDOW * self.stride);
        for block in scores
            .iter()
            .map(|entry| entry.0)
            .chain((!length.is_multiple_of(BLOCK)).then_some(blocks))
        {
            let position = block * BLOCK;
            let page = store.read(&format!("{}/{layer}/{}", self.prefix, position / PAGE))?;
            let offset = position % PAGE * self.stride;
            let count = (length - position).min(BLOCK) * self.stride;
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
        if self.position == 0 {
            bytes.fill(0);
        }
        Ok(bytemuck::cast_slice_mut(bytes))
    }

    pub fn advance(&mut self, token: u32) {
        self.tokens.push(token);
        self.position += 1;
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
    use crate::kernels::Workspace;

    #[test]
    fn sparse_selection_and_checkpoint() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "one", &[42], 2060, 1, 128, true)?;
        let mut row = [0.0; 128];
        for position in 0..2053 {
            row[64..].fill(if position < 4 {
                10000.0
            } else if position == 2052 {
                2050.0
            } else {
                1.0
            });
            session.append(&mut store, 0, &row)?;
            if position % 4 == 3 {
                session.block_key(&mut store, 0, &[position as f32; 128])?;
            }
            if position != 2052 {
                session.advance(42);
            }
        }
        let length = session.select(&mut store, 0, &[1.0; 512])?;
        assert_eq!(length, 2049);
        let result =
            Workspace::new(64)?.attention(&[0.0; 64], &session.history[0], length, 1, 64)?;
        assert!((result[0] - 2.0).abs() < 1e-5);
        session.advance(42);
        session.state(&mut store, "delta", 1)?[0] = 37.0;
        session.commit(&mut store)?;
        let restored = Session::start(&mut store, "one", &[42; 2054], 2060, 1, 128, true)?;
        assert_eq!(restored.position, 2053);
        assert_eq!(restored.state(&mut store, "delta", 1)?[0], 37.0);
        drop(restored);
        let interrupted = Session::start(&mut store, "one", &[42; 2054], 2060, 1, 128, true)?;
        assert_eq!(interrupted.position, 0);
        assert_eq!(interrupted.state(&mut store, "delta", 1)?[0], 0.0);
        Ok(())
    }
}
