use super::Store;
use crate::nn::modules::activation::DeviceHistory;
use anyhow::{Result, ensure};
use std::fs::File;

mod key_value_cache;
mod shared_prefix;
pub use key_value_cache::{CacheActivity, PAGE_ROWS};
use shared_prefix::PageHash;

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

struct SessionLock {
    _guard: File,
    name: String,
    cache: String,
    committed: String,
}

impl SessionLock {
    fn acquire(store: &Store, name: &str) -> Result<Self> {
        ensure!(!name.is_empty() && name.len() <= 100, "invalid session");
        Ok(Self {
            name: name.into(),
            _guard: store.lock(&format!("session-{name}"))?,
            cache: format!("/sessions/{name}/cache"),
            committed: format!("/sessions/{name}/ready"),
        })
    }
}

pub fn release(store: &mut Store, name: &str) -> Result<()> {
    let lock = SessionLock::acquire(store, name)?;
    if store.contains(&lock.committed)? {
        store.invalidate(&lock.committed)?;
    }
    lock.release_prefix(store)?;
    store.delete_tree(&format!("/sessions/{name}/"))
}

pub fn fork(store: &mut Store, source: &str, destination: &str) -> Result<()> {
    ensure!(source != destination, "source and destination must differ");
    let first = SessionLock::acquire(store, source.min(destination))?;
    let second = SessionLock::acquire(store, source.max(destination))?;
    let (source, destination) = if source < destination {
        (first, second)
    } else {
        (second, first)
    };
    ensure!(
        store.contains(&source.committed)?,
        "source session is not committed"
    );
    ensure!(
        !store.contains(&destination.committed)?,
        "destination session already exists"
    );
    destination.inherit_prefix(store, &source)?;
    store.copy_tree(
        &format!("{}/", source.cache),
        &format!("{}/", destination.cache),
    )?;
    store.write(&destination.committed, &[])
}

pub struct Session {
    lock: SessionLock,
    activity: CacheActivity,
    pub history: DeviceHistory,
    stride: usize,
    resident: usize,
    tokens: Vec<u32>,
    shared: Option<Vec<PageHash>>,
    restoration: Restoration,
}

impl Session {
    pub fn start(
        store: &mut Store,
        name: &str,
        prompt: &[u32],
        capacity: usize,
        layout: Layout,
        reuse_prompt: bool,
    ) -> Result<Self> {
        let lock = SessionLock::acquire(store, name)?;
        let consumed = if reuse_prompt {
            &prompt[..prompt.len() - 1]
        } else {
            &[]
        };
        let committed = store.contains(&lock.committed)?;
        let previous = if committed {
            let bytes = store.read(&format!("{}/tokens", lock.cache))?;
            let history: &[u32] = bytemuck::try_cast_slice(bytes)
                .map_err(|_| anyhow::anyhow!("invalid token history"))?;
            let length = match layout.restoration {
                Restoration::CommonPrefix => consumed
                    .iter()
                    .zip(history)
                    .take_while(|(left, right)| left == right)
                    .count(),
                Restoration::Checkpoint { .. } if consumed.starts_with(history) => history.len(),
                Restoration::Checkpoint { .. } => 0,
            };
            store.invalidate(&lock.committed)?;
            length
        } else {
            0
        };
        let (position, resident, shared) = match layout.restoration {
            Restoration::CommonPrefix => {
                let shared = lock.match_prefix(store, consumed, previous, committed)?;
                (
                    previous.max(shared.len() * PAGE_ROWS),
                    capacity,
                    Some(shared),
                )
            }
            Restoration::Checkpoint { resident_rows } => {
                if previous == 0 {
                    store.delete_tree(&format!("{}/", lock.cache))?;
                }
                if previous == 0 || capacity > resident_rows {
                    lock.release_prefix(store)?;
                }
                let shared = (capacity <= resident_rows)
                    .then(|| lock.owned(store))
                    .transpose()?;
                (previous, capacity.min(resident_rows), shared)
            }
        };
        let (history, activity) = Self::restore_pages(
            store,
            &lock.cache,
            layout,
            resident,
            position,
            shared.as_deref().unwrap_or_default(),
        )?;
        Ok(Self {
            lock,
            activity,
            history,
            stride: layout.stride,
            resident,
            tokens: consumed[..position].to_vec(),
            shared,
            restoration: layout.restoration,
        })
    }

    pub fn position(&self) -> usize {
        self.tokens.len()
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
        let path = format!("{}/state/{name}", self.lock.cache);
        let bytes = if self.position() == 0 {
            let bytes = store.allocate(&path, size * 4)?;
            bytes.fill(0);
            bytes
        } else {
            store.existing_mut(&path, size * 4)?
        };
        Ok(bytemuck::cast_slice_mut(bytes))
    }

    pub fn advance(&mut self, token: u32) {
        self.tokens.push(token);
    }

    pub fn commit(mut self, store: &mut Store) -> Result<CacheActivity> {
        if let Some(pages) = self.shared {
            self.activity.published_pages = self.lock.publish_prefix(
                store,
                &self.tokens,
                &pages,
                &self.history,
                self.restoration,
            )?;
        }
        store.write(
            &format!("{}/tokens", self.lock.cache),
            bytemuck::cast_slice(&self.tokens),
        )?;
        store.write(&self.lock.committed, &[])?;
        Ok(self.activity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_is_scoped_to_one_session() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        store.write("/sessions/example/cache/pages/0/0", &[5; 8192])?;
        store.write("/sessions/example2/cache/pages/0/0", &[3; 8192])?;
        store.write("/weights/embedding", &[7; 8192])?;
        assert!(release(&mut store, "").is_err());
        assert!(release(&mut store, "../weights").is_err());
        release(&mut store, "example")?;
        assert!(!store.contains("/sessions/example/cache/pages/0/0")?);
        assert_eq!(
            store.read("/sessions/example2/cache/pages/0/0")?,
            &[3; 8192]
        );
        assert_eq!(store.read("/weights/embedding")?, &[7; 8192]);
        Ok(())
    }

    const LAYOUT: Layout = Layout {
        layers: 1,
        stride: 128,
        restoration: Restoration::CommonPrefix,
    };

    #[test]
    fn restored_pages_feed_device_attention() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "parent", &[1], 130, LAYOUT, true)?;
        for _ in 0..PAGE_ROWS {
            session.append(&mut store, 0, &[0.0; 128])?;
            session.advance(1);
        }
        let mut last = [0.0; 128];
        last[64..].fill(129.0);
        session.append(&mut store, 0, &last)?;
        session.advance(1);
        let activity = session.commit(&mut store)?;
        assert_eq!(
            (activity.written_rows, activity.page_allocation_calls),
            (129, 2)
        );
        drop(store);

        let mut store = Store::open(directory.path())?;
        fork(&mut store, "parent", "branch")?;
        assert!(fork(&mut store, "parent", "parent").is_err());
        assert!(fork(&mut store, "parent", "branch").is_err());
        let mut shorter = Session::start(&mut store, "parent", &[1, 2], 2, LAYOUT, true)?;
        shorter.append(&mut store, 0, &[0.0; 128])?;
        shorter.advance(2);
        shorter.commit(&mut store)?;
        assert!(!store.contains("/sessions/parent/cache/pages/1/0")?);
        assert!(store.contains("/sessions/branch/cache/pages/1/0")?);
        release(&mut store, "parent")?;
        let restored = Session::start(&mut store, "branch", &[1; 130], 130, LAYOUT, true)?;
        assert_eq!(restored.activity.restored_pages, 2);
        assert_eq!(restored.activity.restored_bytes, 129 * 128 * 4);
        let mut workspace = crate::nn::Workspace::new(64)?;
        let output = crate::nn::MultiheadAttention::new(64)?.forward(
            &mut workspace,
            &[0.0; 64],
            &restored.history,
            0,
            restored.position(),
            1,
        )?;
        assert!(output.iter().all(|value| (value - 1.0).abs() < 1e-5));
        Ok(())
    }

    #[test]
    fn missing_page_cannot_be_reported_as_hit() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "broken", &[7], 2, LAYOUT, true)?;
        session.append(&mut store, 0, &[1.0; 128])?;
        session.advance(7);
        session.commit(&mut store)?;
        store.invalidate("/sessions/broken/cache/pages/0/0")?;
        let error = Session::start(&mut store, "broken", &[7, 8], 2, LAYOUT, true)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("missing /sessions/broken/cache/pages/0/0")
        );
        Ok(())
    }
}
