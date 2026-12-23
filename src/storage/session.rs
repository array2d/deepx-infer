use super::{Store, cuda_memory::DeviceBuffer};
use crate::nn::modules::activation::{DeviceHistory, HistoryTable};
use anyhow::{Result, ensure};
use std::fs::File;

use crate::nn::modules::transformer::deepseek::PAIRED_WIDTH;

mod indexed;
mod key_value_cache;
mod shared_prefix;
pub(crate) use indexed::MAXIMUM_PREFILL;
pub use key_value_cache::{CacheActivity, PAGE_ROWS};
use shared_prefix::PageHash;

pub(crate) type CacheReservation = [usize; 8];

#[derive(Clone, Copy, PartialEq)]
enum HistoryPlacement {
    Segmented,
    Request,
    Replicated,
}

#[derive(Clone, Copy)]
pub struct CacheDevices {
    devices: [i32; 8],
    count: usize,
    private_rank: usize,
    pub(crate) index_parallel_minimum: usize,
    pub(crate) history_owner_minimum: usize,
    pub(crate) request_history_minimum: usize,
    pub(crate) replicated_history_maximum: usize,
    placement: HistoryPlacement,
}

impl CacheDevices {
    pub(crate) fn new(devices: &[i32]) -> Self {
        assert!(matches!(devices.len(), 1 | 2 | 4 | 8));
        let mut placement = Self {
            devices: [0; 8],
            count: devices.len(),
            private_rank: 0,
            index_parallel_minimum: 0,
            history_owner_minimum: 0,
            request_history_minimum: 0,
            replicated_history_maximum: 0,
            placement: HistoryPlacement::Segmented,
        };
        placement.devices[..devices.len()].copy_from_slice(devices);
        placement
    }

    pub(crate) fn ranks(&self) -> &[i32] {
        &self.devices[..self.count]
    }
}

#[derive(Clone, Copy)]
pub enum Restoration {
    CommonPrefix,
    Checkpoint {
        resident_rows: usize,
        paired_width: usize,
    },
    Indexed {
        prefill_pages: usize,
        devices: CacheDevices,
    },
}

#[derive(Clone, Copy)]
pub enum CacheElement {
    Float16E5M10,
    Float16E8M7,
    Float32E8M23,
}

#[derive(Clone, Copy)]
pub struct Layout {
    pub element: CacheElement,
    pub layers: usize,
    pub stride: usize,
    pub restoration: Restoration,
}

impl Layout {
    fn page_type(self) -> String {
        self.rows_type(PAGE_ROWS)
    }

    fn rows_type(self, rows: usize) -> String {
        let layers = self.layers;
        let stride = self.stride;
        match self.element {
            CacheElement::Float16E5M10 => format!("[{layers},{rows},2,{stride}]float16"),
            CacheElement::Float16E8M7 => format!("[{layers},{rows},{stride}]bfloat16"),
            CacheElement::Float32E8M23 => format!("[{layers},{rows},{stride}]float32"),
        }
    }

    fn resident_rows(self, capacity: usize) -> usize {
        match self.restoration {
            Restoration::CommonPrefix => capacity,
            Restoration::Checkpoint { resident_rows, .. } => capacity.min(resident_rows),
            Restoration::Indexed { prefill_pages, .. } => {
                capacity.min((prefill_pages + 1).next_power_of_two() * PAGE_ROWS)
            }
        }
    }

    pub(crate) const fn row_bytes(self) -> usize {
        self.stride
            * match self.element {
                CacheElement::Float16E5M10 => 2 * size_of::<half::f16>(),
                CacheElement::Float16E8M7 => size_of::<half::bf16>(),
                CacheElement::Float32E8M23 => size_of::<f32>(),
            }
    }

    pub(crate) fn page_bytes(self, granularity: usize) -> usize {
        (PAGE_ROWS * self.layers * self.row_bytes()).next_multiple_of(granularity)
    }

    pub(crate) fn cache_devices(self) -> Result<CacheDevices> {
        let primary = super::cuda_memory::current_device()?;
        match self.restoration {
            Restoration::Indexed { devices, .. } if devices.count > 1 => {
                ensure!(devices.devices[0] == primary, "cache primary mismatch");
                Ok(devices)
            }
            _ => Ok(CacheDevices::new(&[primary])),
        }
    }

    pub(crate) fn cache_bytes(self, capacity: usize, granularity: usize) -> CacheReservation {
        let page = self.page_bytes(granularity);
        let rows = self.resident_rows(capacity);
        let pages = rows.div_ceil(PAGE_ROWS);
        let mut bytes = CacheReservation::default();
        match self.restoration {
            Restoration::CommonPrefix => {
                bytes[0] = (capacity - 1).div_ceil(PAGE_ROWS) * page;
                return bytes;
            }
            Restoration::Checkpoint { .. } => {}
            Restoration::Indexed { devices, .. } => {
                bytes = devices.unallocated(capacity, granularity, [0; 4]);
                let replica = devices
                    .replica_bytes(capacity, pages)
                    .next_multiple_of(granularity);
                for reserved in &mut bytes[1..devices.count] {
                    *reserved += replica;
                }
            }
        }
        bytes[self.window_rank(capacity)] += pages * page;
        bytes[0] += self.address_table(pages).slots() * size_of::<u64>()
            + self.paired_slots(rows) * self.paired_width() * size_of::<f32>();
        bytes
    }

    fn prefill_rows(self) -> usize {
        match self.restoration {
            Restoration::Indexed { prefill_pages, .. } => prefill_pages * PAGE_ROWS,
            _ => PAGE_ROWS,
        }
    }

    fn paired_width(self) -> usize {
        match self.restoration {
            Restoration::Indexed { .. } => PAIRED_WIDTH,
            Restoration::Checkpoint { paired_width, .. } => paired_width,
            Restoration::CommonPrefix => 0,
        }
    }

    fn paired_slots(self, rows: usize) -> usize {
        rows.next_multiple_of(2).min(self.prefill_rows() + 2)
    }
}

struct PairedRows {
    rows: DeviceBuffer,
    width: usize,
}

impl PairedRows {
    fn offset(&self, position: usize) -> usize {
        (position & !1) * self.width % self.rows.size
    }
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
            _guard: store.try_lock(&format!("session-{name}"))?,
            cache: format!("/sessions/{name}/cache"),
            committed: format!("/sessions/{name}/ready"),
        })
    }

    fn clear(&self, store: &mut Store) -> Result<()> {
        self.release_prefix(store)?;
        store.delete_tree(&format!("/sessions/{}/", self.name))
    }
}

pub(crate) fn release_uncommitted(store: &mut Store, name: &str) -> Result<()> {
    let lock = SessionLock::acquire(store, name)?;
    if store.contains(&lock.committed)? {
        return Ok(());
    }
    lock.clear(store)
}

pub fn release(store: &mut Store, name: &str) -> Result<()> {
    let lock = SessionLock::acquire(store, name)?;
    if store.contains(&lock.committed)? {
        store.invalidate(&lock.committed)?;
    }
    lock.clear(store)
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
    store.put(&destination.committed, true)
}

pub struct Session {
    pub(crate) prediction: Option<(u64, i32)>,
    prior_tokens: Vec<u32>,
    speculative_start: usize,
    device_start: Option<usize>,
    paired: Option<PairedRows>,
    indexed: Option<indexed::IndexedHistory>,
    lock: SessionLock,
    activity: CacheActivity,
    pub history: DeviceHistory,
    layout: Layout,
    resident: usize,
    tokens: Vec<u32>,
    shared: Option<Vec<PageHash>>,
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
        store
            .prefix_mappings
            .retain(|_, mapping| mapping.strong_count() > 0);
        let consumed = if reuse_prompt {
            &prompt[..prompt.len() - 1]
        } else {
            &[]
        };
        let indexed = matches!(layout.restoration, Restoration::Indexed { .. });
        let committed = store.contains(&lock.committed)?;
        let mut prior_tokens = Vec::new();
        let previous = if committed {
            let history = store.array::<u32>(&format!("{}/tokens", lock.cache))?;
            if reuse_prompt {
                prior_tokens.extend_from_slice(history);
            }
            let length = match layout.restoration {
                Restoration::CommonPrefix => consumed
                    .iter()
                    .zip(history)
                    .take_while(|(left, right)| left == right)
                    .count(),
                Restoration::Checkpoint { .. } | Restoration::Indexed { .. }
                    if consumed.starts_with(history) =>
                {
                    history.len()
                }
                Restoration::Checkpoint { .. } | Restoration::Indexed { .. } => 0,
            };
            if length > 0 && !matches!(layout.restoration, Restoration::CommonPrefix) {
                let (path, expected) = if indexed {
                    let (_, _, rows) = indexed::window(length, 1).next().unwrap();
                    ("window/0", layout.rows_type(rows))
                } else {
                    ("pages/0/values", layout.page_type())
                };
                ensure!(
                    store.langtype(&format!("{}/{path}", lock.cache))? == expected,
                    "session cache layout changed, start a new session"
                );
            }
            if !indexed {
                store.invalidate(&lock.committed)?;
            }
            length
        } else {
            0
        };
        if previous == 0 && matches!(layout.restoration, Restoration::Checkpoint { .. }) {
            store.delete_tree(&format!("{}/", lock.cache))?;
            lock.release_prefix(store)?;
        }
        let resident = layout.resident_rows(capacity);
        let (position, shared) = match layout.restoration {
            Restoration::CommonPrefix => {
                let shared = lock.match_prefix(store, consumed, previous, committed)?;
                (previous.max(shared.len() * PAGE_ROWS), Some(shared))
            }
            Restoration::Checkpoint { resident_rows, .. } => {
                if previous > 0 && capacity > resident_rows {
                    lock.release_prefix(store)?;
                }
                let shared = (capacity <= resident_rows)
                    .then(|| lock.owned(store))
                    .transpose()?;
                (previous, shared)
            }
            Restoration::Indexed { .. } => (previous, None),
        };
        let (mut history, mut activity, sources) = Self::restore_pages(
            store,
            &lock.cache,
            layout,
            capacity,
            position,
            shared.as_deref().unwrap_or_default(),
        )?;
        let paired = match layout.paired_width() {
            0 => None,
            width => {
                let mut pairs = PairedRows {
                    rows: DeviceBuffer::new(layout.paired_slots(resident) * width)?,
                    width,
                };
                if position % 2 == 1 {
                    let values = store.array::<f32>(&format!("{}/state/unpaired", lock.cache))?;
                    ensure!(values.len() == width, "unpaired row width");
                    pairs.rows.upload(pairs.offset(position - 1), values)?;
                }
                Some(pairs)
            }
        };
        let indexed = indexed
            .then(|| {
                indexed::IndexedHistory::reopen(
                    store,
                    &lock,
                    &mut history,
                    layout.cache_devices()?,
                    position,
                    capacity,
                    &mut activity,
                    sources,
                )
            })
            .transpose()?;
        Ok(Self {
            prediction: None,
            paired,
            indexed,
            prior_tokens,
            speculative_start: usize::MAX,
            device_start: None,
            lock,
            activity,
            history,
            layout,
            resident,
            tokens: consumed[..position].to_vec(),
            shared,
        })
    }

    pub(crate) fn remaining_cache_bytes(&self, granularity: usize) -> CacheReservation {
        self.indexed
            .as_ref()
            .map_or_else(CacheReservation::default, |history| {
                history.remaining_bytes(granularity)
            })
    }

    pub(crate) fn attention_table(&mut self, end: usize, peers: &[i32]) -> Result<u64> {
        ensure!(
            end - self.position() <= self.layout.prefill_rows(),
            "attention block exceeds reserved prefill rows"
        );
        match &mut self.indexed {
            Some(indexed) => indexed.prepare(&mut self.history, end, peers)?,
            None => self.history.share(peers)?,
        }
        Ok(self.history.table())
    }

    pub(crate) fn pair_storage(&self) -> (u64, u64) {
        let pairs = self.paired.as_ref().unwrap();
        (
            pairs.rows.address as u64,
            (pairs.rows.size / (2 * pairs.width)) as u64,
        )
    }

    pub(crate) fn pair_address(&self, position: usize) -> u64 {
        let pairs = self.paired.as_ref().unwrap();
        pairs.rows.address.wrapping_add(pairs.offset(position)) as u64
    }

    pub(crate) fn prior_tokens(&self) -> &[u32] {
        &self.prior_tokens
    }

    pub(crate) fn begin_verification(&mut self) {
        self.speculative_start = self.position() + 1;
    }

    pub(crate) fn accept(&mut self, position: usize) {
        assert!((self.speculative_start..=self.position()).contains(&position));
        self.tokens.truncate(position);
        self.speculative_start = usize::MAX;
    }

    #[cfg(test)]
    pub(crate) fn device_page_hits(&self) -> usize {
        self.activity.device_page_hits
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
        &'a mut self,
        store: &'a mut Store,
        name: &str,
        size: usize,
    ) -> Result<&'a mut [f32]> {
        assert_eq!(self.speculative_start, usize::MAX);
        let path = format!("{}/state/{name}", self.lock.cache);
        let bytes = if self.position() == 0 {
            let bytes = store.allocate_typed(&path, size * 4, &format!("[{size}]float32"))?;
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

    pub(crate) fn publish_completed(&mut self, store: &mut Store) -> Result<()> {
        ensure!(self.speculative_start == usize::MAX, "unverified session");
        if self.indexed.is_some() {
            return Ok(());
        }
        let _phase = super::cuda_memory::Readback::Checkpoint.enter();
        self.flush_device_rows(store, self.position() / PAGE_ROWS * PAGE_ROWS)?;
        if let Some(pages) = &mut self.shared {
            self.history.seal(self.tokens.len() / PAGE_ROWS);
            self.activity.published_pages +=
                self.lock
                    .publish_prefix(store, &self.tokens, pages, &self.history, self.layout)?;
        }
        Ok(())
    }

    pub(crate) fn discard(self) -> CacheActivity {
        self.activity
    }

    pub fn commit(mut self, store: &mut Store) -> Result<CacheActivity> {
        let _phase = super::cuda_memory::Readback::Checkpoint.enter();
        self.publish_completed(store)?;
        let position = self.position();
        if let Some(indexed) = &mut self.indexed {
            if store.contains(&self.lock.committed)? {
                store.invalidate(&self.lock.committed)?;
            }
            if indexed.shared.is_empty() {
                self.lock.release_prefix(store)?;
            }
            self.activity.published_pages += indexed.seal(store, &self.lock, &self.tokens)?;
            indexed.commit(store, &self.lock.cache, &self.history, position)?;
        } else {
            self.flush_device_rows(store, self.position())?;
        }
        if let Some(pairs) = &self.paired
            && self.position() % 2 == 1
        {
            let width = pairs.width;
            let bytes = store.allocate_typed(
                &format!("{}/state/unpaired", self.lock.cache),
                width * size_of::<f32>(),
                &format!("[{width}]float32"),
            )?;
            pairs.rows.download_into(
                pairs.offset(self.position() - 1),
                bytemuck::cast_slice_mut(bytes),
            )?;
        }
        store.put_slice(&format!("{}/tokens", self.lock.cache), &self.tokens)?;
        store.put(&self.lock.committed, true)?;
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
        store.put_slice("/sessions/example/cache/pages/0/values", &[5u8; 8192])?;
        store.put_slice("/sessions/example2/cache/pages/0/values", &[3u8; 8192])?;
        store.put("/sessions/example2/ready", true)?;
        store.put_slice("/weights/embedding", &[7u8; 8192])?;
        assert!(release(&mut store, "").is_err());
        assert!(release(&mut store, "../weights").is_err());
        let active = SessionLock::acquire(&store, "example")?;
        assert!(release_uncommitted(&mut store, "example").is_err());
        drop(active);
        release_uncommitted(&mut store, "example")?;
        release_uncommitted(&mut store, "example2")?;
        assert!(store.contains("/sessions/example2/ready")?);
        assert!(!store.contains("/sessions/example/cache/pages/0/values")?);
        assert_eq!(
            store.read("/sessions/example2/cache/pages/0/values")?,
            &[3; 8192]
        );
        assert_eq!(store.read("/weights/embedding")?, &[7; 8192]);
        release(&mut store, "example2")?;
        assert!(!store.contains("/sessions/example2/ready")?);
        Ok(())
    }

    const LAYOUT: Layout = Layout {
        layers: 1,
        stride: 128,
        element: crate::storage::session::CacheElement::Float32E8M23,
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
        assert!(!store.contains("/sessions/parent/cache/pages/1/values")?);
        assert!(store.contains("/sessions/branch/cache/pages/1/values")?);
        release(&mut store, "parent")?;
        fork(&mut store, "branch", "sibling")?;
        let sibling = Session::start(&mut store, "sibling", &[1; 130], 130, LAYOUT, true)?;
        let restored = Session::start(&mut store, "branch", &[1; 130], 130, LAYOUT, true)?;
        assert_eq!(
            restored.history.pages[0].address(),
            sibling.history.pages[0].address()
        );
        assert_ne!(
            restored.history.pages[1].address(),
            sibling.history.pages[1].address()
        );
        drop(sibling);
        release(&mut store, "sibling")?;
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
    fn private_pages_grow_and_recycle_without_replacing_the_table() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "growth", &[1], PAGE_ROWS * 32, LAYOUT, true)?;
        let table = session.history.table();
        assert!(session.history.pages.is_empty());
        assert_eq!(session.history.capacity(), 32);
        for end in [127, 128, 129, 384, 385] {
            session.history.grow(end)?;
            assert_eq!(session.history.table(), table);
            assert_eq!(session.history.pages.len(), end.div_ceil(PAGE_ROWS));
        }
        let tail = session.history.pages[3].address();
        let first = session.history.pages[0].address();
        session.history.seal(1);
        assert!(session.history.upload(0, 0, &[2.; 128]).is_err());
        drop(session);
        let mut next = Session::start(&mut store, "next", &[1], PAGE_ROWS, LAYOUT, true)?;
        next.history.grow(PAGE_ROWS)?;
        assert_eq!(next.history.pages[0].address(), tail);
        assert_ne!(next.history.pages[0].address(), first);
        assert!(next.history.grow(PAGE_ROWS + 1).is_err());
        Ok(())
    }

    #[test]
    fn reopening_private_tail_uses_one_mapping() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut previous = None;
        for end in 1..10 {
            let mut session =
                Session::start(&mut store, "tail", &[1; 12], PAGE_ROWS, LAYOUT, true)?;
            assert_eq!(session.position(), end - 1);
            session.append(&mut store, 0, &[1.; 128])?;
            let address = session.history.pages[0].address();
            assert_eq!(*previous.get_or_insert(address), address);
            session.advance(1);
            session.commit(&mut store)?;
        }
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
        store.invalidate("/sessions/broken/cache/pages/0/values")?;
        let error = Session::start(&mut store, "broken", &[7, 8], 2, LAYOUT, true)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("missing /sessions/broken/cache/pages/0/values")
        );
        Ok(())
    }

    #[test]
    fn device_cache_persists_only_verified_rows_across_pages() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let layout = Layout {
            layers: 2,
            ..LAYOUT
        };
        let mut session = Session::start(&mut store, "device", &[1], PAGE_ROWS + 2, layout, true)?;
        for layer in 0..layout.layers {
            session
                .history
                .upload(layer, 0, &vec![layer as f32; PAGE_ROWS * layout.stride])?;
            session.history.upload(layer, PAGE_ROWS, &[99.0; 256])?;
        }
        session.advance_device(&[1; PAGE_ROWS - 1]);
        session.begin_verification();
        session.advance_device(&[1, 2, 3]);
        session.accept(PAGE_ROWS);
        session.publish_completed(&mut store)?;
        assert_eq!(session.activity.written_rows, PAGE_ROWS * layout.layers);
        assert!(!store.contains("/sessions/device/cache/pages/1/values")?);
        for layer in 0..layout.layers {
            session
                .history
                .upload(layer, PAGE_ROWS, &[layer as f32 + 4.0; 128])?;
        }
        session.advance_device(&[4]);
        assert_eq!(
            session.commit(&mut store)?.written_rows,
            (PAGE_ROWS + 1) * layout.layers
        );
        let key = "/sessions/device/cache/pages/1/values";
        assert_eq!(store.langtype(key)?, "[2,128,128]float32");
        let values = store.array::<f32>(key)?;
        for layer in 0..layout.layers {
            let start = layer * PAGE_ROWS * layout.stride;
            assert_eq!(&values[start..start + 128], &[layer as f32 + 4.0; 128]);
        }
        Ok(())
    }

    #[test]
    fn rejected_pairs_do_not_overwrite_the_committed_row() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let layout = Layout {
            element: crate::storage::session::CacheElement::Float32E8M23,
            restoration: Restoration::Checkpoint {
                resident_rows: 512,
                paired_width: 1,
            },
            ..LAYOUT
        };
        let mut request = Session::start(&mut store, "draft", &[3], 5, layout, true)?;
        request.begin_verification();
        let draft = [3, 4, 5, 6, 7];
        request
            .paired
            .as_mut()
            .unwrap()
            .rows
            .upload(0, &[3., 4., 5., 6., 7.])?;
        for (position, &value) in draft.iter().enumerate() {
            request.history.upload(0, position, &[value as f32; 128])?;
        }
        request.advance_device(&draft);
        request.accept(3);
        assert_eq!(request.commit(&mut store)?.written_rows, 3);
        let next = Session::start(&mut store, "draft", &[3, 4, 5, 9], 5, layout, true)?;
        let mut row = [0.; 1];
        next.paired
            .as_ref()
            .unwrap()
            .rows
            .download_into(2, &mut row)?;
        assert_eq!(row, [5.]);
        assert_eq!(next.prior_tokens(), [3, 4, 5]);
        Ok(())
    }
}
