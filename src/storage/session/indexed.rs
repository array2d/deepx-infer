mod transfer;

use super::{
    CacheActivity, CacheDevices, CacheReservation, DeviceHistory, HistoryPlacement, HistoryTable,
    Layout, PAGE_ROWS, Restoration, SessionLock, Store,
    shared_prefix::{PageHash, directory, published},
};
use crate::{
    nn::modules::transformer::deepseek::{
        HEAD as WIDTH, PAIRED_WIDTH, SOURCES,
        experts::LAYERS,
        index::{INDEX_OFFSET, KEY_BYTES, SEGMENT_ROWS, SEGMENTS, TABLE_SIZE, WINDOW_PAGES},
    },
    storage::{
        DeviceMapping,
        cuda_memory::{self, download_bytes, download_layers_into},
    },
};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};

const _: () = assert!(WINDOW_PAGES.is_power_of_two());
pub(crate) const MAXIMUM_PREFILL: usize = PAGE_ROWS * (WINDOW_PAGES - 1);
const COMPRESSED_ROW_BYTES: usize = Layout::DEEPSEEK_INDEXED.row_bytes();

impl Layout {
    pub(super) fn address_table(self, pages: usize) -> HistoryTable {
        match self.restoration {
            Restoration::Indexed { devices, .. } => {
                HistoryTable::Indexed(TABLE_SIZE * devices.history_tables())
            }
            _ => HistoryTable::Pages(pages),
        }
    }

    pub(crate) const DEEPSEEK_INDEXED: Self = Self {
        layers: LAYERS,
        stride: WIDTH,
        element: crate::storage::session::CacheElement::Float16E8M7,
        restoration: Restoration::Indexed {
            prefill_pages: 1,
            devices: CacheDevices {
                devices: [0; 8],
                count: 1,
                private_rank: 0,
                index_parallel_minimum: 0,
                history_owner_minimum: 0,
                request_history_minimum: 0,
                replicated_history_maximum: 0,
                placement: HistoryPlacement::Segmented,
            },
        },
    };

    pub(super) fn window_rank(self, capacity: usize) -> usize {
        match self.restoration {
            Restoration::Indexed { devices, .. }
                if devices.placement == HistoryPlacement::Replicated =>
            {
                0
            }
            Restoration::Indexed { devices, .. }
                if devices.placement == HistoryPlacement::Request
                    || (capacity < SEGMENT_ROWS && devices.owner_routing(capacity)) =>
            {
                devices.private_rank
            }
            _ => 0,
        }
    }

    pub(super) fn allocate_window(
        self,
        capacity: usize,
        count: usize,
        _sources: &mut [Vec<Segment>; 4],
    ) -> Result<Vec<DeviceMapping>> {
        let rank = self.window_rank(capacity);
        let mut devices = self.cache_devices()?;
        let writer = if rank == 0 { -1 } else { devices.devices[0] };
        devices.devices.swap(0, rank);
        cuda_memory::on_device(devices.devices[0], || {
            // The primary window and private compressed rows have the same
            // owner and read-only peers. Reserve them together. Never combine
            // mappings across sessions or across a shareable segment boundary.
            #[cfg(feature = "parallel-residual")]
            if devices.placement == HistoryPlacement::Replicated
                && devices.index_parallel_minimum > 0
                && (2..SEGMENT_ROWS).contains(&capacity)
            {
                debug_assert_eq!(rank, 0);
                let primary = devices.devices[0];
                let rows = std::array::from_fn::<_, 4, _>(|i| capacity / ratio(i));
                let mut sizes = vec![self.page_bytes(1); count];
                sizes.extend(rows.map(|n| n * COMPRESSED_ROW_BYTES));
                let key_sizes = rows.map(|n| n * KEY_BYTES);
                if devices.private_rank == 0 {
                    sizes.extend(key_sizes);
                }
                let mut pages = DeviceMapping::transient_regions(&sizes)?;
                pages[0].grant_access(&devices.ranks()[1..], primary)?;
                let keys = if devices.private_rank == 0 {
                    pages.split_off(count + 4)
                } else {
                    cuda_memory::on_device(devices.devices[devices.private_rank], || {
                        DeviceMapping::transient_regions(&key_sizes)
                    })?
                };
                for (list, (compressed, index)) in
                    _sources.iter_mut().zip(pages.drain(count..).zip(keys))
                {
                    list.push(Segment { compressed, index });
                }
                return Ok(pages);
            }
            #[cfg(feature = "parallel-residual")]
            if devices.placement == HistoryPlacement::Replicated && count > 1 {
                let pages = DeviceMapping::transient_regions(&vec![self.page_bytes(1); count])?;
                pages[0].grant_access(&devices.ranks()[1..], writer)?;
                return Ok(pages);
            }
            (0..count)
                .map(|_| {
                    let page = DeviceMapping::allocate_bytes(self.page_bytes(1))?;
                    page.grant_access(&devices.ranks()[1..], writer)?;
                    Ok(page)
                })
                .collect()
        })
    }

    pub(crate) fn with_prefill(mut self, rows: usize) -> Result<Self> {
        if let Restoration::Indexed { prefill_pages, .. } = &mut self.restoration {
            ensure!(rows <= MAXIMUM_PREFILL, "indexed prefill exceeds window");
            *prefill_pages = rows.div_ceil(PAGE_ROWS);
        } else {
            ensure!(rows <= PAGE_ROWS, "prefill exceeds page");
        }
        Ok(self)
    }

    pub(crate) fn for_temporary_request(mut self, capacity: usize) -> Self {
        if let Restoration::Indexed { devices, .. } = &mut self.restoration {
            devices.placement = if capacity <= devices.replicated_history_maximum {
                HistoryPlacement::Replicated
            } else if devices.request_history_minimum > 0
                && capacity >= devices.request_history_minimum
            {
                HistoryPlacement::Request
            } else {
                HistoryPlacement::Segmented
            };
        }
        self
    }

    pub(crate) fn for_request(mut self, slot: usize) -> Self {
        if let Restoration::Indexed { devices, .. } = &mut self.restoration {
            devices.private_rank = slot % devices.count;
        }
        self
    }

    pub(crate) fn indexed_on(devices: CacheDevices) -> Self {
        Self {
            restoration: Restoration::Indexed {
                prefill_pages: 1,
                devices,
            },
            ..Self::DEEPSEEK_INDEXED
        }
    }
}

fn ratio(source: usize) -> usize {
    if source == 3 { 1 } else { 2 }
}

impl CacheDevices {
    pub(crate) fn history_tables(self) -> usize {
        if self.replicated_history_maximum > 0 {
            self.count
        } else {
            1
        }
    }

    pub(super) fn replica_bytes(self, capacity: usize, pages: usize) -> usize {
        if self.placement != HistoryPlacement::Replicated {
            return 0;
        }
        let rows = (0..SOURCES.len())
            .map(|source| capacity / ratio(source))
            .sum::<usize>();
        (pages * LAYERS * PAGE_ROWS + rows) * COMPRESSED_ROW_BYTES
    }

    pub(crate) fn owner_routing(self, batch: usize) -> bool {
        self.history_owner_minimum > 0 && batch >= self.history_owner_minimum && self.count > 1
    }

    pub(crate) fn shared_rank(self, source: usize, number: usize) -> usize {
        let group = number * ratio(source);
        (group / 2 * 5 + source + group % 2) % self.count
    }

    fn owner(self, capacity: usize, source: usize, number: usize) -> usize {
        let rank = self.shared_rank(source, number);
        if (number + 1) * SEGMENT_ROWS <= capacity / ratio(source) {
            return rank;
        }
        match number {
            0 => self.private_rank,
            _ => (rank + self.private_rank) % self.count,
        }
    }

    fn compressed_rank(self, index_rank: usize) -> usize {
        match self.placement {
            HistoryPlacement::Segmented => index_rank,
            HistoryPlacement::Request => self.private_rank,
            HistoryPlacement::Replicated => 0,
        }
    }

    fn history_owner(self, capacity: usize, source: usize, end: usize) -> Option<usize> {
        if self.placement != HistoryPlacement::Segmented {
            return Some(self.compressed_rank(0));
        }
        let count = (end / ratio(source)).div_ceil(SEGMENT_ROWS);
        let first = self.owner(capacity, source, 0);
        (1..count)
            .all(|number| self.owner(capacity, source, number) == first)
            .then_some(first)
    }

    pub(super) fn unallocated(
        self,
        capacity: usize,
        granularity: usize,
        mapped: [usize; 4],
    ) -> CacheReservation {
        let mut bytes = CacheReservation::default();
        for (source, allocated) in mapped.into_iter().enumerate() {
            let length = capacity / ratio(source);
            for number in allocated..length.div_ceil(SEGMENT_ROWS) {
                let rows = (length - number * SEGMENT_ROWS).min(SEGMENT_ROWS);
                let rank = self.owner(capacity, source, number);
                bytes[self.compressed_rank(rank)] +=
                    (rows * COMPRESSED_ROW_BYTES).next_multiple_of(granularity);
                bytes[rank] += (rows * KEY_BYTES).next_multiple_of(granularity);
            }
        }
        bytes
    }

    fn segment<T>(
        self,
        capacity: usize,
        source: usize,
        number: usize,
        run: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        cuda_memory::on_device(self.devices[self.owner(capacity, source, number)], run)
    }
}

fn device_key(key: &str) -> Result<String> {
    let device = cuda_memory::identity(cuda_memory::current_device()?)?;
    Ok(format!("{key}/device/{device}"))
}

fn objects(rows: usize) -> [(&'static str, usize, String); 2] {
    [
        (
            "compressed",
            rows * COMPRESSED_ROW_BYTES,
            format!("[{rows},{WIDTH}]bfloat16"),
        ),
        (
            "index",
            rows * KEY_BYTES,
            format!("[{rows},{KEY_BYTES}]uint8"),
        ),
    ]
}

pub(super) struct Segment {
    compressed: DeviceMapping,
    index: DeviceMapping,
}

impl Segment {
    fn checkpoint(
        &self,
        store: &mut Store,
        root: &str,
        source: usize,
        number: usize,
        rows: usize,
    ) -> Result<()> {
        for ((kind, bytes, langtype), mapping) in objects(rows)
            .into_iter()
            .zip([&self.compressed, &self.index])
        {
            let key = format!("{root}/{kind}/{source}/{number}");
            download_bytes(mapping, store.allocate_typed(&key, bytes, &langtype)?)?;
            if rows == SEGMENT_ROWS {
                mapping.publish_typed(store, &device_key(&key)?, &langtype)?;
            }
        }
        Ok(())
    }

    fn reopen(
        store: &mut Store,
        root: &str,
        source: usize,
        number: usize,
        rows: usize,
        capacity: usize,
        activity: &mut CacheActivity,
    ) -> Result<Self> {
        let [compressed, index] = objects(rows);
        let mut load = |(kind, bytes, langtype): (&str, usize, String)| -> Result<DeviceMapping> {
            let key = format!("{root}/{kind}/{source}/{number}");
            let mut restore = |store: &mut Store| -> Result<DeviceMapping> {
                ensure!(
                    store.langtype(&key)? == langtype,
                    "invalid segment type at {key}"
                );
                let contents = store.read(&key)?;
                ensure!(contents.len() == bytes, "invalid segment {key}");
                let mut mapping = DeviceMapping::allocate_bytes(bytes / rows * capacity)?;
                mapping.upload_bytes(0, contents)?;
                activity.restored_bytes += bytes;
                Ok(mapping)
            };
            if rows < SEGMENT_ROWS {
                return restore(store);
            }
            let device = device_key(&key)?;
            let (mapping, hit) = store.prefix_device(&device, bytes, &langtype, restore)?;
            activity.device_page_hits += usize::from(hit);
            Ok(mapping)
        };
        Ok(Self {
            compressed: load(compressed)?,
            index: load(index)?,
        })
    }
}

pub(super) struct IndexedHistory {
    devices: CacheDevices,
    capacity: usize,
    sources: [Vec<Segment>; 4],
    replicas: Vec<DeviceMapping>,
    mapped_end: usize,
    pub(super) shared: Vec<PageHash>,
}

pub(super) fn window(position: usize, pages: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let start = position.saturating_sub(PAGE_ROWS);
    (start / PAGE_ROWS..position.div_ceil(PAGE_ROWS))
        .enumerate()
        .map(move |(piece, page)| {
            let first = start.max(page * PAGE_ROWS);
            (
                piece,
                first % (pages * PAGE_ROWS),
                position.min((page + 1) * PAGE_ROWS) - first,
            )
        })
}

impl super::Session {
    #[cfg(feature = "inference-profile")]
    pub(crate) fn window_rank(&self) -> usize {
        self.indexed
            .as_ref()
            .map_or(0, |indexed| self.layout.window_rank(indexed.capacity))
    }

    // Before the first full segment, every source uses the same index owner.
    #[cfg(feature = "parallel-residual")]
    pub(crate) fn private_index_rank(&self) -> Option<usize> {
        let history = self.indexed.as_ref()?;
        (history.capacity < SEGMENT_ROWS
            && history.devices.count == 8
            && history.devices.index_parallel_minimum > 0
            && history.devices.index_parallel_minimum <= 8192)
            .then_some(history.devices.private_rank)
    }

    pub(crate) fn replicated_history(&self) -> bool {
        self.indexed
            .as_ref()
            .is_some_and(|history| !history.replicas.is_empty())
    }

    pub(crate) fn history_owner(&self, source: usize, end: usize) -> Option<usize> {
        match &self.indexed {
            Some(indexed) => indexed.devices.history_owner(indexed.capacity, source, end),
            None => Some(0),
        }
    }
}

fn replica_addresses(table: &mut [u64], base: u64, capacity: usize, pages: usize) {
    let page_bytes = PAGE_ROWS * LAYERS * COMPRESSED_ROW_BYTES;
    for (page, address) in table[..WINDOW_PAGES].iter_mut().enumerate() {
        *address = base + ((page % pages) * page_bytes) as u64;
    }
    let mut start = base + (pages * page_bytes) as u64;
    for (source, entries) in table[WINDOW_PAGES..INDEX_OFFSET]
        .chunks_exact_mut(SEGMENTS)
        .enumerate()
    {
        let rows = capacity / ratio(source);
        for (number, address) in entries[..rows.div_ceil(SEGMENT_ROWS)]
            .iter_mut()
            .enumerate()
        {
            *address = start + (number * SEGMENT_ROWS * COMPRESSED_ROW_BYTES) as u64;
        }
        start += (rows * COMPRESSED_ROW_BYTES) as u64;
    }
}

impl IndexedHistory {
    pub(super) fn remaining_bytes(&self, granularity: usize) -> CacheReservation {
        self.devices.unallocated(
            self.capacity,
            granularity,
            self.sources.each_ref().map(Vec::len),
        )
    }

    pub(super) fn reopen(
        store: &mut Store,
        lock: &SessionLock,
        history: &mut DeviceHistory,
        devices: CacheDevices,
        position: usize,
        capacity: usize,
        activity: &mut CacheActivity,
        sources: [Vec<Segment>; 4],
    ) -> Result<Self> {
        ensure!(
            capacity <= SEGMENTS * SEGMENT_ROWS && history.layers == LAYERS,
            "invalid DeepSeek indexed layout"
        );
        let shared = if position == 0 {
            Vec::new()
        } else {
            lock.owned(store)?
        };
        ensure!(
            shared.len() == position / SEGMENT_ROWS,
            "invalid index segment count"
        );
        let mut replicas = Vec::new();
        let bytes = devices.replica_bytes(capacity, history.pages.len());
        if bytes > 0 {
            ensure!(position == 0, "replicated history requires a fresh request");
            let primary = devices.devices[0];
            for &device in &devices.ranks()[1..] {
                replicas.push(cuda_memory::on_device(device, || {
                    let replica = DeviceMapping::allocate_bytes(bytes)?;
                    replica.grant_access(&[primary], primary)?;
                    Ok(replica)
                })?);
            }
        }
        let mut indexed = Self {
            devices,
            replicas,
            capacity,
            sources,
            mapped_end: 0,
            shared,
        };
        for (piece, start, count) in window(position, history.pages.len()) {
            let path = format!("{}/window/{piece}", lock.cache);
            ensure!(
                store.langtype(&path)? == Layout::DEEPSEEK_INDEXED.rows_type(count),
                "window shape"
            );
            let data = store.read(&path)?;
            ensure!(
                data.len() == count * LAYERS * COMPRESSED_ROW_BYTES,
                "invalid window checkpoint"
            );
            let page = &mut history.pages[start / PAGE_ROWS];
            cuda_memory::on_device(page.device(), || {
                page.upload_page_rows(data, COMPRESSED_ROW_BYTES, start % PAGE_ROWS, count, LAYERS)
            })?;
            activity.restored_bytes += data.len();
        }
        for (source, layer) in SOURCES.into_iter().enumerate() {
            let length = position / ratio(source);
            for number in 0..length.div_ceil(SEGMENT_ROWS) {
                let rows = (length - number * SEGMENT_ROWS).min(SEGMENT_ROWS);
                let segment = devices.segment(capacity, source, number, || {
                    let capacity = indexed.segment_rows(source, number);
                    if rows == SEGMENT_ROWS {
                        let _guard = store.lock("prefixes")?;
                        let root = directory(&indexed.shared[(number + 1) * ratio(source) - 1]);
                        Segment::reopen(store, &root, layer, number, rows, capacity, activity)
                    } else {
                        Segment::reopen(store, &lock.cache, layer, number, rows, capacity, activity)
                    }
                })?;
                indexed.sources[source].push(segment);
            }
        }
        Ok(indexed)
    }

    fn segment_rows(&self, source: usize, number: usize) -> usize {
        (self.capacity / ratio(source) - number * SEGMENT_ROWS).min(SEGMENT_ROWS)
    }

    pub(super) fn prepare(
        &mut self,
        history: &mut DeviceHistory,
        end: usize,
        peers: &[i32],
    ) -> Result<()> {
        ensure!(end <= self.capacity, "indexed history capacity");
        ensure!(peers == &self.devices.ranks()[1..], "cache peers changed");
        if end <= self.mapped_end {
            return Ok(());
        }
        let mut slots = vec![0; TABLE_SIZE * self.devices.history_tables()];
        for (slot, page) in slots[..WINDOW_PAGES]
            .iter_mut()
            .zip(history.pages.iter().cycle())
        {
            *slot = page.address() as u64;
        }
        let mut covered = self.capacity;
        for source in 0..SOURCES.len() {
            let ratio = ratio(source);
            let previous = (self.mapped_end / ratio).div_ceil(SEGMENT_ROWS);
            let count = (end / ratio).div_ceil(SEGMENT_ROWS);
            covered = covered.min((count * SEGMENT_ROWS + 1) * ratio - 1);
            for number in previous..count {
                let devices = self.devices;
                let index_rank = devices.owner(self.capacity, source, number);
                let compressed_rank = devices.compressed_rank(index_rank);
                if number == self.sources[source].len() {
                    let rows = self.segment_rows(source, number);
                    let allocate = |rank: usize, stride| {
                        cuda_memory::on_device(devices.devices[rank], || {
                            DeviceMapping::allocate_bytes(rows * stride)
                        })
                    };
                    self.sources[source].push(Segment {
                        compressed: allocate(compressed_rank, COMPRESSED_ROW_BYTES)?,
                        index: allocate(index_rank, KEY_BYTES)?,
                    });
                }
                let segment = &self.sources[source][number];
                let primary = devices.devices[0];
                let writer = if number < self.shared.len() / ratio {
                    -1
                } else {
                    primary
                };
                let scorer = devices.shared_rank(source, number);
                let peers = [primary, devices.devices[scorer]];
                let start = usize::from(index_rank == 0);
                let end = 1 + usize::from(scorer != 0 && scorer != index_rank);
                let mut readers = devices;
                readers.devices.swap(0, index_rank);
                let index_readers = if devices.index_parallel_minimum > 0 {
                    &readers.ranks()[1..]
                } else {
                    &peers[start..end]
                };
                cuda_memory::on_device(segment.index.device(), || {
                    segment.index.grant_access(index_readers, writer)
                })?;
                let mut readers = devices;
                readers.devices.swap(0, compressed_rank);
                cuda_memory::on_device(segment.compressed.device(), || {
                    segment
                        .compressed
                        .grant_access(&readers.ranks()[1..], writer)
                })?;
            }
            for (number, segment) in self.sources[source].iter().take(count).enumerate() {
                let slot = source * SEGMENTS + number;
                slots[WINDOW_PAGES + slot] = segment.compressed.address() as u64;
                slots[INDEX_OFFSET + slot] = segment.index.address() as u64;
            }
        }
        for (table, replica) in slots[TABLE_SIZE..]
            .chunks_exact_mut(TABLE_SIZE)
            .zip(&self.replicas)
        {
            replica_addresses(
                table,
                replica.address() as u64,
                self.capacity,
                history.pages.len(),
            );
        }
        history.addresses.upload(0, &slots)?;
        self.mapped_end = covered;
        Ok(())
    }

    pub(super) fn seal(
        &mut self,
        store: &mut Store,
        lock: &SessionLock,
        tokens: &[u32],
    ) -> Result<usize> {
        let mut created = 0;
        while self.shared.len() < tokens.len() / SEGMENT_ROWS {
            let start = self.shared.len() * SEGMENT_ROWS;
            let block = &tokens[start..start + SEGMENT_ROWS];
            let mut digest = Sha256::new();
            digest.update(
                self.shared
                    .last()
                    .copied()
                    .unwrap_or_else(|| Layout::DEEPSEEK_INDEXED.checkpoint_root()),
            );
            digest.update(bytemuck::cast_slice::<_, u8>(block));
            let hash = digest.finalize().into();
            let root = directory(&hash);
            let _guard = store.lock("prefixes")?;
            let mut next = self.shared.clone();
            next.push(hash);
            lock.replace_owners(store, &self.shared, &next)?;
            if !published(store, &root, block)? {
                for (source, layer) in SOURCES.into_iter().enumerate() {
                    if next.len().is_multiple_of(ratio(source)) {
                        let number = next.len() / ratio(source) - 1;
                        self.devices.segment(self.capacity, source, number, || {
                            self.sources[source][number].checkpoint(
                                store,
                                &root,
                                layer,
                                number,
                                SEGMENT_ROWS,
                            )
                        })?;
                    }
                }
                store.put_slice(&format!("{root}/tokens"), block)?;
                created += 1;
            }
            self.shared = next;
        }
        Ok(created)
    }

    pub(super) fn commit(
        &self,
        store: &mut Store,
        root: &str,
        history: &DeviceHistory,
        position: usize,
    ) -> Result<()> {
        for branch in ["window", "compressed", "index"] {
            store.delete_tree(&format!("{root}/{branch}/"))?;
        }
        for (piece, start, count) in window(position, history.pages.len()) {
            let bytes = store.allocate_typed(
                &format!("{root}/window/{piece}"),
                LAYERS * count * COMPRESSED_ROW_BYTES,
                &Layout::DEEPSEEK_INDEXED.rows_type(count),
            )?;
            let page = &history.pages[start / PAGE_ROWS];
            cuda_memory::on_device(page.device(), || {
                download_layers_into(page, COMPRESSED_ROW_BYTES, start % PAGE_ROWS, LAYERS, bytes)
            })?;
        }
        for (source, layer) in SOURCES.into_iter().enumerate() {
            let length = position / ratio(source);
            let rows = length % SEGMENT_ROWS;
            if rows > 0 {
                let number = length / SEGMENT_ROWS;
                self.devices.segment(self.capacity, source, number, || {
                    self.sources[source][number].checkpoint(store, root, layer, number, rows)
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
use crate::storage::cuda_memory::{DeviceBuffer, download_layers};
#[cfg(test)]
mod verification;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::session::{Session, fork, release};
    const LAYOUT: Layout = Layout::DEEPSEEK_INDEXED;

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn private_window_and_sources_are_disjoint_and_contiguous() -> Result<()> {
        if cuda_memory::device_count()? < 2 {
            return Ok(());
        }
        let primary = cuda_memory::current_device()?;
        let mut devices = CacheDevices::new(&[primary, if primary == 0 { 1 } else { 0 }]);
        devices.index_parallel_minimum = 128;
        devices.replicated_history_maximum = SEGMENT_ROWS;
        for capacity in [1, 2, 257, 2304, SEGMENT_ROWS - 1, SEGMENT_ROWS] {
            let layout = Layout::indexed_on(devices).for_temporary_request(capacity);
            let mut sources = Default::default();
            let pages = layout.allocate_window(capacity, 2, &mut sources)?;
            assert_eq!(pages.len(), 2);
            if !(2..SEGMENT_ROWS).contains(&capacity) {
                assert!(sources.iter().all(Vec::is_empty));
                continue;
            }
            let mut next = pages[0].address() as usize;
            for page in &pages {
                assert_eq!(page.address() as usize, next);
                next += layout.page_bytes(1);
            }
            for (i, list) in sources.iter().enumerate() {
                assert_eq!(list.len(), 1);
                assert_eq!(list[0].compressed.address() as usize, next);
                next += capacity / ratio(i) * COMPRESSED_ROW_BYTES;
            }
            for (i, list) in sources.iter().enumerate() {
                assert_eq!(list[0].index.address() as usize, next);
                next += capacity / ratio(i) * KEY_BYTES;
            }
        }
        Ok(())
    }

    #[test]
    fn replicated_addresses_fit_reserved_history() -> Result<()> {
        let mut devices = CacheDevices::new(&[7, 1, 3, 4, 0, 5, 6, 2]);
        devices.history_owner_minimum = 128;
        devices.request_history_minimum = SEGMENT_ROWS;
        devices.replicated_history_maximum = SEGMENTS * SEGMENT_ROWS;
        let granularity = 2 << 20;
        for capacity in [
            256,
            4097,
            SEGMENT_ROWS - 1,
            SEGMENT_ROWS,
            65537,
            131328,
            1_000_256,
            SEGMENTS * SEGMENT_ROWS,
        ] {
            let layout = Layout::indexed_on(devices)
                .with_prefill(1024)?
                .for_request(5);
            let pages = layout.resident_rows(capacity).div_ceil(PAGE_ROWS);
            let local = layout.for_temporary_request(capacity);
            let Restoration::Indexed {
                devices: placement, ..
            } = local.restoration
            else {
                unreachable!()
            };
            assert_eq!(local.window_rank(capacity), 0);
            assert_eq!(placement.compressed_rank(5), 0);
            assert_eq!(layout.address_table(pages).slots(), TABLE_SIZE * 8);
            let mut table = [0; TABLE_SIZE];
            let base = 1u64 << 40;
            replica_addresses(&mut table, base, capacity, pages);
            for (index, &address) in table[..WINDOW_PAGES].iter().enumerate() {
                assert_eq!(
                    address - base,
                    (index % pages * layout.page_bytes(1)) as u64
                );
            }
            let mut bytes = pages * layout.page_bytes(1);
            for source in 0..4 {
                for row in (0..capacity / ratio(source)).step_by(SEGMENT_ROWS) {
                    assert_eq!(
                        table[WINDOW_PAGES + source * SEGMENTS + row / SEGMENT_ROWS],
                        base + bytes as u64
                    );
                    bytes +=
                        (capacity / ratio(source) - row).min(SEGMENT_ROWS) * COMPRESSED_ROW_BYTES;
                }
            }
            assert_eq!(placement.replica_bytes(capacity, pages), bytes);
            let original = layout.cache_bytes(capacity, granularity);
            let replicated = local.cache_bytes(capacity, granularity);
            assert_eq!(
                replicated.iter().sum::<usize>() - original.iter().sum::<usize>(),
                7 * bytes.next_multiple_of(granularity)
            );
            assert!(replicated[1..].iter().all(|&reserved| reserved >= bytes));
        }
        devices.replicated_history_maximum = 65536;
        let layout = Layout::indexed_on(devices).for_request(1);
        assert_eq!(layout.for_temporary_request(65537).window_rank(65537), 1);
        Ok(())
    }

    #[test]
    fn window_follows_private_history_in_the_device_budget() -> Result<()> {
        let mut devices = CacheDevices::new(&[7, 1, 3, 4, 0, 5, 6, 2]);
        let granularity = 2 << 20;
        let original = Layout::indexed_on(devices).with_prefill(1024)?;
        devices.history_owner_minimum = 128;
        let placed = Layout::indexed_on(devices).with_prefill(1024)?;
        for slot in 0..32 {
            let layout = placed.for_request(slot);
            for capacity in [127, 128, 10100, SEGMENT_ROWS - 1, SEGMENT_ROWS, 1000100] {
                let rank = if (128..SEGMENT_ROWS).contains(&capacity) {
                    slot % 8
                } else {
                    0
                };
                assert_eq!(layout.window_rank(capacity), rank);
                let mut expected = original
                    .for_request(slot)
                    .cache_bytes(capacity, granularity);
                let window = capacity.div_ceil(PAGE_ROWS).min(16) * layout.page_bytes(granularity);
                expected[0] -= window;
                expected[rank] += window;
                assert_eq!(layout.cache_bytes(capacity, granularity), expected);
            }
        }
        Ok(())
    }

    #[test]
    fn attention_execution_follows_the_actual_segment_owners() {
        for count in [2, 4, 8] {
            let mut devices = CacheDevices::new(&[0, 1, 2, 3, 4, 5, 6, 7][..count]);
            for rank in 0..count {
                devices.private_rank = rank;
                for source in 0..SOURCES.len() {
                    assert_eq!(devices.history_owner(10000, source, 10000), Some(rank));
                    let first = SEGMENT_ROWS * ratio(source);
                    assert_eq!(
                        devices.history_owner(1000000, source, first),
                        Some(source % count)
                    );
                    assert_eq!(
                        devices.history_owner(1000000, source, first + ratio(source)),
                        None
                    );
                }
                for capacity in [10100, SEGMENT_ROWS - 1, SEGMENT_ROWS, 100100, 1000100] {
                    for end in [1, 512, 10000, capacity] {
                        assert_eq!(
                            (0..SOURCES.len())
                                .all(|source| devices.history_owner(capacity, source, end)
                                    == Some(0)),
                            rank == 0 && capacity < SEGMENT_ROWS
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn only_segments_that_can_seal_use_the_shared_placement() {
        let layout = Layout::indexed_on(CacheDevices::new(&[0, 1, 2, 3, 4, 5, 6, 7]));
        let granularity = 2 * 1024 * 1024;
        for capacity in [
            SEGMENT_ROWS - 1,
            SEGMENT_ROWS,
            SEGMENT_ROWS + 1,
            SEGMENT_ROWS * 2 - 1,
            SEGMENT_ROWS * 2,
            SEGMENT_ROWS * 2 + 2,
            100_016,
            1_000_016,
        ] {
            let complete = std::array::from_fn(|source| capacity / ratio(source) / SEGMENT_ROWS);
            let mut tails = [0; 8];
            for slot in 0..32 {
                let Restoration::Indexed { devices, .. } = layout.for_request(slot).restoration
                else {
                    unreachable!()
                };
                let mut shared = [0; 8];
                let mut private = [0; 8];
                for (source, segments) in complete.into_iter().enumerate() {
                    for number in 0..segments {
                        let rank = devices.shared_rank(source, number);
                        assert_eq!(devices.owner(capacity, source, number), rank);
                        shared[rank] += 18 * granularity;
                    }
                    let rows = capacity / ratio(source) % SEGMENT_ROWS;
                    if rows > 0 {
                        let rank = match segments {
                            0 => slot % 8,
                            _ => (devices.shared_rank(source, segments) + slot) % 8,
                        };
                        assert_eq!(devices.owner(capacity, source, segments), rank);
                        private[rank] += (rows * COMPRESSED_ROW_BYTES)
                            .next_multiple_of(granularity)
                            + (rows * KEY_BYTES).next_multiple_of(granularity);
                    }
                }
                let total = devices.unallocated(capacity, granularity, [0; 4]);
                assert_eq!(
                    devices.unallocated(capacity, granularity, complete),
                    private
                );
                for rank in 0..8 {
                    assert_eq!(total[rank], shared[rank] + private[rank]);
                    tails[rank] += private[rank];
                }
            }
            assert_eq!(tails, [tails[0]; 8]);
        }
    }

    #[test]
    fn indexed_growth_charges_only_unallocated_segments() {
        let granularity = 2 * 1024 * 1024;
        let capacity = SEGMENT_ROWS * 2 + 1;
        let devices = CacheDevices::new(&[0]);
        let initial = devices.unallocated(capacity, granularity, [0; 4])[0];
        let partial = devices.unallocated(capacity, granularity, [1; 4])[0];
        assert_eq!(initial - partial, 4 * 18 * granularity);
        assert_eq!(partial, 20 * granularity);
        assert_eq!(
            devices.unallocated(capacity, granularity, [1, 1, 1, 3]),
            [0; 8]
        );
    }

    #[test]
    #[ignore = "requires four GiB of free device memory"]
    fn million_token_history_is_allocated_by_segment() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let limit = SEGMENT_ROWS * SEGMENTS;
        let mut request = Session::start(&mut store, "capacity", &[3], limit, LAYOUT, false)?;
        let table = request.attention_table(1, &[])?;
        assert_eq!(request.history.capacity(), 2);
        for end in 1..=limit {
            assert_eq!(request.attention_table(end, &[])?, table);
            let history = request.indexed.as_ref().unwrap();
            let half = (end / 2).div_ceil(SEGMENT_ROWS);
            assert_eq!(
                history.sources.each_ref().map(Vec::len),
                [half, half, half, end.div_ceil(SEGMENT_ROWS)]
            );
            request.advance_device(&[3]);
        }
        let history = request.indexed.as_ref().unwrap();
        assert_eq!(
            history.sources.each_ref().map(Vec::len),
            [SEGMENTS / 2, SEGMENTS / 2, SEGMENTS / 2, SEGMENTS]
        );
        assert_eq!(history.remaining_bytes(1), [0; 8]);
        let slots = request.history.addresses.download(TABLE_SIZE)?;
        for (slot, page) in slots.iter().zip(&request.history.pages) {
            assert_eq!(*slot, page.address() as u64);
        }
        let mut bytes = 0;
        for (source, segments) in history.sources.iter().enumerate() {
            for (number, segment) in segments.iter().enumerate() {
                let offset = WINDOW_PAGES + source * SEGMENTS + number;
                assert_eq!(slots[offset], segment.compressed.address() as u64);
                assert_eq!(
                    slots[offset + SOURCES.len() * SEGMENTS],
                    segment.index.address() as u64
                );
                bytes += segment.compressed.bytes() + segment.index.bytes();
            }
        }
        assert_eq!(bytes, limit * 5 / 2 * (COMPRESSED_ROW_BYTES + KEY_BYTES));
        let window: usize = request.history.pages.iter().map(DeviceMapping::bytes).sum();
        let pairs = request.paired.as_ref().unwrap().rows.size * 4;
        assert_eq!((window, pairs), (10 * 1024 * 1024, 130 * 3072 * 4));
        let tables = request.history.addresses.size * size_of::<u64>();
        assert_eq!(
            LAYOUT.cache_bytes(limit, 1)[0],
            bytes + window + pairs + tables
        );
        println!(
            "full indexed history rows={limit} segment_bytes={bytes} window_bytes={window} pair_bytes={pairs}"
        );
        assert!(request.attention_table(limit + 1, &[]).is_err());
        Ok(())
    }

    #[test]
    fn prefill_preserves_the_pair_before_an_odd_start() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        for rows in [PAGE_ROWS, 256, 512, 1024, 4096, 8192, MAXIMUM_PREFILL] {
            let layout = LAYOUT.with_prefill(rows)?;
            // Include the last odd start as well as the largest prefill window.
            let capacity = (rows + 4096).max(WINDOW_PAGES * PAGE_ROWS);
            let mut request = Session::start(&mut store, "prefill", &[3], capacity, layout, false)?;
            let pages = &request.history.pages;
            assert_eq!(pages.len(), (1 + rows / PAGE_ROWS).next_power_of_two());
            request.attention_table(rows, &[])?;
            let slots = request.history.addresses.download(TABLE_SIZE)?;
            for start in [0, 1, 127, 129, 2047, 2048, 4095] {
                request.advance_device(&vec![3; start - request.position()]);
                let end = start + rows;
                request.attention_table(end, &[])?;
                assert!(request.attention_table(end + 1, &[]).is_err());
                let mut addresses = std::collections::BTreeSet::new();
                for even in (start & !1..end).step_by(2) {
                    let pair = request.pair_address(even);
                    assert_eq!(pair, request.pair_address(even + 1));
                    assert!(addresses.insert(pair));
                }
                for position in start.saturating_sub(PAGE_ROWS)..end {
                    let address = slots[position / PAGE_ROWS % WINDOW_PAGES];
                    assert_ne!(address, 0);
                    assert!(
                        addresses
                            .insert(address + (position % PAGE_ROWS * COMPRESSED_ROW_BYTES) as u64)
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn private_tail_survives_rejection_and_reopen() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "original", &[7], 1050, LAYOUT, true)?;
        assert!(Session::start(&mut store, "original", &[7], 1050, LAYOUT, true).is_err());
        session.advance_device(&[7; 1024]);
        session.begin_verification();
        session.attention_table(1033, &[])?;
        let indexed = session.indexed.as_mut().unwrap();
        for source in 0..4 {
            let segment = &mut indexed.sources[source][0];
            let count = 1033 / ratio(source);
            segment
                .index
                .upload_bytes(0, &vec![source as u8 + 1; count * KEY_BYTES])?;
            segment.compressed.upload_bytes(
                0,
                bytemuck::cast_slice(&vec![
                    half::bf16::from_f32(source as f32 + 1.).to_bits();
                    count * WIDTH
                ]),
            )?;
        }
        for (number, page) in session.history.pages.iter_mut().enumerate() {
            let elements = page.bytes() / size_of::<u16>();
            let rows: Vec<_> = (0..elements)
                .map(|index| ((number * elements + index) % 32749) as u16)
                .collect();
            page.upload_bytes(0, bytemuck::cast_slice(&rows))?;
        }
        let pairs = session.paired.as_mut().unwrap();
        pairs.rows.upload(pairs.offset(1024), &[8.; PAIRED_WIDTH])?;
        session.advance_device(&[7; 9]);
        session.accept(1025);
        session.commit(&mut store)?;
        assert_eq!(
            store.read("/sessions/original/cache/index/2/0")?.len(),
            512 * KEY_BYTES
        );
        assert_eq!(
            store.read("/sessions/original/cache/index/20/0")?.len(),
            1025 * KEY_BYTES
        );
        let compressed = "/sessions/original/cache/compressed/2/0";
        assert_eq!(store.langtype(compressed)?, "[512,512]bfloat16");
        assert_eq!(store.read(compressed)?.len(), 512 * 1024);
        assert_eq!(
            store.langtype("/sessions/original/cache/window/0")?,
            "[40,127,512]bfloat16"
        );
        for token in [7, 8] {
            let mut aborted =
                Session::start(&mut store, "original", &[token; 1026], 2050, LAYOUT, true)?;
            aborted.advance_device(&[token]);
            drop(aborted);
            assert!(store.contains("/sessions/original/ready")?);
        }
        fork(&mut store, "original", "copy")?;
        release(&mut store, "original")?;
        let mut copy = Session::start(
            &mut store,
            "copy",
            &[7; 1026],
            2050,
            LAYOUT.with_prefill(512)?,
            true,
        )?;
        assert_eq!(copy.position(), 1025);
        let pairs = copy.paired.as_ref().unwrap();
        let mut restored = [0.; PAIRED_WIDTH];
        pairs
            .rows
            .download_into(pairs.offset(1024), &mut restored)?;
        assert_eq!(restored, [8.; PAIRED_WIDTH]);
        let table = copy.attention_table(1026, &[])?;
        assert_ne!(table, 0);
        for (piece, start, count) in window(1025, copy.history.pages.len()) {
            let data = download_layers(
                &copy.history.pages[start / PAGE_ROWS],
                WIDTH,
                start % PAGE_ROWS,
                count,
                LAYERS,
            )?;
            for (layer, values) in data.chunks_exact(count * WIDTH).enumerate() {
                let offset = ((start / PAGE_ROWS % 2 * LAYERS + layer) * PAGE_ROWS
                    + start % PAGE_ROWS)
                    * WIDTH;
                assert!(
                    values
                        .iter()
                        .enumerate()
                        .all(|(index, &value)| value == ((offset + index) % 32749) as u16),
                    "window piece {piece} layer {layer}"
                );
            }
        }
        for source in 0..4 {
            let segment = &copy.indexed.as_ref().unwrap().sources[source][0];
            let mut values = vec![0; (1025 / ratio(source)) * KEY_BYTES];
            download_bytes(&segment.index, &mut values)?;
            assert!(values.iter().all(|&v| v == source as u8 + 1));
        }
        drop(copy);
        release(&mut store, "copy")
    }

    #[test]
    #[ignore = "requires CUDA device sharing across processes"]
    fn sealed_segments_survive_fork_and_owner_exit() -> Result<()> {
        let length = SEGMENT_ROWS * 2;
        let tokens = vec![3; length + 1];
        if let Some(path) = std::env::var_os("DEEPX_INFER_SEGMENT_READER") {
            let mut reader = Store::open(std::path::Path::new(&path))?;
            let mut copy = Session::start(&mut reader, "copy", &tokens, length + 2, LAYOUT, true)?;
            assert_eq!(copy.position(), length);
            copy.attention_table(length + 1, &[])?;
            let hits = copy.activity.device_page_hits;
            let live = std::env::var("DEEPX_INFER_OWNER_LIVE")? == "true";
            assert_eq!(hits, if live { 10 } else { 0 });
            let restored = copy.activity.restored_bytes;
            let sealed = 5 * SEGMENT_ROWS * (COMPRESSED_ROW_BYTES + KEY_BYTES);
            assert_eq!(
                restored,
                PAGE_ROWS * LAYERS * COMPRESSED_ROW_BYTES + if live { 0 } else { sealed }
            );
            let mut window = [0; 2];
            download_bytes(&copy.history.pages[1], &mut window)?;
            assert_eq!(half::bf16::from_ne_bytes(window).to_f32(), 7.);
            println!("shared mappings {hits}, restored bytes {restored}");
            for (source, segments) in copy.indexed.as_ref().unwrap().sources.iter().enumerate() {
                for (number, segment) in segments.iter().take(2 / ratio(source)).enumerate() {
                    let mut data = [0; KEY_BYTES];
                    download_bytes(&segment.index, &mut data)?;
                    assert_eq!(data, [1 + (source * 2 + number) as u8; KEY_BYTES]);
                    let mut values = [0u8; 2];
                    download_bytes(&segment.compressed, &mut values)?;
                    assert_eq!(
                        half::bf16::from_ne_bytes(values).to_f32(),
                        1. + (source * 2 + number) as f32
                    );
                }
            }
            copy.commit(&mut reader)?;
            return Ok(());
        }
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "writer", &[3], length + 2, LAYOUT, true)?;
        session.attention_table(32, &[])?;
        assert_eq!(
            session
                .indexed
                .as_ref()
                .unwrap()
                .sources
                .each_ref()
                .map(Vec::len),
            [1, 1, 1, 1]
        );
        session.advance_device(&tokens[..length - 1]);
        session.attention_table(length, &[])?;
        let indexed = session.indexed.as_mut().unwrap();
        for (source, segments) in indexed.sources.iter_mut().enumerate() {
            for (number, segment) in segments.iter_mut().enumerate() {
                segment.index.upload_bytes(
                    0,
                    &vec![1 + (source * 2 + number) as u8; SEGMENT_ROWS * KEY_BYTES],
                )?;
                let value = half::bf16::from_f32(1. + (source * 2 + number) as f32);
                segment.compressed.upload_bytes(
                    0,
                    bytemuck::cast_slice(&vec![value.to_bits(); SEGMENT_ROWS * WIDTH]),
                )?;
            }
        }
        session.history.pages[1].upload_bytes(
            0,
            bytemuck::cast_slice(&vec![
                half::bf16::from_f32(7.).to_bits();
                PAGE_ROWS * WIDTH * LAYERS
            ]),
        )?;
        session.advance_device(&[3]);
        assert_eq!(session.commit(&mut store)?.published_pages, 2);
        fork(&mut store, "writer", "copy")?;
        fork(&mut store, "writer", "sibling")?;
        let writer = Session::start(&mut store, "writer", &tokens, length + 2, LAYOUT, true)?;
        let sibling = Session::start(&mut store, "sibling", &tokens, length + 2, LAYOUT, true)?;
        assert_ne!(
            writer.history.pages[0].address(),
            sibling.history.pages[0].address()
        );
        let first = &writer.indexed.as_ref().unwrap().sources;
        let second = &sibling.indexed.as_ref().unwrap().sources;
        for (left, right) in first.iter().flatten().zip(second.iter().flatten()) {
            assert_eq!(left.index.address(), right.index.address());
            assert_eq!(left.compressed.address(), right.compressed.address());
        }
        assert_eq!(store.prefix_mappings.len(), 10);
        drop(writer);
        release(&mut store, "writer")?;
        let mut value = [0; KEY_BYTES];
        download_bytes(&second[0][0].index, &mut value)?;
        assert_eq!(value, [1; KEY_BYTES]);
        drop(sibling);
        release(&mut store, "sibling")?;
        assert!(
            store
                .prefix_mappings
                .values()
                .all(|mapping| mapping.strong_count() == 0)
        );
        let child = |live: bool| -> Result<()> {
            let mut command = std::process::Command::new(std::env::current_exe()?);
            command
                .args([
                    "--ignored",
                    "--exact",
                    "storage::session::indexed::tests::sealed_segments_survive_fork_and_owner_exit",
                    "--nocapture",
                ])
                .env("DEEPX_INFER_SEGMENT_READER", directory.path())
                .env("DEEPX_INFER_OWNER_LIVE", live.to_string());
            ensure!(command.status()?.success(), "segment reader failed");
            Ok(())
        };
        child(true)?;
        drop(store);
        child(false)?;
        let mut store = Store::open(directory.path())?;
        release(&mut store, "copy")?;
        assert!(!store.has_children("/prefixes/")?);
        Ok(())
    }
}
