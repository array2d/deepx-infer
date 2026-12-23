use super::{
    DeviceHistory, Layout, Restoration, Session, Store,
    shared_prefix::{PageHash, directory},
};
use crate::storage::{DeviceMapping, PagePool};
use anyhow::{Result, ensure};

pub const PAGE_ROWS: usize = 128;

#[derive(Default, serde::Serialize)]
pub struct CacheActivity {
    pub shared_tokens: usize,
    pub device_page_hits: usize,
    pub published_pages: usize,
    pub restored_pages: usize,
    pub restored_bytes: usize,
    pub written_rows: usize,
    pub page_allocation_calls: usize,
}

impl Session {
    pub(super) fn restore_pages(
        store: &mut Store,
        prefix: &str,
        layout: Layout,
        limit: usize,
        position: usize,
        shared: &[PageHash],
    ) -> Result<(
        DeviceHistory,
        CacheActivity,
        [Vec<super::indexed::Segment>; 4],
    )> {
        let mut activity = CacheActivity {
            shared_tokens: shared.len() * PAGE_ROWS,
            ..Default::default()
        };
        let page_bytes = layout.page_bytes(1);
        let resident = layout.resident_rows(limit);
        let capacity = resident.div_ceil(PAGE_ROWS);
        let mut sources = Default::default();
        let (initial, pool, mut pages) = match layout.restoration {
            Restoration::CommonPrefix => {
                let device = crate::storage::cuda_memory::current_device()?;
                let pool = store
                    .page_pools
                    .entry((device, page_bytes))
                    .or_default()
                    .clone();
                (
                    position,
                    Some(pool),
                    Vec::with_capacity(position.div_ceil(PAGE_ROWS)),
                )
            }
            Restoration::Checkpoint { .. } => (resident, None, Vec::with_capacity(capacity)),
            Restoration::Indexed { .. } => (
                0,
                None,
                layout.allocate_window(limit, capacity, &mut sources)?,
            ),
        };
        for start in (0..initial).step_by(PAGE_ROWS) {
            let page = start / PAGE_ROWS;
            let rows = position.min(resident).saturating_sub(start).min(PAGE_ROWS);
            if rows == 0 {
                pages.push(DeviceMapping::allocate_bytes(page_bytes)?);
                continue;
            }
            activity.restored_pages += layout.layers;
            activity.restored_bytes += layout.layers * rows * layout.row_bytes();
            let private = format!("{prefix}/pages/{page}");
            let memory = match shared.get(page) {
                Some(hash) => {
                    let _guard = store.lock("prefixes")?;
                    let path = directory(hash);
                    let key = format!("{path}/device");
                    let (mapping, hit) =
                        store.prefix_device(&key, page_bytes, &layout.page_type(), |store| {
                            let source = match layout.restoration {
                                Restoration::CommonPrefix => format!("{path}/layers"),
                                Restoration::Checkpoint { .. } => private,
                                Restoration::Indexed { .. } => unreachable!(),
                            };
                            load_page(store, &source, layout, rows, pool.as_ref())
                        })?;
                    activity.device_page_hits += usize::from(hit);
                    mapping
                }
                None => load_page(store, &private, layout, rows, pool.as_ref())?,
            };
            pages.push(memory);
        }
        Ok((
            DeviceHistory::with_capacity(
                pages,
                layout.layers,
                layout.row_bytes(),
                layout.address_table(capacity),
                pool,
                shared.len(),
            )?,
            activity,
            sources,
        ))
    }

    pub(crate) fn advance_device(&mut self, tokens: &[u32]) {
        self.device_start.get_or_insert(self.tokens.len());
        self.tokens.extend_from_slice(tokens);
    }

    pub(super) fn flush_device_rows(&mut self, store: &mut Store, end: usize) -> Result<()> {
        let Some(mut start) = self.device_start else {
            return Ok(());
        };
        let layers = self.history.layers;
        while start < end {
            let page = start / PAGE_ROWS;
            let offset = start % PAGE_ROWS;
            let count = (end - start).min(PAGE_ROWS - offset);
            let key = format!("{}/pages/{page}/values", self.lock.cache);
            let destination = self.layout.page(store, &key, offset == 0)?;
            crate::storage::cuda_memory::download_page_rows(
                &self.history.pages[page],
                self.layout.row_bytes(),
                offset,
                count,
                layers,
                destination,
            )?;
            self.activity.page_allocation_calls += usize::from(offset == 0);
            self.activity.written_rows += count * layers;
            start += count;
        }
        self.device_start = (start < self.position()).then_some(start);
        Ok(())
    }

    pub fn append(&mut self, store: &mut Store, layer: usize, row: &[f32]) -> Result<()> {
        ensure!(
            row.len() == self.layout.stride && self.speculative_start == usize::MAX,
            "expected committed cache row"
        );
        let position = self.position();
        if position < self.resident {
            self.history.upload(layer, position, row)?;
        }
        let key = format!("{}/pages/{}/values", self.lock.cache, position / PAGE_ROWS);
        let allocated = position.is_multiple_of(PAGE_ROWS) && layer == 0;
        let page = self.layout.page(store, &key, allocated)?;
        let start = (layer * PAGE_ROWS + position % PAGE_ROWS) * row.len();
        bytemuck::cast_slice_mut::<_, f32>(page)[start..start + row.len()].copy_from_slice(row);
        self.activity.written_rows += 1;
        self.activity.page_allocation_calls += usize::from(allocated);
        Ok(())
    }

    pub fn write_index(
        &self,
        store: &mut Store,
        layer: usize,
        block: usize,
        key: &[f32],
    ) -> Result<()> {
        let path = format!("{}/index/{layer}/{}", self.lock.cache, block / PAGE_ROWS);
        write_rows(store, &path, block, key.len(), key)?;
        Ok(())
    }

    pub fn index_page<'a>(
        &self,
        store: &'a mut Store,
        layer: usize,
        page: usize,
    ) -> Result<&'a [f32]> {
        store.array(&format!("{}/index/{layer}/{page}", self.lock.cache))
    }

    pub fn gather(
        &mut self,
        store: &mut Store,
        layer: usize,
        blocks: impl Iterator<Item = usize>,
        block_rows: usize,
    ) -> Result<usize> {
        assert!(PAGE_ROWS.is_multiple_of(block_rows));
        let mut selected = Vec::with_capacity(self.resident * self.layout.stride);
        for block in blocks {
            let position = block * block_rows;
            let page = store.read(&format!(
                "{}/pages/{}/values",
                self.lock.cache,
                position / PAGE_ROWS
            ))?;
            let offset = (layer * PAGE_ROWS + position % PAGE_ROWS) * self.layout.stride;
            let count = (self.position() + 1 - position).min(block_rows) * self.layout.stride;
            selected
                .extend_from_slice(&bytemuck::cast_slice::<_, f32>(page)[offset..offset + count]);
        }
        for (page, data) in selected.chunks(PAGE_ROWS * self.layout.stride).enumerate() {
            self.history.upload(layer, page * PAGE_ROWS, data)?;
        }
        Ok(selected.len() / self.layout.stride)
    }
}

fn load_page(
    store: &mut Store,
    path: &str,
    layout: Layout,
    rows: usize,
    pool: Option<&PagePool>,
) -> Result<DeviceMapping> {
    let key = format!("{path}/values");
    ensure!(
        store.langtype(&key)? == layout.page_type(),
        "invalid cache page {key}"
    );
    let bytes = store.read(&key)?;
    let mut mapping = DeviceMapping::cache_page(pool, layout.page_bytes(1))?;
    ensure!(bytes.len() == mapping.bytes(), "cache page size");
    mapping.upload_page_rows(bytes, layout.row_bytes(), 0, rows, layout.layers)?;
    Ok(mapping)
}

impl Layout {
    fn page<'a>(self, store: &'a mut Store, key: &str, allocate: bool) -> Result<&'a mut [u8]> {
        let length = self.page_bytes(1);
        if allocate {
            store.allocate_typed(key, length, &self.page_type())
        } else {
            store.existing_mut(key, length)
        }
    }
}

fn write_rows(
    store: &mut Store,
    key: &str,
    position: usize,
    stride: usize,
    rows: &[f32],
) -> Result<bool> {
    let offset = position % PAGE_ROWS;
    let size = stride * 4;
    let page = if offset == 0 {
        store.allocate_typed(
            key,
            PAGE_ROWS * size,
            &format!("[{PAGE_ROWS},{stride}]float32"),
        )?
    } else {
        store.existing_mut(key, PAGE_ROWS * size)?
    };
    let bytes = bytemuck::cast_slice(rows);
    page[offset * size..offset * size + bytes.len()].copy_from_slice(bytes);
    Ok(offset == 0)
}
