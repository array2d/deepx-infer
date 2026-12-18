use super::{
    DeviceHistory, Layout, Restoration, Session, Store,
    shared_prefix::{PageHash, directory},
};
use crate::storage::DeviceMapping;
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
        resident: usize,
        position: usize,
        shared: &[PageHash],
    ) -> Result<(DeviceHistory, CacheActivity)> {
        let mut activity = CacheActivity {
            shared_tokens: shared.len() * PAGE_ROWS,
            ..Default::default()
        };
        let stride = layout.stride;
        let elements = PAGE_ROWS * stride * layout.layers;
        let mut pages = Vec::with_capacity(resident.div_ceil(PAGE_ROWS));
        for start in (0..resident).step_by(PAGE_ROWS) {
            let page = start / PAGE_ROWS;
            let rows = position.min(resident).saturating_sub(start).min(PAGE_ROWS);
            if rows == 0 {
                pages.push(DeviceMapping::allocate(elements)?);
                continue;
            }
            activity.restored_pages += layout.layers;
            activity.restored_bytes += layout.layers * rows * stride * 4;
            let private = format!("{prefix}/pages/{page}");
            let memory = match shared.get(page) {
                Some(hash) => {
                    let _guard = store.lock("prefixes")?;
                    let path = directory(hash);
                    let key = format!("{path}/device");
                    match store.open_device(&key, elements)? {
                        Some(mapping) => {
                            activity.device_page_hits += 1;
                            mapping
                        }
                        None => {
                            let source = match layout.restoration {
                                Restoration::CommonPrefix => format!("{path}/layers"),
                                Restoration::Checkpoint { .. } => private,
                            };
                            let mapping = load_page(store, &source, layout, rows)?;
                            mapping.publish(store, &key)?;
                            mapping
                        }
                    }
                }
                None => load_page(store, &private, layout, rows)?,
            };
            pages.push(memory);
        }
        Ok((DeviceHistory::new(pages, layout.layers, stride)?, activity))
    }

    pub fn append(&mut self, store: &mut Store, layer: usize, row: &[f32]) -> Result<()> {
        self.append_at(store, layer, self.position(), row)
    }

    pub(crate) fn append_at(
        &mut self,
        store: &mut Store,
        layer: usize,
        position: usize,
        row: &[f32],
    ) -> Result<()> {
        ensure!(
            row.len() == self.stride && position >= self.position(),
            "cache row shape or position"
        );
        if position < self.resident {
            self.history.upload(layer, position, row)?;
        }
        if position >= self.speculative_start {
            self.pending_rows.push(super::PendingRow {
                position,
                layer,
                values: row.to_vec(),
            });
            return Ok(());
        }
        self.persist_row(store, layer, position, row)
    }

    pub(super) fn persist_row(
        &mut self,
        store: &mut Store,
        layer: usize,
        position: usize,
        row: &[f32],
    ) -> Result<()> {
        let key = format!("{}/pages/{}/{layer}", self.lock.cache, position / PAGE_ROWS);
        let (_, allocated) = write_row(store, &key, position, row)?;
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
        write_row(store, &path, block, key)?;
        Ok(())
    }

    pub fn index_page<'a>(
        &self,
        store: &'a mut Store,
        layer: usize,
        page: usize,
    ) -> Result<&'a [f32]> {
        Ok(bytemuck::cast_slice(store.read(&format!(
            "{}/index/{layer}/{page}",
            self.lock.cache
        ))?))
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
            let page = store.read(&format!(
                "{}/pages/{}/{layer}",
                self.lock.cache,
                position / PAGE_ROWS
            ))?;
            let offset = position % PAGE_ROWS * self.stride;
            let count = (self.position() + 1 - position).min(block_rows) * self.stride;
            selected
                .extend_from_slice(&bytemuck::cast_slice::<_, f32>(page)[offset..offset + count]);
        }
        for (page, data) in selected.chunks(PAGE_ROWS * self.stride).enumerate() {
            self.history.upload(layer, page * PAGE_ROWS, data)?;
        }
        Ok(selected.len() / self.stride)
    }
}

fn load_page(store: &mut Store, path: &str, layout: Layout, rows: usize) -> Result<DeviceMapping> {
    let layer_size = PAGE_ROWS * layout.stride;
    let mut mapping = DeviceMapping::allocate(layer_size * layout.layers)?;
    for layer in 0..layout.layers {
        let bytes = store.read(&format!("{path}/{layer}"))?;
        ensure!(bytes.len() == layer_size * 4, "invalid cache page");
        mapping.upload(
            layer * layer_size,
            bytemuck::cast_slice(&bytes[..rows * layout.stride * 4]),
        )?;
    }
    Ok(mapping)
}

fn write_row<'a>(
    store: &'a mut Store,
    key: &str,
    position: usize,
    row: &[f32],
) -> Result<(&'a [f32], bool)> {
    let offset = position % PAGE_ROWS;
    let size = std::mem::size_of_val(row);
    let allocated = offset == 0;
    let page = if allocated {
        store.allocate(key, PAGE_ROWS * size)?
    } else {
        store.existing_mut(key, PAGE_ROWS * size)?
    };
    let stored = &mut page[offset * size..(offset + 1) * size];
    stored.copy_from_slice(bytemuck::cast_slice(row));
    Ok((bytemuck::cast_slice(stored), allocated))
}
