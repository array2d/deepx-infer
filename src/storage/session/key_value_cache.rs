use super::{DeviceBuffer, Session, Store};
use anyhow::{Result, ensure};

pub const PAGE_ROWS: usize = 128;

#[derive(Default, serde::Serialize)]
pub struct CacheActivity {
    pub restored_pages: usize,
    pub restored_bytes: usize,
    pub written_rows: usize,
    pub page_allocation_calls: usize,
}

impl Session {
    pub(super) fn restore_pages(
        store: &mut Store,
        prefix: &str,
        layers: usize,
        stride: usize,
        resident: usize,
        position: usize,
    ) -> Result<(Vec<DeviceBuffer>, CacheActivity)> {
        let mut activity = CacheActivity::default();
        let mut history = Vec::with_capacity(layers);
        let restored = position.min(resident);
        for layer in 0..layers {
            let mut memory = DeviceBuffer::new(resident * stride)?;
            for start in (0..restored).step_by(PAGE_ROWS) {
                let bytes = store.read(&format!("{prefix}/pages/{}/{layer}", start / PAGE_ROWS))?;
                ensure!(bytes.len() == PAGE_ROWS * stride * 4, "invalid cache page");
                let length = (restored - start).min(PAGE_ROWS) * stride * 4;
                memory.upload(start * stride, bytemuck::cast_slice(&bytes[..length]))?;
                activity.restored_pages += 1;
                activity.restored_bytes += length;
            }
            history.push(memory);
        }
        Ok((history, activity))
    }

    pub fn append(&mut self, store: &mut Store, layer: usize, row: &[f32]) -> Result<()> {
        let position = self.position();
        ensure!(row.len() == self.stride, "cache row shape");
        let key = format!("{}/pages/{}/{layer}", self.lock.cache, position / PAGE_ROWS);
        let (stored, allocated) = write_row(store, &key, position, row)?;
        self.activity.written_rows += 1;
        self.activity.page_allocation_calls += usize::from(allocated);
        if position < self.resident {
            self.history[layer].upload(position * self.stride, stored)?;
        }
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
        self.history[layer].upload(0, &selected)?;
        Ok(selected.len() / self.stride)
    }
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
