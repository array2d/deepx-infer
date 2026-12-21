use crate::{
    nn::Workspace,
    storage::{
        DeviceMapping, PagePool,
        cuda_graph::Stream,
        cuda_memory::{DeviceBuffer, check},
        session::PAGE_ROWS,
    },
};
use anyhow::{Context, Result, ensure};
use std::ffi::{c_int, c_void};

pub(crate) trait Activation {
    const HALF: i32;
}

impl Activation for f32 {
    const HALF: i32 = 0;
}

impl Activation for half::f16 {
    const HALF: i32 = 1;
}

pub(crate) type Attention = unsafe extern "C" fn(
    *const c_void,
    *const u64,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    Stream,
) -> c_int;
use crate::rwkernel::resolve_paged_attention;

pub(crate) fn attention_kernel<T: Activation>(width: usize) -> Result<Attention> {
    unsafe { resolve_paged_attention(width.try_into()?, PAGE_ROWS.try_into()?, T::HALF) }
        .with_context(|| format!("unsupported attention width {width}"))
}

pub(crate) enum HistoryTable {
    Pages(usize),
    Indexed(usize),
}

impl HistoryTable {
    pub(crate) fn slots(&self) -> usize {
        match *self {
            Self::Pages(count) | Self::Indexed(count) => count,
        }
    }
}

pub struct DeviceHistory {
    pool: Option<PagePool>,
    sealed: usize,
    pub pages: Vec<DeviceMapping>,
    readers: std::cell::OnceCell<Vec<i32>>,
    pub(crate) addresses: DeviceBuffer<u64>,
    page_capacity: usize,
    pub(crate) layers: usize,
    row_bytes: usize,
}

impl DeviceHistory {
    pub fn new(pages: Vec<DeviceMapping>, layers: usize, row_bytes: usize) -> Result<Self> {
        let capacity = pages.len();
        Self::with_capacity(
            pages,
            layers,
            row_bytes,
            HistoryTable::Pages(capacity),
            None,
            0,
        )
    }

    pub(crate) fn with_capacity(
        pages: Vec<DeviceMapping>,
        layers: usize,
        row_bytes: usize,
        table: HistoryTable,
        pool: Option<PagePool>,
        sealed: usize,
    ) -> Result<Self> {
        let mut addresses = DeviceBuffer::new(table.slots())?;
        let page_capacity = match table {
            HistoryTable::Pages(count) => {
                if !pages.is_empty() {
                    let pointers: Vec<_> = pages.iter().map(|page| page.address() as u64).collect();
                    addresses.upload(0, &pointers)?;
                }
                count
            }
            HistoryTable::Indexed(_) => pages.len(),
        };
        Ok(Self {
            pool,
            sealed,
            pages,
            readers: std::cell::OnceCell::new(),
            addresses,
            page_capacity,
            layers,
            row_bytes,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.page_capacity
    }

    pub(crate) fn seal(&mut self, pages: usize) {
        self.sealed = pages;
    }

    pub(crate) fn grow(&mut self, end: usize) -> Result<()> {
        let count = end.div_ceil(PAGE_ROWS);
        ensure!(count <= self.capacity(), "cache page budget exceeded");
        while self.pages.len() < count {
            let page = DeviceMapping::cache_page(
                self.pool.as_ref(),
                self.layers * self.row_bytes * PAGE_ROWS,
            )?;
            if let Some(peers) = self.readers.get() {
                page.share(peers)?;
            }
            self.addresses
                .upload(self.pages.len(), &[page.address() as u64])?;
            self.pages.push(page);
        }
        Ok(())
    }

    pub(crate) fn share(&self, peers: &[i32]) -> Result<()> {
        if let Some(readers) = self.readers.get() {
            assert_eq!(readers, peers);
            return Ok(());
        }
        for page in &self.pages {
            page.share(peers)?;
        }
        self.readers.set(peers.to_vec()).unwrap();
        Ok(())
    }

    pub(crate) fn table(&self) -> u64 {
        self.addresses.address as u64
    }

    pub fn upload(&mut self, layer: usize, position: usize, data: &[f32]) -> Result<()> {
        ensure!(
            position / PAGE_ROWS >= self.sealed,
            "shared prefix is immutable"
        );
        self.grow(position + 1)?;
        let offset = (layer * PAGE_ROWS + position % PAGE_ROWS) * self.row_bytes;
        self.pages[position / PAGE_ROWS].upload_bytes(offset, bytemuck::cast_slice(data))
    }
}

impl Drop for DeviceHistory {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.borrow_mut().extend(self.pages.drain(self.sealed..));
        }
    }
}

pub struct MultiheadAttention {
    width: usize,
    kernel: Attention,
}

impl MultiheadAttention {
    pub fn new(width: usize) -> Result<Self> {
        Ok(Self {
            width,
            kernel: attention_kernel::<f32>(width)?,
        })
    }

    pub fn forward(
        &self,
        work: &mut Workspace,
        query: &[f32],
        history: &DeviceHistory,
        layer: usize,
        length: usize,
        groups: usize,
    ) -> Result<Vec<f32>> {
        let width = self.width;
        let heads = query.len() / width;
        ensure!(
            query.len() == heads * width
                && heads.is_multiple_of(groups)
                && query.len() <= work.output.size
                && layer < history.layers
                && length > 0
                && 2 * groups * width * size_of::<f32>() == history.row_bytes
                && length <= history.pages.len() * PAGE_ROWS,
            "attention shape"
        );
        work.input.upload(0, query)?;
        work.record
            .upload(0, &[history.table(), (length - 1) as u64, 0])?;
        check(unsafe {
            (self.kernel)(
                work.input.address.cast(),
                work.record.address,
                work.output.address.cast(),
                heads.try_into()?,
                groups.try_into()?,
                layer.try_into()?,
                1,
                std::ptr::null_mut(),
            )
        })?;
        work.output.download(query.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_attention_matches_stable_softmax() -> Result<()> {
        for width in [64, 128, 256] {
            let mut work = Workspace::new(4 * width)?;
            let mut history = DeviceHistory::new(
                vec![DeviceMapping::allocate(PAGE_ROWS * 4 * width)?],
                1,
                4 * width * size_of::<f32>(),
            )?;
            let mut data = vec![0.0; 8 * width];
            for (index, block) in data.chunks_exact_mut(width).enumerate() {
                block.fill([1000.0, -1000.0, 4.0, 7.0, 1001.0, -1001.0, 12.0, 17.0][index]);
            }
            history.upload(0, 0, &data)?;
            let mut query = vec![0.0; width * 4];
            query[0] = (width as f32).sqrt();
            query[width * 2] = (width as f32).sqrt();
            let output =
                MultiheadAttention::new(width)?.forward(&mut work, &query, &history, 0, 2, 2)?;
            let score = |key: f32| query[0] * key * (1.0_f64 / (width as f64).sqrt()) as f32;
            let factor = 1.0 / (1.0 + (score(1000.0) - score(1001.0)).exp());
            for (head, expected) in output.chunks_exact(width).zip([
                4.0 + 8.0 * factor,
                8.0,
                17.0 - 10.0 * factor,
                12.0,
            ]) {
                assert!(
                    head.iter().all(|value| (value - expected).abs() < 1e-4),
                    "width {width} expected {expected} got {}",
                    head[0]
                );
            }
        }
        Ok(())
    }
}
