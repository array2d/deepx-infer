pub mod activation;
pub(crate) mod cuda_memory;
pub mod experts;
use crate::storage::{DeviceMapping, session::PAGE_ROWS};
use anyhow::{Context, Result, ensure};
use cuda_memory::DeviceBuffer;
use cuda_memory::check;
use std::ffi::c_int;
use std::rc::Rc;

type Attention =
    unsafe extern "C" fn(*const f32, *const u64, *mut f32, c_int, c_int, c_int) -> c_int;
unsafe extern "C" {
    fn project(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: c_int,
        columns: c_int,
    ) -> c_int;

    fn resolve_paged_attention(width: c_int, page_rows: c_int) -> Option<Attention>;
}

pub fn attention_kernel(width: usize) -> Result<Attention> {
    unsafe { resolve_paged_attention(width.try_into()?, PAGE_ROWS.try_into()?) }
        .with_context(|| format!("unsupported attention width {width}"))
}

pub struct Matrix {
    data: Rc<DeviceMapping>,
    offset: usize,
    columns: usize,
    rows: usize,
}

impl Matrix {
    pub fn view(
        data: Rc<DeviceMapping>,
        offset: usize,
        columns: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            columns > 0
                && rows > 0
                && columns * rows <= i32::MAX as usize
                && offset + columns * rows <= data.elements(),
            "invalid matrix"
        );
        Ok(Self {
            data,
            offset,
            columns,
            rows,
        })
    }

    pub fn apply(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let rows = self.rows;
        ensure!(
            input.len() == self.columns && rows <= work.output.size,
            "projection shape"
        );
        work.input.upload(0, input)?;
        check(unsafe {
            project(
                self.data.address().wrapping_add(self.offset),
                work.input.address,
                work.output.address,
                rows as i32,
                self.columns as i32,
            )
        })?;
        work.output.download(rows)
    }
}

pub struct DeviceHistory {
    pub pages: Vec<DeviceMapping>,
    addresses: Vec<DeviceBuffer<u64>>,
    stride: usize,
}

impl DeviceHistory {
    pub fn new(pages: Vec<DeviceMapping>, layers: usize, stride: usize) -> Result<Self> {
        let mut addresses = Vec::with_capacity(layers);
        for layer in 0..layers {
            let pointers: Vec<u64> = pages
                .iter()
                .map(|page| page.address().wrapping_add(layer * PAGE_ROWS * stride) as u64)
                .collect();
            let mut table = DeviceBuffer::new(pointers.len())?;
            table.upload(0, &pointers)?;
            addresses.push(table);
        }
        Ok(Self {
            pages,
            addresses,
            stride,
        })
    }

    pub fn upload(&mut self, layer: usize, position: usize, data: &[f32]) -> Result<()> {
        let offset = (layer * PAGE_ROWS + position % PAGE_ROWS) * self.stride;
        self.pages[position / PAGE_ROWS].upload(offset, data)
    }
}

pub struct Workspace {
    width: usize,
    kernel: Attention,
    input: DeviceBuffer,
    output: DeviceBuffer,
}

impl Workspace {
    pub fn new(maximum: usize, width: usize) -> Result<Self> {
        Ok(Self {
            width,
            kernel: attention_kernel(width)?,
            input: DeviceBuffer::new(maximum)?,
            output: DeviceBuffer::new(maximum)?,
        })
    }

    pub fn attention(
        &mut self,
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
                && query.len() <= self.output.size
                && length > 0
                && 2 * groups * width == history.stride
                && length <= history.pages.len() * PAGE_ROWS,
            "attention shape"
        );
        self.input.upload(0, query)?;
        check(unsafe {
            (self.kernel)(
                self.input.address,
                history.addresses[layer].address,
                self.output.address,
                heads.try_into()?,
                groups.try_into()?,
                length.try_into()?,
            )
        })?;
        self.output.download(query.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_preserves_partial_warp() -> Result<()> {
        let mut work = Workspace::new(65, 64)?;
        let values: Vec<_> = (0..130).map(|number| number as f32).collect();
        let mut data = DeviceMapping::allocate(values.len())?;
        data.upload(0, &values)?;
        let matrix = Matrix::view(Rc::new(data), 0, 65, 2)?;
        let result = matrix.apply(&[1.0; 65], &mut work)?;
        assert_eq!(result, [2080.0, 6305.0]);
        Ok(())
    }

    #[test]
    fn grouped_attention_matches_stable_softmax() -> Result<()> {
        for width in [64, 128, 256] {
            let mut work = Workspace::new(4 * width, width)?;
            let mut history = DeviceHistory::new(
                vec![DeviceMapping::allocate(PAGE_ROWS * 4 * width)?],
                1,
                4 * width,
            )?;
            let mut data = vec![0.0; 8 * width];
            for (index, block) in data.chunks_exact_mut(width).enumerate() {
                block.fill([1000.0, -1000.0, 4.0, 7.0, 1001.0, -1001.0, 12.0, 17.0][index]);
            }
            history.upload(0, 0, &data)?;
            let mut query = vec![0.0; width * 4];
            query[0] = (width as f32).sqrt();
            query[width * 2] = (width as f32).sqrt();
            let output = work.attention(&query, &history, 0, 2, 2)?;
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
