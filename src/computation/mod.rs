pub mod activation;
mod cuda_memory;
use anyhow::{Context, Result, ensure};
pub use cuda_memory::DeviceBuffer;
use cuda_memory::check;
use std::ffi::c_int;

type Attention =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, c_int) -> c_int;
unsafe extern "C" {
    fn project(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: c_int,
        columns: c_int,
    ) -> c_int;

    fn resolve_attention(width: c_int) -> Option<Attention>;
}

pub fn attention_kernel(width: usize) -> Result<Attention> {
    unsafe { resolve_attention(width.try_into()?) }
        .with_context(|| format!("unsupported attention width {width}"))
}

pub struct Matrix {
    data: DeviceBuffer,
    columns: usize,
}

impl Matrix {
    pub fn new(values: &[f32], columns: usize) -> Result<Self> {
        ensure!(
            values.len().is_multiple_of(columns) && values.len() <= i32::MAX as usize,
            "invalid matrix"
        );
        let mut data = DeviceBuffer::new(values.len())?;
        data.upload(0, values)?;
        Ok(Self { data, columns })
    }

    pub fn apply(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let rows = self.data.size / self.columns;
        ensure!(
            input.len() == self.columns && rows <= work.output.size,
            "projection shape"
        );
        work.input.upload(0, input)?;
        check(unsafe {
            project(
                self.data.address,
                work.input.address,
                work.output.address,
                rows as i32,
                self.columns as i32,
            )
        })?;
        work.output.download(rows)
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
        history: &DeviceBuffer,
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
                && length * 2 * groups * width <= history.size,
            "attention shape"
        );
        self.input.upload(0, query)?;
        check(unsafe {
            (self.kernel)(
                self.input.address,
                history.address,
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
        let matrix = Matrix::new(&values, 65)?;
        let result = matrix.apply(&[1.0; 65], &mut work)?;
        assert_eq!(result, [2080.0, 6305.0]);
        Ok(())
    }

    #[test]
    fn grouped_attention_matches_stable_softmax() -> Result<()> {
        for width in [64, 128, 256] {
            let mut work = Workspace::new(4 * width, width)?;
            let mut history = DeviceBuffer::new(8 * width)?;
            let mut data = vec![0.0; 8 * width];
            for (index, block) in data.chunks_exact_mut(width).enumerate() {
                block.fill([1000.0, -1000.0, 4.0, 7.0, 1001.0, -1001.0, 12.0, 17.0][index]);
            }
            history.upload(0, &data)?;
            let mut query = vec![0.0; width * 4];
            query[0] = (width as f32).sqrt();
            query[width * 2] = (width as f32).sqrt();
            let output = work.attention(&query, &history, 2, 2)?;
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
