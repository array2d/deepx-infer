use anyhow::{Result, ensure};
use std::{
    ffi::{CStr, c_char, c_int},
    ptr,
};

unsafe extern "C" {
    fn cudaMalloc(address: *mut *mut f32, bytes: usize) -> c_int;
    fn cudaFree(address: *mut f32) -> c_int;
    fn cudaMemcpy(
        destination: *mut f32,
        source: *const f32,
        bytes: usize,
        direction: c_int,
    ) -> c_int;
    fn cudaGetErrorString(status: c_int) -> *const c_char;
    fn project(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: c_int,
        columns: c_int,
    ) -> c_int;
    fn attend64(
        query: *const f32,
        history: *const f32,
        result: *mut f32,
        heads: c_int,
        groups: c_int,
        length: c_int,
    ) -> c_int;
    fn attend128(
        query: *const f32,
        history: *const f32,
        result: *mut f32,
        heads: c_int,
        groups: c_int,
        length: c_int,
    ) -> c_int;
    fn attend256(
        query: *const f32,
        history: *const f32,
        result: *mut f32,
        heads: c_int,
        groups: c_int,
        length: c_int,
    ) -> c_int;
}

fn check(status: c_int) -> Result<()> {
    ensure!(status == 0, "CUDA {:?}", unsafe {
        CStr::from_ptr(cudaGetErrorString(status))
    });
    Ok(())
}

pub struct Device {
    address: *mut f32,
    size: usize,
}

impl Device {
    pub fn new(size: usize) -> Result<Self> {
        let mut address = ptr::null_mut();
        check(unsafe { cudaMalloc(&mut address, size * 4) })?;
        Ok(Self { address, size })
    }

    pub fn upload(&mut self, offset: usize, source: &[f32]) -> Result<()> {
        ensure!(
            offset + source.len() <= self.size,
            "device upload exceeds allocation"
        );
        check(unsafe {
            cudaMemcpy(
                self.address.add(offset),
                source.as_ptr(),
                std::mem::size_of_val(source),
                1,
            )
        })
    }

    fn download(&self, length: usize) -> Result<Vec<f32>> {
        ensure!(length <= self.size, "device download exceeds allocation");
        let mut values = vec![0.0; length];
        check(unsafe { cudaMemcpy(values.as_mut_ptr(), self.address, length * 4, 2) })?;
        Ok(values)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.address);
        }
    }
}

pub struct Matrix {
    data: Device,
    columns: usize,
}

impl Matrix {
    pub fn new(values: &[f32], columns: usize) -> Result<Self> {
        ensure!(
            values.len().is_multiple_of(columns) && values.len() <= i32::MAX as usize,
            "invalid matrix"
        );
        let mut data = Device::new(values.len())?;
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
    input: Device,
    output: Device,
}

impl Workspace {
    pub fn new(maximum: usize) -> Result<Self> {
        Ok(Self {
            input: Device::new(maximum)?,
            output: Device::new(maximum)?,
        })
    }

    pub fn attention(
        &mut self,
        query: &[f32],
        history: &Device,
        length: usize,
        groups: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let heads = query.len() / width;
        ensure!(
            query.len() == heads * width
                && heads.is_multiple_of(groups)
                && query.len() <= self.output.size
                && length > 0
                && length * 2 * groups * width <= history.size,
            "attention shape"
        );
        let kernel = match width {
            64 => attend64,
            128 => attend128,
            256 => attend256,
            _ => anyhow::bail!("unsupported attention width {width}"),
        };
        self.input.upload(0, query)?;
        check(unsafe {
            kernel(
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
        let mut work = Workspace::new(65)?;
        let values: Vec<_> = (0..130).map(|number| number as f32).collect();
        let matrix = Matrix::new(&values, 65)?;
        let result = matrix.apply(&[1.0; 65], &mut work)?;
        assert_eq!(result, [2080.0, 6305.0]);
        Ok(())
    }

    #[test]
    fn grouped_attention_matches_stable_softmax() -> Result<()> {
        for width in [64, 128, 256] {
            let mut work = Workspace::new(4 * width)?;
            let mut history = Device::new(8 * width)?;
            let mut data = vec![0.0; 8 * width];
            for (index, block) in data.chunks_exact_mut(width).enumerate() {
                block.fill([1000.0, -1000.0, 4.0, 7.0, 1001.0, -1001.0, 12.0, 17.0][index]);
            }
            history.upload(0, &data)?;
            let mut query = vec![0.0; width * 4];
            query[0] = (width as f32).sqrt();
            query[width * 2] = (width as f32).sqrt();
            let output = work.attention(&query, &history, 2, 2, width)?;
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
