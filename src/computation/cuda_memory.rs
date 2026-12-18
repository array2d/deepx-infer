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
}
pub(super) fn check(status: c_int) -> Result<()> {
    ensure!(status == 0, "CUDA {:?}", unsafe {
        CStr::from_ptr(cudaGetErrorString(status))
    });
    Ok(())
}

pub struct DeviceBuffer {
    pub(super) address: *mut f32,
    pub(super) size: usize,
}

impl DeviceBuffer {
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

    pub(super) fn download(&self, length: usize) -> Result<Vec<f32>> {
        ensure!(length <= self.size, "device download exceeds allocation");
        let mut values = vec![0.0; length];
        check(unsafe { cudaMemcpy(values.as_mut_ptr(), self.address, length * 4, 2) })?;
        Ok(values)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.address);
        }
    }
}
