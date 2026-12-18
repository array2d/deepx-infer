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

pub(crate) fn initialize() -> Result<()> {
    check(unsafe { cudaFree(ptr::null_mut()) })
}

pub(crate) unsafe fn upload<T>(destination: *mut T, source: &[T]) -> Result<()> {
    check(unsafe {
        cudaMemcpy(
            destination.cast(),
            source.as_ptr().cast(),
            std::mem::size_of_val(source),
            1,
        )
    })
}

pub struct DeviceBuffer<T = f32> {
    pub(super) address: *mut T,
    pub(super) size: usize,
}

impl<T> DeviceBuffer<T> {
    pub fn new(size: usize) -> Result<Self> {
        let mut address = ptr::null_mut();
        check(unsafe { cudaMalloc(&mut address, size * size_of::<T>()) })?;
        Ok(Self {
            address: address.cast(),
            size,
        })
    }

    pub fn upload(&mut self, offset: usize, source: &[T]) -> Result<()> {
        ensure!(
            offset + source.len() <= self.size,
            "device upload exceeds allocation"
        );
        unsafe { upload(self.address.wrapping_add(offset), source) }
    }
}

impl DeviceBuffer {
    pub(super) fn download(&self, length: usize) -> Result<Vec<f32>> {
        ensure!(length <= self.size, "device download exceeds allocation");
        let mut values = vec![0.0; length];
        check(unsafe { cudaMemcpy(values.as_mut_ptr(), self.address, length * 4, 2) })?;
        Ok(values)
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.address.cast());
        }
    }
}
