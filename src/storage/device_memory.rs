use super::Store;
use crate::storage::cuda_memory::{initialize, upload};
use anyhow::{Result, ensure};
use std::{
    ffi::{CString, c_char, c_int, c_void},
    ptr::{self, NonNull},
};

#[repr(C)]
struct Mapping {
    address: *mut f32,
    length: u64,
}

unsafe extern "C" {
    fn kvspaceDeviceAllocate(length: u64, mapping: *mut *mut Mapping) -> c_int;
    fn kvspaceDevicePublish(
        store: *mut c_void,
        key: *const c_char,
        mapping: *const Mapping,
        attributes: *const c_void,
        attributes_length: u16,
    ) -> c_int;
    fn kvspaceDeviceOpen(
        store: *mut c_void,
        key: *const c_char,
        mapping: *mut *mut Mapping,
    ) -> c_int;
    fn kvspaceDeviceClose(mapping: *mut Mapping) -> c_int;
}

pub struct DeviceMapping(NonNull<Mapping>);

impl DeviceMapping {
    pub fn allocate(elements: usize) -> Result<Self> {
        Self::allocate_bytes(elements * 4)
    }

    pub fn allocate_bytes(bytes: usize) -> Result<Self> {
        initialize()?;
        let mut mapping = ptr::null_mut();
        let status = unsafe { kvspaceDeviceAllocate(bytes as u64, &mut mapping) };
        ensure!(
            status == 0,
            "allocate {bytes} device bytes returned {status}"
        );
        Ok(Self(NonNull::new(mapping).unwrap()))
    }

    pub fn address(&self) -> *mut f32 {
        unsafe { self.0.as_ref().address }
    }

    pub fn elements(&self) -> usize {
        self.bytes() / 4
    }

    pub fn bytes(&self) -> usize {
        unsafe { self.0.as_ref().length as usize }
    }

    pub fn upload(&mut self, offset: usize, values: &[f32]) -> Result<()> {
        self.upload_bytes(offset * 4, bytemuck::cast_slice(values))
    }

    pub fn upload_bytes(&mut self, offset: usize, values: &[u8]) -> Result<()> {
        ensure!(
            offset + values.len() <= self.bytes(),
            "device mapping bounds"
        );
        unsafe { upload(self.address().cast::<u8>().wrapping_add(offset), values) }
    }

    pub fn publish(&self, store: &Store, key: &str) -> Result<()> {
        let name = CString::new(key)?;
        let status = unsafe {
            kvspaceDevicePublish(
                store.handle.as_ptr(),
                name.as_ptr(),
                self.0.as_ptr(),
                ptr::null(),
                0,
            )
        };
        ensure!(
            status == 0,
            "publish device mapping {key} returned {status}"
        );
        Ok(())
    }
}

impl Drop for DeviceMapping {
    fn drop(&mut self) {
        let status = unsafe { kvspaceDeviceClose(self.0.as_ptr()) };
        if status != 0 {
            eprintln!("close device mapping returned {status}");
        }
    }
}

impl Store {
    pub fn open_device(&mut self, key: &str, elements: usize) -> Result<Option<DeviceMapping>> {
        self.open_device_bytes(key, elements * 4)
    }

    pub fn open_device_bytes(&mut self, key: &str, bytes: usize) -> Result<Option<DeviceMapping>> {
        initialize()?;
        let name = CString::new(key)?;
        let mut mapping = ptr::null_mut();
        let status =
            unsafe { kvspaceDeviceOpen(self.handle.as_ptr(), name.as_ptr(), &mut mapping) };
        match status {
            0 => {
                let mapping = DeviceMapping(NonNull::new(mapping).unwrap());
                ensure!(
                    unsafe { mapping.0.as_ref().length } == bytes as u64,
                    "invalid device length for {key}"
                );
                Ok(Some(mapping))
            }
            -2 => Ok(None),
            -116 => {
                if self.contains(key)? {
                    self.invalidate(key)?;
                }
                Ok(None)
            }
            _ => anyhow::bail!("open device mapping {key} returned {status}"),
        }
    }
}
