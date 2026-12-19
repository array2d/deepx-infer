use super::Store;
use crate::storage::cuda_memory::{current_device, initialize, select, synchronize, upload};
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
    fn share_device_mapping(
        address: *const f32,
        bytes: usize,
        peers: *const i32,
        count: i32,
    ) -> i32;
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

pub struct DeviceMapping(NonNull<Mapping>, i32);

impl DeviceMapping {
    pub fn allocate(elements: usize) -> Result<Self> {
        Self::allocate_bytes(elements * 4)
    }

    pub fn allocate_bytes(bytes: usize) -> Result<Self> {
        let device = initialize()?;
        let mut mapping = ptr::null_mut();
        let status = unsafe { kvspaceDeviceAllocate(bytes as u64, &mut mapping) };
        ensure!(
            status == 0,
            "allocate {bytes} device bytes returned {status}"
        );
        Ok(Self(NonNull::new(mapping).unwrap(), device))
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

    pub(crate) fn share(&self, peers: &[i32]) -> Result<()> {
        if peers.is_empty() {
            return Ok(());
        }
        assert!(peers.len() <= 8);
        synchronize()?;
        let status = unsafe {
            share_device_mapping(
                self.address(),
                self.bytes(),
                peers.as_ptr(),
                peers.len().try_into()?,
            )
        };
        ensure!(
            status == 0,
            "map device memory on {peers:?} returned {status}"
        );
        Ok(())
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
        self.publish_attributes(store, key, &[])
    }

    pub(crate) fn publish_typed(&self, store: &Store, key: &str, langtype: &str) -> Result<()> {
        self.publish_attributes(store, key, &super::kvspace::langtype_attribute(langtype)?)
    }

    fn publish_attributes(&self, store: &Store, key: &str, attributes: &[u8]) -> Result<()> {
        let name = CString::new(key)?;
        let status = unsafe {
            kvspaceDevicePublish(
                store.handle.as_ptr(),
                name.as_ptr(),
                self.0.as_ptr(),
                attributes.as_ptr().cast(),
                attributes.len().try_into()?,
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
        let previous = current_device().expect("current CUDA device");
        select(self.1).expect("select mapping device");
        let status = unsafe { kvspaceDeviceClose(self.0.as_ptr()) };
        select(previous).expect("restore CUDA device");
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
        let device = initialize()?;
        let name = CString::new(key)?;
        let mut mapping = ptr::null_mut();
        let status =
            unsafe { kvspaceDeviceOpen(self.handle.as_ptr(), name.as_ptr(), &mut mapping) };
        match status {
            0 => {
                let mapping = DeviceMapping(NonNull::new(mapping).unwrap(), device);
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
