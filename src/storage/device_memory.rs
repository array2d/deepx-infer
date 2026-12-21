use super::Store;
use crate::storage::cuda_memory::{current_device, initialize, select, synchronize, upload};
use anyhow::{Result, ensure};
use std::{
    cell::OnceCell,
    ffi::{CString, c_char, c_int, c_void},
    ptr::{self, NonNull},
    rc::{Rc, Weak},
};

#[repr(C)]
struct Mapping {
    address: *mut f32,
    length: u64,
}

use crate::rwkernel::share_device_mapping;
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

pub(super) struct DeviceAllocation {
    handle: NonNull<Mapping>,
    device: i32,
    access: OnceCell<(Vec<i32>, i32)>,
}

pub struct DeviceMapping(Rc<DeviceAllocation>);

pub(crate) type PagePool = Rc<std::cell::RefCell<Vec<DeviceMapping>>>;

impl DeviceMapping {
    fn new(mapping: *mut Mapping, device: i32) -> Self {
        Self(Rc::new(DeviceAllocation {
            handle: NonNull::new(mapping).unwrap(),
            device,
            access: OnceCell::new(),
        }))
    }

    pub(crate) fn cache_page(pool: Option<&PagePool>, bytes: usize) -> Result<Self> {
        match pool.and_then(|pool| pool.borrow_mut().pop()) {
            Some(mapping) => Ok(mapping),
            None => Self::allocate_bytes(bytes),
        }
    }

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
        Ok(Self::new(mapping, device))
    }

    pub fn address(&self) -> *mut f32 {
        unsafe { self.0.handle.as_ref().address }
    }

    pub fn elements(&self) -> usize {
        self.bytes() / 4
    }

    #[cfg(test)]
    pub(super) fn device(&self) -> i32 {
        self.0.device
    }

    pub fn bytes(&self) -> usize {
        unsafe { self.0.handle.as_ref().length as usize }
    }

    pub(crate) fn share(&self, peers: &[i32]) -> Result<()> {
        self.grant_access(peers, -1)
    }

    pub(super) fn grant_access(&self, peers: &[i32], writer: i32) -> Result<()> {
        if peers.is_empty() {
            return Ok(());
        }
        if let Some((readers, active_writer)) = self.0.access.get() {
            assert_eq!(*active_writer, writer);
            assert_eq!(readers, peers);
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
                writer,
            )
        };
        ensure!(
            status == 0,
            "map device memory on {peers:?} returned {status}"
        );
        self.0.access.set((peers.to_vec(), writer)).unwrap();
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
        Rc::get_mut(&mut self.0).expect("sealed prefix is immutable");
        unsafe { upload(self.address().cast::<u8>().wrapping_add(offset), values) }
    }

    pub(super) fn upload_page_rows(
        &mut self,
        source: &[u8],
        row_bytes: usize,
        start: usize,
        rows: usize,
        layers: usize,
    ) -> Result<()> {
        let pitch = self.bytes() / layers;
        ensure!(
            (start + rows) * row_bytes <= pitch,
            "cache upload exceeds page"
        );
        Rc::get_mut(&mut self.0).expect("sealed prefix is immutable");
        unsafe {
            super::cuda_memory::upload_layers(
                self.address().cast::<u8>().add(start * row_bytes),
                pitch,
                source,
                row_bytes * rows,
                layers,
            )
        }
    }

    pub(crate) fn publish_typed(&self, store: &Store, key: &str, langtype: &str) -> Result<()> {
        let attributes = super::kvspace::langtype_attribute(langtype, self.bytes())?;
        let name = CString::new(key)?;
        let status = unsafe {
            kvspaceDevicePublish(
                store.handle.as_ptr(),
                name.as_ptr(),
                self.0.handle.as_ptr(),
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

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        let previous = current_device().expect("current CUDA device");
        select(self.device).expect("select mapping device");
        let status = unsafe { kvspaceDeviceClose(self.handle.as_ptr()) };
        select(previous).expect("restore CUDA device");
        if status != 0 {
            eprintln!("close device mapping returned {status}");
        }
    }
}

impl Store {
    pub(super) fn prefix_device(
        &mut self,
        key: &str,
        bytes: usize,
        restore: impl FnOnce(&mut Self) -> Result<DeviceMapping>,
    ) -> Result<(DeviceMapping, bool)> {
        let identity = (current_device()?, key.to_owned());
        if let Some(allocation) = self.prefix_mappings.get(&identity).and_then(Weak::upgrade) {
            let mapping = DeviceMapping(allocation);
            ensure!(mapping.bytes() == bytes, "invalid device length for {key}");
            return Ok((mapping, true));
        }
        let (mapping, hit) = match self.open_device_bytes(key, bytes)? {
            Some(mapping) => (mapping, true),
            None => (restore(self)?, false),
        };
        self.prefix_mappings
            .insert(identity, Rc::downgrade(&mapping.0));
        Ok((mapping, hit))
    }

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
                let mapping = DeviceMapping::new(mapping, device);
                ensure!(mapping.bytes() == bytes, "invalid device length for {key}");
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
