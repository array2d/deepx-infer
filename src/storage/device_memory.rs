use super::Store;
use crate::rwkernel::share_device_mapping;
use crate::storage::cuda_memory::{current_device, initialize, select, synchronize, upload};
use anyhow::{Result, ensure};
use std::{
    cell::OnceCell,
    ffi::{c_int, c_void},
    fmt::Write,
    ptr::{self, NonNull},
    rc::{Rc, Weak},
};

#[repr(C)]
struct Mapping {
    address: *mut f32,
    length: u64,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Handle([u8; 96]);

const DEVICE_MEMORY: u8 = 3;
const TENSOR_TYPE: u8 = 3;
const PUBLICATIONS: &str = "device-publications";

unsafe extern "C" {
    fn deepxCudaAllocate(length: u64, mapping: *mut *mut Mapping) -> c_int;
    fn deepxCudaExport(
        exchange: *mut *mut c_void,
        mapping: *const Mapping,
        handle: *mut Handle,
    ) -> c_int;
    fn deepxCudaOpen(handle: *const Handle, mapping: *mut *mut Mapping) -> c_int;
    fn deepxCudaRevoke(endpoint: *const u8, allocation: *const u8) -> c_int;
    fn deepxCudaClose(mapping: *mut Mapping) -> c_int;
    fn deepxCudaShutdown(exchange: *mut c_void) -> c_int;
}

#[derive(Default)]
pub(super) struct Publications {
    exchange: *mut c_void,
    publisher: Option<[u8; 24]>,
}

impl Publications {
    fn prepare_descriptors() -> Result<()> {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let target = limit.rlim_max.min(65536);
        if limit.rlim_cur < target {
            limit.rlim_cur = target;
            if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        Ok(())
    }
}

impl Drop for Publications {
    fn drop(&mut self) {
        let status = unsafe { deepxCudaShutdown(self.exchange) };
        if status != 0 {
            eprintln!("close CUDA exchange returned {status}");
        }
    }
}

fn hexadecimal(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut text, "{byte:02x}").unwrap();
    }
    text
}

fn revoke(publisher: &[u8; 24], allocation: &[u8; 32]) -> Result<()> {
    let status = unsafe { deepxCudaRevoke(publisher.as_ptr(), allocation.as_ptr()) };
    ensure!(status == 0, "revoke CUDA export returned {status}");
    Ok(())
}

impl Handle {
    fn publisher(&self) -> &[u8; 24] {
        self.0[..24].try_into().unwrap()
    }

    fn allocation(&self) -> &[u8; 32] {
        self.0[24..56].try_into().unwrap()
    }

    fn index(&self, key: &str) -> String {
        let group = if key.starts_with("/device/blocks/") {
            "blocks"
        } else {
            "values"
        };
        format!(
            "/publications/{}/{group}/{}",
            hexadecimal(self.publisher()),
            hexadecimal(self.allocation())
        )
    }

    fn revoke(&self) -> Result<()> {
        revoke(self.publisher(), self.allocation())
    }
}

pub(super) struct DeviceAllocation {
    handle: NonNull<Mapping>,
    device: i32,
    access: OnceCell<(Vec<i32>, i32)>,
}

pub struct DeviceMapping(Rc<DeviceAllocation>, Option<std::ops::Range<usize>>);

pub(crate) type PagePool = Rc<std::cell::RefCell<Vec<DeviceMapping>>>;

impl DeviceMapping {
    fn new(mapping: *mut Mapping, device: i32) -> Self {
        Self(
            Rc::new(DeviceAllocation {
                handle: NonNull::new(mapping).unwrap(),
                device,
                access: OnceCell::new(),
            }),
            None,
        )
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
        let status = unsafe { deepxCudaAllocate(bytes as u64, &mut mapping) };
        ensure!(
            status == 0,
            "allocate {bytes} device bytes returned {status}"
        );
        Ok(Self::new(mapping, device))
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn transient_regions(sizes: &[usize]) -> Result<Vec<Self>> {
        ensure!(
            !sizes.is_empty() && sizes.iter().all(|&n| n != 0 && n.is_multiple_of(4)),
            "invalid region size"
        );
        let bytes = sizes
            .iter()
            .try_fold(0usize, |sum, n| sum.checked_add(*n))
            .ok_or_else(|| anyhow::anyhow!("cache allocation size overflow"))?;
        let allocation = Self::allocate_bytes(bytes)?;
        let mut start = 0;
        Ok(sizes
            .iter()
            .map(|&size| {
                let range = start..start + size;
                start += size;
                Self(allocation.0.clone(), Some(range))
            })
            .collect())
    }

    pub fn address(&self) -> *mut f32 {
        let base = unsafe { self.0.handle.as_ref().address };
        base.wrapping_add(self.1.as_ref().map_or(0, |r| r.start / 4))
    }

    pub fn elements(&self) -> usize {
        self.bytes() / 4
    }

    pub(super) fn device(&self) -> i32 {
        self.0.device
    }

    pub fn bytes(&self) -> usize {
        self.1.as_ref().map_or_else(
            || unsafe { self.0.handle.as_ref().length as usize },
            |r| r.len(),
        )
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
                self.0.handle.as_ref().address,
                self.0.handle.as_ref().length as usize,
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

    pub(crate) fn publish_typed(&self, store: &mut Store, key: &str, langtype: &str) -> Result<()> {
        let _guard = store.lock(PUBLICATIONS)?;
        self.publish_locked(store, key, langtype).map(drop)
    }

    fn publish_locked(&self, store: &mut Store, key: &str, langtype: &str) -> Result<Handle> {
        ensure!(self.1.is_none(), "cannot publish a temporary cache region");
        ensure!(Store::device_key(key), "invalid publication path {key}");
        super::kvspace::validate_langtype(langtype, self.bytes())?;
        ensure!(!store.contains(key)?, "already published: {key}");
        if store.devices.exchange.is_null() {
            Publications::prepare_descriptors()?;
        }
        let mut handle = Handle([0; 96]);
        let status = unsafe {
            deepxCudaExport(
                &mut store.devices.exchange,
                self.0.handle.as_ptr(),
                &mut handle,
            )
        };
        ensure!(status == 0, "export {key} returned {status}");
        store.devices.publisher = Some(*handle.publisher());
        let index = handle.index(key);
        if let Err(error) = store.put_text(&index, key) {
            handle.revoke()?;
            return Err(error);
        }
        match store.allocate_record(key, handle.0.len(), "[96]uint8", Some(langtype)) {
            Ok(body) => body.copy_from_slice(&handle.0),
            Err(error) => {
                handle.revoke()?;
                store.free_value(&index)?;
                return Err(error);
            }
        }
        Ok(handle)
    }
}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        let previous = current_device().expect("current CUDA device");
        select(self.device).expect("select mapping device");
        let status = unsafe { deepxCudaClose(self.handle.as_ptr()) };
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
        langtype: &str,
        restore: impl FnOnce(&mut Self) -> Result<DeviceMapping>,
    ) -> Result<(DeviceMapping, bool)> {
        if let Some(mapping) = self.import_device(key, bytes, Some(langtype))? {
            return Ok((mapping, true));
        }
        let mapping = restore(self)?;
        let _guard = self.lock(PUBLICATIONS)?;
        let handle = mapping.publish_locked(self, key, langtype)?;
        let identity = (mapping.0.device, handle);
        self.prefix_mappings
            .insert(identity, Rc::downgrade(&mapping.0));
        Ok((mapping, false))
    }

    pub fn open_device(&mut self, key: &str, elements: usize) -> Result<Option<DeviceMapping>> {
        self.open_device_bytes(key, elements * 4)
    }

    pub fn open_device_bytes(&mut self, key: &str, bytes: usize) -> Result<Option<DeviceMapping>> {
        self.import_device(key, bytes, None)
    }

    fn import_device(
        &mut self,
        key: &str,
        bytes: usize,
        prefix_type: Option<&str>,
    ) -> Result<Option<DeviceMapping>> {
        let _guard = self.lock(PUBLICATIONS)?;
        if !self.contains(key)? {
            return Ok(None);
        }
        let handle = self.device_handle(key)?;
        let device = initialize()?;
        let identity = (device, handle);
        let langtype = self.attribute(key, TENSOR_TYPE)?;
        if let Some(expected) = prefix_type {
            ensure!(langtype == expected, "invalid prefix type at {key}");
            if let Some(allocation) = self.prefix_mappings.get(&identity).and_then(Weak::upgrade) {
                let mapping = DeviceMapping(allocation, None);
                ensure!(mapping.bytes() == bytes, "invalid device length for {key}");
                return Ok(Some(mapping));
            }
        }
        super::kvspace::validate_langtype(langtype, bytes)?;
        let mut mapping = ptr::null_mut();
        match unsafe { deepxCudaOpen(&handle, &mut mapping) } {
            0 => {
                let mapping = DeviceMapping::new(mapping, device);
                ensure!(mapping.bytes() == bytes, "invalid device length for {key}");
                if prefix_type.is_some() {
                    self.prefix_mappings
                        .insert(identity, Rc::downgrade(&mapping.0));
                }
                Ok(Some(mapping))
            }
            -116 => {
                self.remove_publication(key, handle)?;
                Ok(None)
            }
            status => anyhow::bail!("open device mapping {key} returned {status}"),
        }
    }

    fn device_handle(&mut self, key: &str) -> Result<Handle> {
        ensure!(
            Self::device_key(key) && self.langtype(key)? == "[96]uint8",
            "invalid CUDA descriptor at {key}"
        );
        let (body, length) = self.record(key, DEVICE_MEMORY)?;
        ensure!(
            length == size_of::<Handle>(),
            "invalid CUDA handle length at {key}"
        );
        let handle = unsafe { body.cast::<Handle>().read_unaligned() };
        ensure!(
            self.text(&handle.index(key))? == key,
            "invalid publication at {key}"
        );
        Ok(handle)
    }

    pub(super) fn device_key(key: &str) -> bool {
        if let Some((_, suffix)) = key
            .strip_prefix("/prefixes/")
            .and_then(|tail| tail.split_once('/'))
        {
            return suffix == "device" || suffix.contains("/device/");
        }
        key.starts_with("/device/") && !key.starts_with("/device/cuda/")
    }

    pub(super) fn device_tree(path: &str) -> bool {
        path.starts_with("/device/")
            || path.starts_with("/prefixes/") && !path.ends_with("/layers/")
    }

    fn withdraw(&mut self, key: &str) -> Result<()> {
        let handle = self.device_handle(key)?;
        handle.revoke()?;
        self.remove_publication(key, handle)
    }

    fn remove_publication(&mut self, key: &str, handle: Handle) -> Result<()> {
        self.prefix_mappings
            .retain(|(_, published), _| *published != handle);
        self.free_value(key)?;
        self.free_value(&handle.index(key))
    }

    pub fn invalidate(&mut self, key: &str) -> Result<()> {
        ensure!(
            !key.ends_with('/') && !key.starts_with("/publications/"),
            "expected object key"
        );
        if Self::device_key(key) {
            let _guard = self.lock(PUBLICATIONS)?;
            self.withdraw(key)
        } else {
            self.free_value(key)
        }
    }

    fn withdraw_tree(&mut self, path: &str) -> Result<()> {
        for child in self.children(path)? {
            if child.ends_with('/') {
                self.withdraw_tree(&child)?;
            } else if Self::device_key(&child) {
                self.withdraw(&child)?;
            }
        }
        Ok(())
    }

    pub fn delete_tree(&mut self, path: &str) -> Result<()> {
        ensure!(
            path.ends_with('/')
                && path.trim_matches('/').contains('/')
                && !path.starts_with("/publications/"),
            "expected nested directory: {path}"
        );
        if Self::device_tree(path) {
            let _guard = self.lock(PUBLICATIONS)?;
            self.withdraw_tree(path)?;
            self.erase_tree(path)
        } else {
            self.erase_tree(path)
        }
    }

    fn withdraw_index(&mut self, publisher: &[u8; 24], index: &str) -> Result<()> {
        let key = self.text(index)?.to_owned();
        let name = index.rsplit('/').next().unwrap();
        ensure!(
            name.len() == 64 && name.is_ascii(),
            "invalid publication index"
        );
        let mut allocation = [0; 32];
        for (position, byte) in allocation.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&name[position * 2..position * 2 + 2], 16)?;
        }
        revoke(publisher, &allocation)?;
        if self.contains(&key)? {
            let handle = self.device_handle(&key)?;
            if handle.publisher() == publisher && handle.allocation() == &allocation {
                return self.remove_publication(&key, handle);
            }
        }
        self.free_value(index)
    }

    pub fn publish_block(
        &mut self,
        key: String,
        mapping: &DeviceMapping,
        retained_blocks: usize,
    ) -> Result<()> {
        let _guard = self.lock(PUBLICATIONS)?;
        if let Some(publisher) = self.devices.publisher {
            let mut blocks = self.children(&format!(
                "/publications/{}/blocks/",
                hexadecimal(&publisher)
            ))?;
            blocks.sort_unstable();
            for index in blocks
                .iter()
                .take((blocks.len() + 1).saturating_sub(retained_blocks))
            {
                self.withdraw_index(&publisher, index)?;
            }
        }
        mapping
            .publish_locked(self, &key, &format!("[{}]float32", mapping.elements()))
            .map(drop)
    }

    pub(super) fn close_publications(&mut self) -> Result<()> {
        let Some(publisher) = self.devices.publisher else {
            return Ok(());
        };
        let _guard = self.lock(PUBLICATIONS)?;
        let root = format!("/publications/{}/", hexadecimal(&publisher));
        for group in self.children(&root)? {
            for index in self.children(&group)? {
                self.withdraw_index(&publisher, &index)?;
            }
        }
        Ok(())
    }
}

#[test]
fn replacing_a_publication_keeps_existing_imports_and_uses_the_new_handle() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut first = Store::open(directory.path())?;
    let mut second = Store::open(directory.path())?;
    let mut reader = Store::open(directory.path())?;
    let key = "/prefixes/demo/compressed/20/0/device/synthetic";
    let tensor = "[8]float32";
    let allocation = DeviceMapping::allocate(8)?;
    allocation.publish_typed(&mut first, key, tensor)?;
    assert!(allocation.publish_typed(&mut second, key, tensor).is_err());
    let original = first.device_handle(key)?;
    let (old, hit) = reader.prefix_device(key, 32, tensor, |_| unreachable!())?;
    assert!(hit);
    assert!(
        reader
            .prefix_device(key, 32, "[8]uint32", |_| unreachable!())
            .is_err()
    );
    assert!(
        second
            .copy_tree("/prefixes/demo/", "/prefixes/copy/")
            .is_err()
    );
    second.delete_tree("/prefixes/demo/")?;
    let mut mapping = ptr::null_mut();
    assert_eq!(unsafe { deepxCudaOpen(&original, &mut mapping) }, -116);
    DeviceMapping::allocate(8)?.publish_typed(&mut second, key, tensor)?;
    drop(first);
    let (new, hit) = reader.prefix_device(key, 32, tensor, |_| unreachable!())?;
    assert!(hit);
    assert_ne!(old.address(), new.address());
    drop(second);
    assert!(!reader.contains(key)?);
    Ok(())
}

#[test]
fn storage_separates_inline_bytes_from_shared_handles() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let key = "/device/blocks/matrix/0/1";
    store.allocate_record(key, 96, "[96]uint8", None)?.fill(0);
    assert_eq!(store.read(key)?.len(), 96);
    assert!(store.device_handle(key).is_err());
    assert!(
        store
            .allocate_record(key, 95, "[96]uint8", Some("[8]float32"))
            .is_err()
    );
    let handle = Handle([7; 96]);
    store.put_text(&handle.index(key), key)?;
    for tensor in ["[8,32]float8/e8m0", "[8]float32"] {
        store
            .allocate_record(key, handle.0.len(), "[96]uint8", Some(tensor))?
            .copy_from_slice(&handle.0);
        let mut reader = Store::open(directory.path())?;
        assert!(reader.read(key).is_err());
        assert_eq!(reader.device_handle(key)?.0, handle.0);
        assert_eq!(reader.attribute(key, TENSOR_TYPE)?, tensor);
    }
    Ok(())
}

#[test]
fn invalidating_device_handles_removes_the_publication() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let key = "/device/blocks/matrix/0/1";
    DeviceMapping::allocate(8)?.publish_typed(&mut store, key, "[8]float32")?;
    assert!(store.read(key).is_err());
    let handle = store.device_handle(key)?;
    assert_eq!(store.text(&handle.index(key))?, key);
    store.invalidate(key)?;
    assert!(!store.contains(&handle.index(key))?);
    Ok(())
}

#[test]
fn weight_block_eviction_uses_the_publication_tree() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut publisher = Store::open(directory.path())?;
    let mut reader = Store::open(directory.path())?;
    let block = |number| format!("/device/blocks/matrix/{number}/1");
    for number in [9, 3, 5] {
        publisher.publish_block(block(number), &DeviceMapping::allocate(8)?, 2)?;
    }
    assert!(!reader.contains(&block(9))?);
    let original = reader.device_handle(&block(3))?;
    assert_eq!(reader.text(&original.index(&block(3)))?, block(3));
    reader.free_value(&block(3))?;
    DeviceMapping::allocate(8)?.publish_typed(&mut reader, &block(3), "[8]float32")?;
    drop(publisher);
    assert!(!reader.contains(&block(5))?);
    assert!(!reader.contains(&original.index(&block(3)))?);
    assert!(reader.open_device(&block(3), 8)?.is_some());
    let mut mapping = ptr::null_mut();
    assert_eq!(unsafe { deepxCudaOpen(&original, &mut mapping) }, -116);
    drop(reader);
    assert!(
        Store::open(directory.path())?
            .children("/publications/")?
            .is_empty()
    );
    Ok(())
}

#[test]
#[ignore = "requires a process with at least 1400 permitted file descriptors"]
fn concurrent_publications_exceed_the_default_descriptor_limit() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut reader = Store::open(directory.path())?;
    let mapping = DeviceMapping::allocate(8)?;
    let descriptors = || std::fs::read_dir("/proc/self/fd").map(|entries| entries.count());
    let before = descriptors()?;
    let mut publisher = Store::open(directory.path())?;
    for number in 0..640 {
        mapping.publish_typed(
            &mut publisher,
            &format!("/device/test/{number}"),
            "[8]float32",
        )?;
    }
    let peak = descriptors()?;
    for number in [0, 319, 639] {
        assert!(
            reader
                .open_device(&format!("/device/test/{number}"), 8)?
                .is_some()
        );
    }
    drop(publisher);
    assert!(reader.children("/publications/")?.is_empty());
    assert!(reader.children("/device/test/")?.is_empty());
    let after = descriptors()?;
    println!("640 publications, descriptors {before} -> {peak} -> {after}");
    assert_eq!(before, after);
    Ok(())
}
