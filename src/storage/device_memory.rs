use super::Store;
use crate::rwkernel::share_device_mapping;
use crate::storage::cuda_memory::{current_device, initialize, select, synchronize, upload};
use anyhow::{Context, Result, ensure};
use std::{
    cell::{Cell, OnceCell},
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Handle {
    endpoint: [u8; 24],
    allocation: [u8; 32],
    capacity: u64,
    device: [u8; 16],
    offset: u64,
    length: u64,
}

const PUBLICATIONS: &str = "device-publications";

unsafe extern "C" {
    fn deepxCudaAllocate(length: u64, mapping: *mut *mut Mapping) -> c_int;
    fn deepxCudaExport(
        exchange: *mut *mut c_void,
        mapping: *mut Mapping,
        handle: *mut Handle,
    ) -> c_int;
    fn deepxCudaOpen(handle: *const Handle, mapping: *mut *mut Mapping) -> c_int;
    fn deepxCudaRelease(endpoint: *const u8, allocation: *const u8) -> c_int;
    fn deepxCudaClose(mapping: *mut Mapping) -> c_int;
    fn deepxCudaShutdown(exchange: *mut c_void) -> c_int;
}

#[derive(Debug, Default)]
struct Exchange(Cell<*mut c_void>);

#[derive(Default)]
pub(super) struct Publications {
    exchange: Rc<Exchange>,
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

impl Drop for Exchange {
    fn drop(&mut self) {
        let status = unsafe { deepxCudaShutdown(self.0.get()) };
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

impl Handle {
    fn index(&self, key: &str) -> String {
        let group = if key.starts_with("/device/blocks/") {
            "blocks"
        } else {
            "values"
        };
        format!(
            "/publications/{}/{group}/{}",
            hexadecimal(&self.endpoint),
            hexadecimal(&self.allocation)
        )
    }
}

pub(super) struct DeviceAllocation {
    handle: NonNull<Mapping>,
    device: i32,
    access: OnceCell<(Vec<i32>, i32)>,
    unbound: OnceCell<Box<(Handle, Rc<Exchange>)>>,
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
                unbound: OnceCell::new(),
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
        if store.devices.exchange.0.get().is_null() {
            Publications::prepare_descriptors()?;
        }
        let mut handle = Handle::default();
        let status = unsafe {
            deepxCudaExport(
                store.devices.exchange.0.as_ptr(),
                self.0.handle.as_ptr(),
                &mut handle,
            )
        };
        ensure!(status == 0, "export {key} returned {status}");
        if let Err(error) = store.publish_handle(key, &handle, langtype) {
            self.0
                .unbound
                .set(Box::new((handle, Rc::clone(&store.devices.exchange))))
                .unwrap();
            return Err(error);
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
            return;
        }
        if let Some(export) = self.unbound.get() {
            let handle = &export.0;
            let status =
                unsafe { deepxCudaRelease(handle.endpoint.as_ptr(), handle.allocation.as_ptr()) };
            if status != 0 {
                eprintln!("release unbound CUDA allocation returned {status}");
            }
        }
    }
}

impl Store {
    fn publish_handle(&mut self, key: &str, handle: &Handle, langtype: &str) -> Result<()> {
        if self.devices.publisher.is_none() {
            self.serve_device_resources(handle)?;
            self.devices.publisher = Some(handle.endpoint);
        }
        let index = handle.index(key);
        self.put_text(&index, key)?;
        if let Err(error) = self.bind_device(key, handle, langtype) {
            self.free_value(&index)?;
            return Err(error);
        }
        Ok(())
    }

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
        ensure!(Self::device_key(key), "invalid device path {key}");
        let Some((handle, langtype)) = self.device_resource(key)? else {
            return Ok(None);
        };
        let device = initialize()?;
        let identity = (device, handle);
        if let Some(expected) = prefix_type {
            ensure!(langtype == expected, "invalid prefix type at {key}");
            if let Some(allocation) = self.prefix_mappings.get(&identity).and_then(Weak::upgrade) {
                let mapping = DeviceMapping(allocation, None);
                ensure!(mapping.bytes() == bytes, "invalid device length for {key}");
                return Ok(Some(mapping));
            }
        }
        super::kvspace::validate_langtype(&langtype, bytes)?;
        let mut mapping = ptr::null_mut();
        let status = unsafe { deepxCudaOpen(&handle, &mut mapping) };
        ensure!(status == 0, "open device mapping {key} returned {status}");
        let mapping = DeviceMapping::new(mapping, device);
        ensure!(mapping.bytes() == bytes, "invalid device length for {key}");
        if prefix_type.is_some() {
            self.prefix_mappings
                .insert(identity, Rc::downgrade(&mapping.0));
        }
        Ok(Some(mapping))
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
        let (handle, _) = self
            .device_resource(key)?
            .with_context(|| format!("missing CUDA resource at {key}"))?;
        self.free_value(key)?;
        self.prefix_mappings
            .retain(|(_, published), _| *published != handle);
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

    fn withdraw_index(&mut self, index: &str) -> Result<()> {
        let key = self.text(index)?.to_owned();
        if let Some((handle, _)) = self.device_resource(&key)?
            && handle.index(&key) == index
        {
            self.free_value(&key)?;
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
            let mut evictions = (blocks.len() + 1).saturating_sub(retained_blocks);
            for index in blocks {
                if evictions == 0 {
                    break;
                }
                match self.withdraw_index(&index) {
                    Ok(()) => evictions -= 1,
                    Err(error) if busy(&error) => continue,
                    Err(error) => return Err(error),
                }
            }
            ensure!(evictions == 0, "all retained weight blocks are in use");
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
                self.withdraw_index(&index)?;
            }
        }
        Ok(())
    }

    pub(crate) fn drain_publications(&mut self) -> Result<()> {
        self.page_pools.clear();
        let mut result = self.close_publications();
        if let Err(error) = &result
            && busy(error)
        {
            eprintln!("waiting for active CUDA mappings at shutdown: {error:#}");
            while result.as_ref().is_err_and(busy) {
                std::thread::sleep(std::time::Duration::from_millis(100));
                result = self.close_publications();
            }
        }
        result
    }
}

fn busy(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .and_then(std::io::Error::raw_os_error)
        == Some(libc::EBUSY)
}

#[test]
fn managed_prefix_survives_busy_deletion_until_every_mapping_closes() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut owner = Store::open(directory.path())?;
    let mut reader = Store::open(directory.path())?;
    let key = "/prefixes/demo/compressed/20/0/device/synthetic";
    let tensor = "[8]float32";
    let allocation = DeviceMapping::allocate(8)?;
    allocation.publish_typed(&mut owner, key, tensor)?;
    assert!(
        allocation
            .publish_typed(&mut owner, "/device/test/duplicate", tensor)
            .is_err()
    );
    assert!(!owner.contains("/device/test/duplicate")?);
    let (handle, kind) = reader.device_resource(key)?.unwrap();
    assert_eq!(kind, tensor);
    assert_eq!(reader.langtype(key)?, "[96]uint8");
    assert!(reader.read(key).is_err());
    assert!(
        reader
            .copy_tree("/prefixes/demo/", "/prefixes/copy/")
            .is_err()
    );
    assert!(busy(&reader.invalidate(key).unwrap_err()));
    assert!(reader.contains(key)?);
    let (mapping, hit) = reader.prefix_device(key, 32, tensor, |_| unreachable!())?;
    assert!(hit);
    assert!(
        reader
            .prefix_device(key, 32, "[8]uint32", |_| unreachable!())
            .is_err()
    );
    drop(allocation);
    assert!(busy(&owner.delete_tree("/prefixes/demo/").unwrap_err()));
    assert!(busy(&owner.close_publications().unwrap_err()));
    assert_eq!(owner.device_resource(key)?.unwrap().0, handle);
    assert_eq!(owner.text(&handle.index(key))?, key);
    let (shared, hit) = reader.prefix_device(key, 32, tensor, |_| unreachable!())?;
    assert!(hit);
    assert_eq!(shared.address(), mapping.address());
    drop(mapping);
    assert!(busy(&reader.invalidate(key).unwrap_err()));
    drop(shared);
    reader.delete_tree("/prefixes/demo/")?;
    assert!(!owner.contains(key)?);
    assert!(!owner.contains(&handle.index(key))?);
    let mut expired = ptr::null_mut();
    assert_eq!(
        unsafe { deepxCudaOpen(&handle, &mut expired) },
        -libc::ESTALE
    );
    DeviceMapping::allocate(8)?.publish_typed(&mut reader, key, tensor)?;
    drop(owner);
    assert!(reader.open_device(key, 8)?.is_some());
    reader.invalidate(key)?;
    Ok(())
}

#[test]
fn inline_bytes_cannot_publish_or_replace_a_device_resource() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let key = "/device/test/scales";
    let inline = "/weights/scales";
    store.write_typed(inline, &[0; 96], "[96]uint8")?;
    assert!(store.device_resource(inline)?.is_none());
    assert!(store.open_device_bytes(inline, 96).is_err());
    let tensor = "[8,32]float8/e8m0";
    DeviceMapping::allocate_bytes(256)?.publish_typed(&mut store, key, tensor)?;
    assert!(store.write_typed(key, &[0; 96], "[96]uint8").is_err());
    assert_eq!(store.device_resource(key)?.unwrap().1, tensor);
    assert_eq!(store.open_device_bytes(key, 256)?.unwrap().bytes(), 256);
    store.invalidate(key)?;
    assert_eq!(store.read(inline)?, &[0; 96]);
    Ok(())
}

#[test]
fn failed_device_binding_releases_the_unbound_export() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let key = "/device/blocks/matrix/0/1";
    let mapping = DeviceMapping::allocate(8)?;
    let oversized = format!("[{}8]float32", "0".repeat(u16::MAX as usize));
    assert!(mapping.publish_typed(&mut store, key, &oversized).is_err());
    assert!(!store.contains(key)?);
    assert!(store.children("/publications/")?.is_empty());
    let handle = mapping.0.unbound.get().unwrap().0;
    drop(store);
    drop(mapping);
    let mut expired = ptr::null_mut();
    assert_eq!(
        unsafe { deepxCudaOpen(&handle, &mut expired) },
        -libc::ESTALE
    );
    Ok(())
}

#[test]
fn device_attributes_roundtrip_beyond_the_initial_read_buffer() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut owner = Store::open(directory.path())?;
    let mut reader = Store::open(directory.path())?;
    let key = "/device/blocks/matrix/0/1";
    let tensor = format!("[{}8]float32", "1,".repeat(80));
    DeviceMapping::allocate(8)?.publish_typed(&mut owner, key, &tensor)?;
    let (handle, kind) = reader.device_resource(key)?.unwrap();
    assert_eq!(kind, tensor);
    assert_eq!(reader.text(&handle.index(key))?, key);
    reader.invalidate(key)?;
    assert!(!owner.contains(&handle.index(key))?);
    assert!(owner.device_resource(key)?.is_none());
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device for free memory measurements"]
fn another_process_deletes_the_binding_and_releases_physical_memory() -> Result<()> {
    const KEY: &str = "/device/blocks/matrix/0/1";
    const TREE: &str = "/device/blocks/matrix/";
    const BYTES: usize = 256 * 1024 * 1024;
    const DIRECTORY: &str = "DEEPX_INFER_RESOURCE_TEST_DIRECTORY";
    if let Some(path) = std::env::var_os(DIRECTORY) {
        let mut client = Store::open(std::path::Path::new(&path))?;
        let result = match std::env::var("DEEPX_INFER_RESOURCE_TARGET")?.as_str() {
            KEY => client.free_value(KEY),
            TREE => client.erase_tree(TREE),
            _ => unreachable!(),
        };
        if std::env::var_os("DEEPX_INFER_RESOURCE_BUSY").is_some() {
            assert!(busy(&result.unwrap_err()));
            assert!(client.contains(KEY)?);
        } else {
            result?;
            assert!(!client.contains(KEY)?);
        }
        return Ok(());
    }
    let directory = tempfile::tempdir()?;
    let delete = |target: &str, in_use: bool| -> Result<()> {
        let mut command = std::process::Command::new(std::env::current_exe()?);
        command.env("DEEPX_INFER_RESOURCE_TARGET", target);
        command.env(DIRECTORY, directory.path()).args([
            "another_process_deletes_the_binding_and_releases_physical_memory",
            "--ignored",
            "--test-threads=1",
        ]);
        if in_use {
            command.env("DEEPX_INFER_RESOURCE_BUSY", "1");
        }
        ensure!(command.status()?.success(), "resource deletion process");
        Ok(())
    };
    let mut owner = Store::open(directory.path())?;
    let mut reader = Store::open(directory.path())?;
    for target in [KEY, TREE] {
        let allocation = DeviceMapping::allocate_bytes(BYTES)?;
        allocation.publish_typed(&mut owner, KEY, &format!("[{BYTES}]uint8"))?;
        let handle = owner.device_resource(KEY)?.unwrap().0;
        let imported = reader.open_device_bytes(KEY, BYTES)?.unwrap();
        drop(allocation);
        delete(target, true)?;
        assert_eq!(owner.device_resource(KEY)?.unwrap().0, handle);
        drop(imported);
        let before = super::cuda_memory::available_bytes()?;
        delete(target, false)?;
        let after = super::cuda_memory::available_bytes()?;
        println!("cross-process KVSpace deletion {target}: {before} -> {after} free bytes");
        assert!(after >= before + BYTES);
        assert!(!owner.contains(KEY)?);
        assert!(reader.open_device_bytes(KEY, BYTES)?.is_none());
        let mut expired = ptr::null_mut();
        assert_eq!(
            unsafe { deepxCudaOpen(&handle, &mut expired) },
            -libc::ESTALE
        );
    }
    owner.close_publications()?;
    assert!(reader.children("/publications/")?.is_empty());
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
    let original = reader.device_resource(&block(3))?.unwrap().0;
    assert_eq!(reader.text(&original.index(&block(3)))?, block(3));
    reader.free_value(&block(3))?;
    DeviceMapping::allocate(8)?.publish_typed(&mut reader, &block(3), "[8]float32")?;
    drop(publisher);
    assert!(!reader.contains(&block(5))?);
    assert!(!reader.contains(&original.index(&block(3)))?);
    assert!(reader.open_device(&block(3), 8)?.is_some());
    let mut mapping = ptr::null_mut();
    assert_eq!(
        unsafe { deepxCudaOpen(&original, &mut mapping) },
        -libc::ESTALE
    );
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
    initialize()?;
    let descriptors = || std::fs::read_dir("/proc/self/fd").map(|entries| entries.count());
    let before = descriptors()?;
    let mut publisher = Store::open(directory.path())?;
    for number in 0..640 {
        DeviceMapping::allocate(8)?.publish_typed(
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
