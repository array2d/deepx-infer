use super::{DeviceMapping, device_memory::DeviceAllocation};
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{CString, c_char, c_int, c_void};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::rc::Weak;

unsafe extern "C" {
    fn kvspaceXvalueGetAttr(
        wire: *const u8,
        length: u64,
        tag: u8,
        value: *mut *const u8,
        size: *mut u16,
    ) -> c_int;
    fn kvspaceConnect(address: *const c_char) -> *mut c_void;
    fn kvspaceFree(handle: *mut c_void, key: *const c_char, anchor: *const c_void) -> c_int;
    fn kvspaceCpdir(
        handle: *mut c_void,
        source: *const c_char,
        destination: *const c_char,
    ) -> c_int;
    fn kvspaceList(
        handle: *mut c_void,
        key: *const c_char,
        names: *mut c_char,
        capacity: u32,
        length: *mut u32,
        count: *mut u32,
        generation: *mut u64,
    ) -> c_int;
    fn kvspaceListlen(
        handle: *mut c_void,
        key: *const c_char,
        count: *mut i64,
        maximum_name: *mut u32,
    ) -> c_int;
    fn kvspaceDeltree(handle: *mut c_void, key: *const c_char) -> c_int;
    fn kvspaceClose(handle: *mut c_void);
    fn kvspaceXvalueInProcessAddress(handle: *mut c_void) -> *mut u8;
    fn kvspaceResolveOffset(
        handle: *mut c_void,
        key: *const c_char,
        anchor: *const c_void,
        offset: *mut u64,
    ) -> c_int;
    fn kvspaceRealloc(
        handle: *mut c_void,
        key: *const c_char,
        anchor: *const c_void,
        length: u64,
        attributes: u64,
        offset: *mut u64,
    ) -> c_int;
}

pub trait Scalar: bytemuck::NoUninit + bytemuck::CheckedBitPattern {
    const KIND: &'static str;
}

macro_rules! scalars {
    ($($type:ty => $kind:literal),+) => {$(
        impl Scalar for $type { const KIND: &'static str = $kind; }
    )+};
}

scalars!(bool => "bool", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    usize => "uint64", i32 => "int32", i64 => "int64", f32 => "float32", f64 => "float64");

pub(super) fn langtype_attribute(langtype: &str, bytes: usize) -> Result<Vec<u8>> {
    let (shape, kind) = langtype
        .split_once(']')
        .map_or((None, langtype), |(shape, kind)| (Some(shape), kind));
    let width = match kind {
        "uint8" | "int8" | "bool" | "float8/e4m3" | "float8/e5m2" | "float8/e8m0" => 1,
        "uint16" | "int16" | "float16" | "bfloat16" => 2,
        "float32" | "int32" | "uint32" => 4,
        "float64" | "int64" | "uint64" => 8,
        "char/utf8" if shape == Some("[") => 1,
        "lib" if shape.is_none() => 0,
        _ => anyhow::bail!("invalid langtype {langtype}"),
    };
    let expected = match shape {
        Some("[") => bytes / width * width,
        Some(shape) => shape
            .strip_prefix('[')
            .context("array shape")?
            .split(',')
            .try_fold(width, |size, field| {
                size.checked_mul(field.parse::<usize>()?)
                    .context("array size")
            })?,
        None => width,
    };
    ensure!(
        bytes == expected,
        "{langtype} requires {expected} bytes, received {bytes}"
    );
    let length = u16::try_from(langtype.len())?.to_le_bytes();
    Ok([&[1, length[0], length[1]], langtype.as_bytes()].concat())
}

type WeightPages = HashMap<String, HashMap<usize, NonNull<[u8]>>>;

pub struct Store {
    pub(super) handle: NonNull<c_void>,
    base: NonNull<u8>,
    directory: PathBuf,
    #[cfg(test)]
    temporary_plan: Option<tempfile::TempDir>,
    published_blocks: VecDeque<String>,
    weight_pages: RefCell<WeightPages>,
    pub(super) page_pools: HashMap<(i32, usize), super::PagePool>,
    pub(super) prefix_mappings: HashMap<(i32, String), Weak<DeviceAllocation>>,
}

impl Store {
    pub fn open(directory: &Path) -> Result<Self> {
        fs::create_dir_all(directory)?;
        let directory = directory.canonicalize()?;
        let _guard = exclusive(&directory, "catalog")?;
        let address = CString::new(format!("shm://{}/storage", directory.display()))?;
        let handle = NonNull::new(unsafe { kvspaceConnect(address.as_ptr()) })
            .ok_or_else(std::io::Error::last_os_error)
            .context("kvspaceConnect")?;
        let base = NonNull::new(unsafe { kvspaceXvalueInProcessAddress(handle.as_ptr()) })
            .context("KVSpace mapping")?;
        Ok(Self {
            handle,
            base,
            directory,
            #[cfg(test)]
            temporary_plan: None,
            published_blocks: VecDeque::new(),
            weight_pages: RefCell::default(),
            page_pools: HashMap::new(),
            prefix_mappings: HashMap::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn benchmark() -> Result<Self> {
        let directory = std::env::var("DEEPX_INFER_BENCHMARK_STORE")?;
        let directory = Path::new(&directory);
        match std::env::var_os("DEEPX_INFER_PROJECTION_STORE") {
            Some(_) => Self::open(directory),
            None => Self::isolated_benchmark(directory),
        }
    }

    #[cfg(test)]
    pub(crate) fn isolated_benchmark(directory: &Path) -> Result<Self> {
        let mut store = Self::open(directory)?;
        store.temporary_plan = Some(tempfile::tempdir()?);
        Ok(store)
    }

    fn separate_store(&self, directory: &Path) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let storage = directory.join("storage");
        if storage.try_exists()? {
            let model = self.directory.join("storage").metadata()?;
            let plan = storage.metadata()?;
            ensure!(
                (model.dev(), model.ino()) != (plan.dev(), plan.ino()),
                "execution plan must be separate from the model store"
            );
        }
        Self::open(directory)
    }

    pub(crate) fn private_plan(&self) -> Result<Option<Self>> {
        #[cfg(test)]
        if let Some(directory) = &self.temporary_plan {
            return Self::open(directory.path()).map(Some);
        }
        std::env::var_os("DEEPX_INFER_PROJECTION_STORE")
            .map(|path| self.separate_store(Path::new(&path)))
            .transpose()
    }

    pub fn publish_block(
        &mut self,
        key: String,
        mapping: &DeviceMapping,
        retained_blocks: usize,
    ) -> Result<()> {
        while self.published_blocks.len() >= retained_blocks {
            let oldest = self.published_blocks.pop_front().unwrap();
            self.invalidate(&oldest)?;
        }
        mapping.publish_typed(self, &key, &format!("[{}]float32", mapping.elements()))?;
        self.published_blocks.push_back(key);
        Ok(())
    }

    pub(super) fn try_lock(&self, name: &str) -> Result<File> {
        let file = lock_file(&self.directory, name)?;
        file.try_lock()?;
        Ok(file)
    }

    pub fn lock(&self, name: &str) -> Result<File> {
        exclusive(&self.directory, name)
    }

    pub(super) fn resolve(&self, key: &str) -> Result<Option<usize>> {
        let name = CString::new(key)?;
        let mut offset = 0;
        let status = unsafe {
            kvspaceResolveOffset(
                self.handle.as_ptr(),
                name.as_ptr(),
                ptr::null(),
                &mut offset,
            )
        };
        match status {
            0 => Ok(Some(offset as usize)),
            -2 => Ok(None),
            _ => anyhow::bail!("resolve {key} returned {status}"),
        }
    }

    pub fn contains(&mut self, key: &str) -> Result<bool> {
        Ok(self.resolve(key)?.is_some())
    }

    fn body(&self, key: &str) -> Result<(*mut u8, usize)> {
        let offset = self
            .resolve(key)?
            .with_context(|| format!("missing {key}"))?;
        let header = self.base.as_ptr().wrapping_add(offset);
        ensure!(
            unsafe { *header.add(10) } == 0,
            "expected host data for {key}"
        );
        let length = unsafe { header.cast::<u64>().read_unaligned() } as usize;
        ensure!(length <= i32::MAX as usize, "invalid length for {key}");
        Ok((header.wrapping_add(16), length))
    }

    pub(crate) fn bind_body(&self, key: &str) -> Result<NonNull<[u8]>> {
        let (body, length) = self.body(key)?;
        Ok(NonNull::slice_from_raw_parts(
            NonNull::new(body).unwrap(),
            length,
        ))
    }

    pub fn weight_page(&self, name: &str, page: usize) -> Result<&[u8]> {
        let mut weights = self.weight_pages.borrow_mut();
        let address = match weights.get(name).and_then(|pages| pages.get(&page)) {
            Some(&address) => address,
            None => {
                let address = self.bind_body(&format!("/weights/{name}/{page}"))?;
                weights
                    .entry(name.to_owned())
                    .or_default()
                    .insert(page, address);
                address
            }
        };
        Ok(unsafe { address.as_ref() })
    }

    pub fn read(&mut self, key: &str) -> Result<&[u8]> {
        let (body, length) = self.body(key)?;
        Ok(unsafe { std::slice::from_raw_parts(body, length) })
    }

    pub(super) fn existing_mut(&mut self, key: &str, expected: usize) -> Result<&mut [u8]> {
        let (body, length) = self.body(key)?;
        ensure!(length == expected, "invalid size for {key}");
        Ok(unsafe { std::slice::from_raw_parts_mut(body, length) })
    }

    pub(crate) fn allocate_typed(
        &mut self,
        key: &str,
        length: usize,
        langtype: &str,
    ) -> Result<&mut [u8]> {
        let attributes = langtype_attribute(langtype, length)?;
        self.forget_weight(key);
        ensure!(
            length <= i32::MAX as usize - 16 - attributes.len(),
            "{key} exceeds one KVSpace value"
        );
        let name = CString::new(key)?;
        let mut offset = 0;
        let status = unsafe {
            kvspaceRealloc(
                self.handle.as_ptr(),
                name.as_ptr(),
                ptr::null(),
                length as u64,
                u16::try_from(attributes.len())? as u64,
                &mut offset,
            )
        };
        ensure!(
            status == 0,
            "allocate {key} ({length} bytes) returned {status}"
        );
        let value = unsafe {
            std::slice::from_raw_parts_mut(
                self.base.as_ptr().add(offset as usize + 16),
                length + attributes.len(),
            )
        };
        let (body, tail) = value.split_at_mut(length);
        tail.copy_from_slice(&attributes);
        Ok(body)
    }

    pub fn invalidate(&mut self, key: &str) -> Result<()> {
        self.forget_weight(key);
        let name = CString::new(key)?;
        let status = unsafe { kvspaceFree(self.handle.as_ptr(), name.as_ptr(), ptr::null()) };
        ensure!(status == 0, "release {key} returned {status}");
        Ok(())
    }

    pub fn children(&self, path: &str) -> Result<Vec<String>> {
        let key = CString::new(path)?;
        let list = |buffer: *mut c_char, capacity, length: &mut u32| unsafe {
            kvspaceList(
                self.handle.as_ptr(),
                key.as_ptr(),
                buffer,
                capacity,
                length,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        let mut length = 0;
        match list(ptr::null_mut(), 0, &mut length) {
            -2 => return Ok(Vec::new()),
            0 => (),
            status => anyhow::bail!("list {path} returned {status}"),
        }
        let mut names = vec![0u8; length as usize];
        let status = list(names.as_mut_ptr().cast(), length, &mut length);
        ensure!(status == 0, "list {path} returned {status}");
        Ok(std::str::from_utf8(&names[..length as usize])?
            .split_terminator('\0')
            .map(|name| format!("{path}{name}"))
            .collect())
    }

    pub(super) fn has_children(&self, path: &str) -> Result<bool> {
        let name = CString::new(path)?;
        let mut count = 0;
        let mut maximum_name = 0;
        let status = unsafe {
            kvspaceListlen(
                self.handle.as_ptr(),
                name.as_ptr(),
                &mut count,
                &mut maximum_name,
            )
        };
        match status {
            0 => Ok(count > 0),
            -2 => Ok(false),
            _ => anyhow::bail!("list {path} returned {status}"),
        }
    }

    fn forget_weight(&mut self, key: &str) {
        if let Some((name, _)) = key
            .strip_prefix("/weights/")
            .and_then(|path| path.rsplit_once('/'))
        {
            self.weight_pages.get_mut().remove(name);
        }
    }

    fn forget_weight_pages(&mut self, path: &str) {
        if path.starts_with("/weights/") || "/weights/".starts_with(path) {
            self.weight_pages.get_mut().clear();
        }
    }

    pub(super) fn copy_tree(&mut self, source: &str, destination: &str) -> Result<()> {
        self.forget_weight_pages(destination);
        let source = CString::new(source)?;
        let destination = CString::new(destination)?;
        let status =
            unsafe { kvspaceCpdir(self.handle.as_ptr(), source.as_ptr(), destination.as_ptr()) };
        ensure!(status == 0, "copy subtree returned {status}");
        Ok(())
    }

    pub fn delete_tree(&mut self, path: &str) -> Result<()> {
        self.forget_weight_pages(path);
        let prefix = CString::new(path)?;
        let status = unsafe { kvspaceDeltree(self.handle.as_ptr(), prefix.as_ptr()) };
        ensure!(status == 0, "release subtree returned {status}");
        Ok(())
    }

    pub(crate) fn write_typed(&mut self, key: &str, bytes: &[u8], langtype: &str) -> Result<()> {
        self.allocate_typed(key, bytes.len(), langtype)?
            .copy_from_slice(bytes);
        Ok(())
    }

    pub(crate) fn put_text(&mut self, key: &str, value: &str) -> Result<()> {
        self.write_typed(key, value.as_bytes(), "[]char/utf8")
    }

    pub(crate) fn text(&mut self, key: &str) -> Result<&str> {
        ensure!(
            self.langtype(key)? == "[]char/utf8",
            "expected text at {key}"
        );
        Ok(std::str::from_utf8(self.read(key)?)?)
    }

    pub(crate) fn put<T: Scalar>(&mut self, key: &str, value: T) -> Result<()> {
        self.write_typed(key, bytemuck::bytes_of(&value), T::KIND)
    }

    pub(crate) fn put_slice<T: Scalar>(&mut self, key: &str, values: &[T]) -> Result<()> {
        self.write_typed(
            key,
            bytemuck::cast_slice(values),
            &format!("[{}]{}", values.len(), T::KIND),
        )
    }

    pub fn scalar<T: Scalar>(&mut self, key: &str) -> Result<T> {
        ensure!(
            self.langtype(key)? == T::KIND,
            "expected {} at {key}",
            T::KIND
        );
        bytemuck::checked::try_pod_read_unaligned(self.read(key)?)
            .map_err(|error| anyhow::anyhow!("invalid {key}: {error}"))
    }

    pub(crate) fn array<T: Scalar>(&mut self, key: &str) -> Result<&[T]> {
        let kind = self.langtype(key)?;
        ensure!(
            kind.starts_with('[') && kind.ends_with(&format!("]{}", T::KIND)),
            "expected array of {} at {key}",
            T::KIND
        );
        bytemuck::checked::try_cast_slice(self.read(key)?)
            .map_err(|error| anyhow::anyhow!("invalid {key}: {error}"))
    }

    pub fn langtype(&mut self, key: &str) -> Result<&str> {
        let offset = self
            .resolve(key)?
            .with_context(|| format!("missing {key}"))?;
        let header = self.base.as_ptr().wrapping_add(offset);
        let length = unsafe { header.cast::<u64>().read_unaligned() };
        let attributes = unsafe { header.add(8).cast::<u16>().read_unaligned() };
        let mut value = ptr::null();
        let mut size = 0;
        let status = unsafe {
            kvspaceXvalueGetAttr(
                header,
                16 + length + u64::from(attributes),
                1,
                &mut value,
                &mut size,
            )
        };
        ensure!(status == 0 && size > 0, "missing langtype at {key}");
        Ok(std::str::from_utf8(unsafe {
            std::slice::from_raw_parts(value, usize::from(size))
        })?)
    }
}

fn exclusive(directory: &Path, name: &str) -> Result<File> {
    let file = lock_file(directory, name)?;
    file.lock()?;
    Ok(file)
}

fn lock_file(directory: &Path, name: &str) -> Result<File> {
    ensure!(
        !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')),
        "invalid lock name"
    );
    let file = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join(format!("{name}.lock")))?;
    Ok(file)
}

impl Drop for Store {
    fn drop(&mut self) {
        unsafe { kvspaceClose(self.handle.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_cannot_alias_the_model_store() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let store = Store::open(directory.path())?;
        let alias = directory.path().join("alias");
        std::os::unix::fs::symlink(directory.path(), &alias)?;
        assert!(store.separate_store(&alias).is_err());
        store.separate_store(&directory.path().join("plan"))?;
        Ok(())
    }

    #[test]
    fn langtype_follows_the_binary_body() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let key = "/sessions/one/cache/index/20/0";
        store.allocate_typed(key, 68, "[1,68]uint8")?.fill(5);
        assert_eq!(store.langtype(key)?, "[1,68]uint8");
        for kind in [
            "",
            "json",
            "[67]float8/e8m0",
            "[67]uint8",
            "[1][68]uint8",
            "int32",
        ] {
            assert!(store.allocate_typed(key, 68, kind).is_err());
        }
        assert_eq!(store.read(key)?, &[5; 68]);
        Ok(())
    }

    #[test]
    fn weight_page_addresses_expire_with_their_allocations() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let path = "/weights/embedding/0";
        store.put_slice(path, &[7u8; 32])?;
        let address = store.weight_page("embedding", 0)?.as_ptr();
        store.put_slice("/sessions/sample/cache/tokens", &[4u32; 128])?;
        store.delete_tree("/sessions/sample/")?;
        assert_eq!(store.weight_page("embedding", 0)?.as_ptr(), address);
        assert_eq!(store.weight_pages.borrow().len(), 1);
        store.put_slice(path, &[8u8; 8192])?;
        assert!(store.weight_pages.borrow().is_empty());
        assert_eq!(store.weight_page("embedding", 0)?, &[8; 8192]);
        store.delete_tree("/weights/embedding/")?;
        assert!(store.weight_page("embedding", 0).is_err());
        store.put_slice(path, &[5u8; 16])?;
        assert_eq!(store.weight_page("embedding", 0)?, &[5; 16]);
        store.invalidate(path)?;
        assert!(store.weight_page("embedding", 0).is_err());
        Ok(())
    }
}
