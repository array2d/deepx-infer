mod path;
use super::device_memory::{DeviceAllocation, Handle};
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use std::collections::HashMap;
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
    fn kvspaceClose(handle: *mut c_void);
    fn kvspaceXvalueInProcessAddress(handle: *mut c_void) -> *mut u8;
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
    handle: NonNull<c_void>,
    anchors: HashMap<&'static str, path::Anchor>,
    pub(super) devices: super::device_memory::Publications,
    base: NonNull<u8>,
    directory: PathBuf,
    #[cfg(test)]
    temporary_plan: Option<tempfile::TempDir>,
    weight_pages: RefCell<WeightPages>,
    pub(super) page_pools: HashMap<(i32, usize), super::PagePool>,
    pub(super) prefix_mappings: HashMap<(i32, Handle), Weak<DeviceAllocation>>,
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
        let mut store = Self {
            handle,
            anchors: HashMap::new(),
            devices: Default::default(),
            base,
            directory,
            #[cfg(test)]
            temporary_plan: None,
            weight_pages: RefCell::default(),
            page_pools: HashMap::new(),
            prefix_mappings: HashMap::new(),
        };
        store.anchor_roots()?;
        Ok(store)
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

    pub(super) fn try_lock(&self, name: &str) -> Result<File> {
        let file = lock_file(&self.directory, name)?;
        file.try_lock()?;
        Ok(file)
    }

    pub fn lock(&self, name: &str) -> Result<File> {
        exclusive(&self.directory, name)
    }

    pub fn contains(&mut self, key: &str) -> Result<bool> {
        Ok(self.resolve(key)?.is_some())
    }

    fn body(&self, key: &str) -> Result<(*mut u8, usize)> {
        self.record(key, 0)
    }

    pub(super) fn record(&self, key: &str, storage: u8) -> Result<(*mut u8, usize)> {
        let offset = self
            .resolve(key)?
            .with_context(|| format!("missing {key}"))?;
        self.body_at(key, offset, storage)
    }

    fn body_at(&self, key: &str, offset: usize, storage: u8) -> Result<(*mut u8, usize)> {
        let header = self.base.as_ptr().wrapping_add(offset);
        ensure!(
            unsafe { std::slice::from_raw_parts(header.add(10), 6) } == [storage, 0, 0, 0, 0, 0],
            "invalid xvalue storage or padding at {key}"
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
                let root = format!("/weights/{name}/");
                let (address, length) = self.body_at(&root, self.page_offset(&root, page)?, 0)?;
                let address = NonNull::slice_from_raw_parts(NonNull::new(address).unwrap(), length);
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
        ensure!(
            !Self::device_key(key),
            "device publication required at {key}"
        );
        let attributes = langtype_attribute(langtype, length)?;
        self.allocate_record(key, length, &attributes, 0)
    }

    pub(super) fn allocate_record(
        &mut self,
        key: &str,
        length: usize,
        attributes: &[u8],
        storage: u8,
    ) -> Result<&mut [u8]> {
        self.forget_weight(key);
        ensure!(
            length <= i32::MAX as usize - 16 - attributes.len(),
            "{key} exceeds one KVSpace value"
        );
        let offset = self.reserve(key, length, attributes.len())?;
        let value = unsafe {
            self.base.as_ptr().add(offset + 10).write(storage);
            std::slice::from_raw_parts_mut(
                self.base.as_ptr().add(offset + 16),
                length + attributes.len(),
            )
        };
        let (body, tail) = value.split_at_mut(length);
        tail.copy_from_slice(attributes);
        Ok(body)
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

    pub fn langtype(&self, key: &str) -> Result<&str> {
        self.attribute(key, 1)
    }

    pub(super) fn attribute(&self, key: &str, tag: u8) -> Result<&str> {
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
                tag,
                &mut value,
                &mut size,
            )
        };
        ensure!(status == 0 && size > 0, "missing attribute {tag} at {key}");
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
        if let Err(error) = self.close_publications() {
            eprintln!("close device publications: {error}");
        }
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
