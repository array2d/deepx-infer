use anyhow::{Context, Result, ensure};
use std::ffi::{CString, c_char, c_int, c_void};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};

unsafe extern "C" {
    fn kvspaceConnect(address: *const c_char) -> *mut c_void;
    fn kvspaceFree(handle: *mut c_void, key: *const c_char) -> c_int;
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
        length: u64,
        attributes: u64,
        offset: *mut u64,
    ) -> c_int;
}

pub struct Store {
    handle: NonNull<c_void>,
    base: NonNull<u8>,
    directory: PathBuf,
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
        })
    }

    pub fn lock(&self, name: &str) -> Result<File> {
        exclusive(&self.directory, name)
    }

    fn resolve(&mut self, key: &str) -> Result<Option<usize>> {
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

    pub fn read(&mut self, key: &str) -> Result<&[u8]> {
        let offset = self
            .resolve(key)?
            .with_context(|| format!("missing {key}"))?;
        let header = self.base.as_ptr().wrapping_add(offset);
        let length = unsafe { header.cast::<u64>().read_unaligned() } as usize;
        ensure!(length <= i32::MAX as usize, "invalid length for {key}");
        Ok(unsafe { std::slice::from_raw_parts(header.add(16), length) })
    }

    pub fn allocate(&mut self, key: &str, length: usize) -> Result<&mut [u8]> {
        ensure!(
            length <= i32::MAX as usize - 16,
            "{key} exceeds one KVSpace value"
        );
        let name = CString::new(key)?;
        let mut offset = 0;
        let status = unsafe {
            kvspaceRealloc(
                self.handle.as_ptr(),
                name.as_ptr(),
                length as u64,
                0,
                &mut offset,
            )
        };
        ensure!(
            status == 0,
            "allocate {key} ({length} bytes) returned {status}"
        );
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.base.as_ptr().add(offset as usize + 16), length)
        })
    }

    pub fn invalidate(&mut self, key: &str) -> Result<()> {
        let name = CString::new(key)?;
        let status = unsafe { kvspaceFree(self.handle.as_ptr(), name.as_ptr()) };
        ensure!(status == 0, "release {key} returned {status}");
        Ok(())
    }

    pub fn release_session(&mut self, name: &str) -> Result<()> {
        ensure!(!name.is_empty() && name.len() <= 100, "invalid session");
        let _guard = self.lock(&format!("session-{name}"))?;
        let prefix = CString::new(format!("/sessions/{name}/"))?;
        let status = unsafe { kvspaceDeltree(self.handle.as_ptr(), prefix.as_ptr()) };
        ensure!(status == 0, "release session returned {status}");
        Ok(())
    }

    pub fn write(&mut self, key: &str, bytes: &[u8]) -> Result<()> {
        self.allocate(key, bytes.len())?.copy_from_slice(bytes);
        Ok(())
    }
}

fn exclusive(directory: &Path, name: &str) -> Result<File> {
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
    file.lock()?;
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
    fn release_is_scoped_to_one_session() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        store.write("/sessions/example/0/0", &[5; 8192])?;
        store.write("/sessions/example2/0/0", &[3; 8192])?;
        store.write("/weights/embedding", &[7; 8192])?;
        assert!(store.release_session("").is_err());
        assert!(store.release_session("../weights").is_err());
        store.release_session("example")?;
        assert!(!store.contains("/sessions/example/0/0")?);
        assert_eq!(store.read("/sessions/example2/0/0")?, &[3; 8192]);
        assert_eq!(store.read("/weights/embedding")?, &[7; 8192]);
        Ok(())
    }
}
