use super::{Handle, Store};
use anyhow::{Context, Result, ensure};
use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr;

const STRING: u32 = 0;
const UNSIGNED_32: u32 = 8;
const SEGMENTS: u32 = 2;
const LITERAL: u32 = 3;

#[repr(C)]
#[derive(Default)]
pub(super) struct Anchor {
    offset: u64,
    epoch: u64,
    depth: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Segment {
    data: *const u8,
    length: u64,
    kind: u32,
    directory: u32,
}

#[repr(C)]
#[derive(Default)]
struct Listing {
    members: *mut Segment,
    member_capacity: u64,
    data: *mut u8,
    data_capacity: u64,
    count: u64,
    bytes: u64,
    maximum: u64,
    generation: u64,
}

unsafe extern "C" {
    fn kvspaceAnchorOf(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        format: u32,
        result: *mut Anchor,
    ) -> c_int;
    fn kvspaceResolveOffset(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        format: u32,
        offset: *mut u64,
    ) -> c_int;
    fn deepxNewXvalue(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        bytes: u32,
        langtype: *const c_char,
    ) -> *mut u8;
    fn deepxServeDeviceResources(store: *mut c_void, handle: *const Handle) -> c_int;
    fn deepxBindDevice(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        handle: *const Handle,
        tensor_type: *const u8,
        tensor_length: u16,
    ) -> c_int;
    fn deepxReadDevice(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        buffer: *mut u64,
        capacity: u64,
        required: *mut u64,
        handle: *mut Handle,
        tensor_type: *mut *const u8,
    ) -> c_int;
    fn kvspaceFree(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        format: u32,
    ) -> c_int;
    fn kvspaceDeleteTree(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        format: u32,
    ) -> c_int;
    fn kvspaceCopyTree(
        store: *mut c_void,
        source: *const c_void,
        source_length: u64,
        source_anchor: *const Anchor,
        source_format: u32,
        target: *const c_void,
        target_length: u64,
        target_anchor: *const Anchor,
        target_format: u32,
    ) -> c_int;
    fn kvspaceListMembers(
        store: *mut c_void,
        key: *const c_void,
        length: u64,
        anchor: *const Anchor,
        format: u32,
        listing: *mut Listing,
    ) -> c_int;
}

pub(super) enum Binding {
    Missing,
    Inline(usize),
    Managed,
}

fn check(status: c_int) -> Result<()> {
    match status {
        0 => Ok(()),
        _ => Err(std::io::Error::from_raw_os_error(-status).into()),
    }
}

struct Key<'a> {
    path: &'a str,
    anchor: Option<&'a Anchor>,
    segments: Vec<Segment>,
    numbers: Vec<u32>,
}

impl Key<'_> {
    fn number(&mut self, number: u32, directory: u32) {
        assert!(self.numbers.len() < self.numbers.capacity());
        self.numbers.push(number.to_le());
        self.segments.push(Segment {
            data: ptr::from_ref(self.numbers.last().unwrap()).cast(),
            length: 4,
            kind: UNSIGNED_32,
            directory,
        });
    }

    fn origin(&self) -> *const Anchor {
        self.anchor.map_or(ptr::null(), ptr::from_ref)
    }

    fn data(&self) -> *const c_void {
        self.segments.as_ptr().cast()
    }

    fn length(&self) -> u64 {
        self.segments.len() as u64
    }

    fn resolve(&self, store: &Store) -> Result<Option<usize>> {
        match self.binding(store)? {
            Binding::Missing => Ok(None),
            Binding::Inline(offset) => Ok(Some(offset)),
            Binding::Managed => anyhow::bail!("managed resource at {}", self.path),
        }
    }

    fn binding(&self, store: &Store) -> Result<Binding> {
        let mut offset = 0;
        match unsafe {
            kvspaceResolveOffset(
                store.handle.as_ptr(),
                self.data(),
                self.length(),
                self.origin(),
                SEGMENTS,
                &mut offset,
            )
        } {
            0 => Ok(Binding::Inline(offset as usize)),
            status if status == -libc::ENOENT => Ok(Binding::Missing),
            status if status == -libc::EPERM => Ok(Binding::Managed),
            status => anyhow::bail!("resolve {} returned {status}", self.path),
        }
    }
}

impl Store {
    pub(super) fn anchor_roots(&mut self) -> Result<()> {
        for name in ["model", "weights", "sessions", "prefixes", "publications"] {
            let path = format!("/{name}/");
            if !self.contains(&path)? {
                self.allocate_typed(&path, 0, "lib")?;
            }
            let mut anchor = Anchor::default();
            let status = unsafe {
                kvspaceAnchorOf(
                    self.handle.as_ptr(),
                    path.as_ptr().cast(),
                    path.len() as u64,
                    ptr::null(),
                    LITERAL,
                    &mut anchor,
                )
            };
            ensure!(status == 0, "anchor {path} returned {status}");
            self.anchors.insert(name, anchor);
        }
        Ok(())
    }

    fn key<'a>(&'a self, path: &'a str) -> Result<Key<'a>> {
        let absolute = path.strip_prefix('/').context("expected absolute key")?;
        let (origin, relative) = absolute.split_once('/').unwrap_or((absolute, ""));
        let anchor = self.anchors.get(origin).filter(|_| !relative.is_empty());
        let suffix = if anchor.is_some() { relative } else { absolute };
        let count = suffix.matches('/').count() + 1;
        let mut key = Key {
            path,
            anchor,
            segments: Vec::with_capacity(count),
            numbers: Vec::with_capacity(count),
        };
        let mut parent = "";
        for piece in suffix.split_inclusive('/') {
            let name = piece.trim_end_matches('/');
            ensure!(!name.is_empty(), "empty key segment in {path}");
            let directory = u32::from(piece.ends_with('/'));
            let indexed = match origin {
                "sessions" => {
                    relative
                        .split_once('/')
                        .is_some_and(|(_, tail)| tail.starts_with("cache/"))
                        && !parent.is_empty()
                }
                "prefixes" => !parent.is_empty() && parent != "owners",
                "weights" | "model" | "device" => true,
                _ => false,
            };
            if indexed
                && (name == "0" || name.as_bytes()[0].is_ascii_digit() && !name.starts_with('0'))
                && let Ok(number) = name.parse::<u32>()
            {
                key.number(number, directory);
            } else {
                key.segments.push(Segment {
                    data: name.as_ptr(),
                    length: name.len() as u64,
                    kind: STRING,
                    directory,
                });
            }
            parent = name;
        }
        Ok(key)
    }

    pub(super) fn page_offset(&self, name: &str, page: usize) -> Result<usize> {
        let mut key = self.key(name)?;
        key.number(page.try_into()?, 0);
        key.resolve(self)?
            .with_context(|| format!("missing page {page} at {name}"))
    }

    pub(in crate::storage) fn resolve(&self, path: &str) -> Result<Option<usize>> {
        self.key(path)?.resolve(self)
    }

    pub(super) fn binding(&self, path: &str) -> Result<Binding> {
        self.key(path)?.binding(self)
    }

    pub(super) fn allocate_record(
        &mut self,
        path: &str,
        length: usize,
        langtype: &str,
    ) -> Result<&mut [u8]> {
        super::validate_langtype(langtype, length)?;
        let langtype = CString::new(langtype)?;
        self.forget_weight(path);
        let key = self.key(path)?;
        let body = unsafe {
            deepxNewXvalue(
                self.handle.as_ptr(),
                key.data(),
                key.length(),
                key.origin(),
                length.try_into()?,
                langtype.as_ptr(),
            )
        };
        ensure!(!body.is_null(), "allocate {path} ({length} bytes) failed");
        Ok(unsafe { std::slice::from_raw_parts_mut(body, length) })
    }

    pub(in crate::storage) fn serve_device_resources(&self, handle: &Handle) -> Result<()> {
        check(unsafe { deepxServeDeviceResources(self.handle.as_ptr(), handle) })
            .context("serve CUDA releases")
    }

    pub(in crate::storage) fn bind_device(
        &mut self,
        path: &str,
        handle: &Handle,
        tensor_type: &str,
    ) -> Result<()> {
        let key = self.key(path)?;
        let status = unsafe {
            deepxBindDevice(
                self.handle.as_ptr(),
                key.data(),
                key.length(),
                key.origin(),
                handle,
                tensor_type.as_ptr(),
                tensor_type.len().try_into()?,
            )
        };
        check(status).with_context(|| format!("bind CUDA allocation at {path}"))
    }

    pub(in crate::storage) fn device_resource(
        &self,
        path: &str,
    ) -> Result<Option<(Handle, String)>> {
        let key = self.key(path)?;
        let mut buffer = Vec::<u64>::with_capacity(32);
        let mut handle = Handle::default();
        let mut tensor = ptr::null();
        let mut required = 0;
        loop {
            let status = unsafe {
                deepxReadDevice(
                    self.handle.as_ptr(),
                    key.data(),
                    key.length(),
                    key.origin(),
                    buffer.as_mut_ptr(),
                    (buffer.capacity() * size_of::<u64>()) as u64,
                    &mut required,
                    &mut handle,
                    &mut tensor,
                )
            };
            match status {
                size if size > 0 => {
                    let bytes = unsafe { std::slice::from_raw_parts(tensor, size as usize) };
                    return Ok(Some((handle, std::str::from_utf8(bytes)?.to_owned())));
                }
                missing if missing == -libc::ENOENT => return Ok(None),
                capacity if capacity == -libc::ENOBUFS => {
                    buffer.try_reserve_exact((required as usize).div_ceil(size_of::<u64>()))?;
                }
                error => {
                    return Err(std::io::Error::from_raw_os_error(-error))
                        .with_context(|| format!("read CUDA allocation at {path}"));
                }
            }
        }
    }

    pub(in crate::storage) fn free_value(&mut self, path: &str) -> Result<()> {
        self.forget_weight(path);
        let key = self.key(path)?;
        let status = unsafe {
            kvspaceFree(
                self.handle.as_ptr(),
                key.data(),
                key.length(),
                key.origin(),
                SEGMENTS,
            )
        };
        check(status).with_context(|| format!("release {path}"))
    }

    pub(in crate::storage) fn copy_tree(&mut self, source: &str, target: &str) -> Result<()> {
        ensure!(
            [source, target].iter().all(|path| path.ends_with('/')
                && path.trim_matches('/').contains('/')
                && !Self::device_tree(path)
                && !path.starts_with("/publications/")),
            "cannot copy device publications"
        );
        self.forget_weight_pages(target);
        let source = self.key(source)?;
        let target = self.key(target)?;
        let status = unsafe {
            kvspaceCopyTree(
                self.handle.as_ptr(),
                source.data(),
                source.length(),
                source.origin(),
                SEGMENTS,
                target.data(),
                target.length(),
                target.origin(),
                SEGMENTS,
            )
        };
        ensure!(status == 0, "copy subtree returned {status}");
        Ok(())
    }

    pub(in crate::storage) fn erase_tree(&mut self, path: &str) -> Result<()> {
        self.forget_weight_pages(path);
        let key = self.key(path)?;
        let status = unsafe {
            kvspaceDeleteTree(
                self.handle.as_ptr(),
                key.data(),
                key.length(),
                key.origin(),
                SEGMENTS,
            )
        };
        check(status).with_context(|| format!("delete {path}"))
    }

    fn list(&self, path: &str, listing: &mut Listing) -> Result<()> {
        let key = self.key(path)?;
        let status = unsafe {
            kvspaceListMembers(
                self.handle.as_ptr(),
                key.data(),
                key.length(),
                key.origin(),
                SEGMENTS,
                listing,
            )
        };
        ensure!(status == 0 || status == -2, "list {path} returned {status}");
        if status == -2 {
            listing.count = 0;
        }
        Ok(())
    }

    pub(in crate::storage) fn has_children(&self, path: &str) -> Result<bool> {
        let mut listing = Listing::default();
        self.list(path, &mut listing)?;
        Ok(listing.count != 0)
    }

    pub fn children(&self, path: &str) -> Result<Vec<String>> {
        let mut listing = Listing::default();
        self.list(path, &mut listing)?;
        if listing.count == 0 {
            return Ok(Vec::new());
        }
        let mut members = vec![Segment::default(); listing.count as usize];
        let mut data = vec![0u8; listing.bytes as usize];
        listing.members = members.as_mut_ptr();
        listing.member_capacity = listing.count;
        listing.data = data.as_mut_ptr();
        listing.data_capacity = listing.bytes;
        self.list(path, &mut listing)?;
        members[..listing.count as usize]
            .iter()
            .map(|part| {
                let bytes = unsafe { std::slice::from_raw_parts(part.data, part.length as usize) };
                let mut result = path.to_owned();
                match part.kind {
                    STRING => result.push_str(std::str::from_utf8(bytes)?),
                    UNSIGNED_32 => {
                        result.push_str(&u32::from_le_bytes(bytes.try_into()?).to_string())
                    }
                    kind => anyhow::bail!("unexpected key type {kind} in {path}"),
                }
                if part.directory != 0 {
                    result.push('/');
                }
                Ok(result)
            })
            .collect()
    }
}

#[test]
fn anchored_paths_match_typed_absolute_keys() -> Result<()> {
    const STRICT: u32 = 4;
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    assert_eq!(store.langtype("/weights/")?, "lib");
    assert!(store.delete_tree("/weights/").is_err());
    for (path, typed) in [
        (
            "/weights/layers/3/table/0",
            "/weights/layers/@uint32:3/table/@uint32:0",
        ),
        ("/model/layers/3/width", "/model/layers/@uint32:3/width"),
        (
            "/sessions/17/cache/index/20/3",
            "/sessions/17/cache/index/@uint32:20/@uint32:3",
        ),
        (
            "/prefixes/99/index/20/3",
            "/prefixes/99/index/@uint32:20/@uint32:3",
        ),
    ] {
        store.put(path, 7u32)?;
        let mut offset = 0;
        let resolve = |text: &str, format, result: &mut u64| unsafe {
            kvspaceResolveOffset(
                store.handle.as_ptr(),
                text.as_ptr().cast(),
                text.len() as u64,
                ptr::null(),
                format,
                result,
            )
        };
        assert_eq!(resolve(typed, STRICT, &mut offset), 0, "{typed}");
        assert_eq!(store.resolve(path)?, Some(offset as usize));
        assert_eq!(resolve(path, LITERAL, &mut offset), -2);
    }
    store.put("/weights/layers/3/table/00", 9u32)?;
    let mut pages = store.children("/weights/layers/3/table/")?;
    pages.sort();
    assert_eq!(
        pages,
        ["/weights/layers/3/table/0", "/weights/layers/3/table/00"]
    );
    assert_eq!(store.weight_page("layers/3/table", 0)?, 7u32.to_le_bytes());
    Ok(())
}
