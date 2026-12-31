use super::{DeviceHistory, PAGE_ROWS, Restoration, SessionLock, Store};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};

pub(super) type PageHash = [u8; 32];

pub(super) fn directory(hash: &PageHash) -> String {
    use std::fmt::Write;
    let mut path = String::from("/prefixes/");
    for byte in hash {
        write!(&mut path, "{byte:02x}").unwrap();
    }
    path
}

impl super::Layout {
    pub(super) fn checkpoint_root(self) -> PageHash {
        Sha256::digest(self.page_type()).into()
    }
}

fn chain(parent: PageHash, tokens: &[u32]) -> impl Iterator<Item = (PageHash, &[u32; PAGE_ROWS])> {
    tokens
        .as_chunks::<PAGE_ROWS>()
        .0
        .iter()
        .scan(parent, |parent, block| {
            let mut digest = Sha256::new();
            digest.update(*parent);
            for token in block {
                digest.update(token.to_le_bytes());
            }
            *parent = digest.finalize().into();
            Some((*parent, block))
        })
}

pub(super) fn published(store: &mut Store, path: &str, block: &[u32]) -> Result<bool> {
    let key = format!("{path}/tokens");
    if !store.contains(&key)? {
        return Ok(false);
    }
    ensure!(
        store.array::<u32>(&key)? == block,
        "prefix token mismatch at {path}"
    );
    Ok(true)
}

impl SessionLock {
    fn manifest(&self) -> String {
        format!("/sessions/{}/prefixes", self.name)
    }

    pub(super) fn owned(&self, store: &mut Store) -> Result<Vec<PageHash>> {
        let key = self.manifest();
        if !store.contains(&key)? {
            return Ok(Vec::new());
        }
        Ok(bytemuck::cast_slice(store.array::<u8>(&key)?).to_vec())
    }

    pub(super) fn replace_owners(
        &self,
        store: &mut Store,
        previous: &[PageHash],
        next: &[PageHash],
    ) -> Result<()> {
        let retained = previous
            .iter()
            .zip(next)
            .take_while(|(left, right)| left == right)
            .count();
        for hash in &previous[retained..] {
            let path = directory(hash);
            let owner = format!("{path}/owners/{}", self.name);
            if store.contains(&owner)? {
                store.invalidate(&owner)?;
            }
            if !store.has_children(&format!("{path}/owners/"))? {
                store.delete_tree(&format!("{path}/"))?;
            }
        }
        if previous != next {
            store.write_typed(
                &self.manifest(),
                bytemuck::cast_slice(next),
                &format!("[{},32]uint8", next.len()),
            )?;
            for hash in &next[retained..] {
                store.put(&format!("{}/owners/{}", directory(hash), self.name), true)?;
            }
        }
        Ok(())
    }

    pub(super) fn release_prefix(&self, store: &mut Store) -> Result<()> {
        let _guard = store.lock("prefixes")?;
        let previous = self.owned(store)?;
        self.replace_owners(store, &previous, &[])
    }

    pub(super) fn inherit_prefix(&self, store: &mut Store, source: &Self) -> Result<()> {
        let _guard = store.lock("prefixes")?;
        let previous = self.owned(store)?;
        let next = source.owned(store)?;
        self.replace_owners(store, &previous, &[])?;
        self.replace_owners(store, &[], &next)
    }

    pub(super) fn match_prefix(
        &self,
        store: &mut Store,
        consumed: &[u32],
        local: usize,
        committed: bool,
    ) -> Result<Vec<PageHash>> {
        let _guard = store.lock("prefixes")?;
        let mut previous = self.owned(store)?;
        if !committed && !previous.is_empty() {
            self.replace_owners(store, &previous, &[])?;
            previous.clear();
        }
        let mut matched = Vec::new();
        for (hash, block) in chain([0; 32], consumed) {
            if !published(store, &directory(&hash), block)? {
                break;
            }
            matched.push(hash);
        }
        ensure!(
            local / PAGE_ROWS <= matched.len(),
            "missing committed prefix"
        );
        let tail = matched.len();
        let pages = format!("{}/pages", self.cache);
        if local <= tail * PAGE_ROWS {
            store.delete_tree(&format!("{pages}/"))?;
        } else if let Some(hash) = previous.get(tail) {
            store.delete_tree(&format!("{pages}/"))?;
            store.copy_tree(
                &format!("{}/layers/", directory(hash)),
                &format!("{pages}/{tail}/"),
            )?;
        }
        self.replace_owners(store, &previous, &matched)?;
        Ok(matched)
    }

    pub(super) fn publish_prefix(
        &self,
        store: &mut Store,
        tokens: &[u32],
        shared: &mut Vec<PageHash>,
        history: &DeviceHistory,
        layout: super::Layout,
    ) -> Result<usize> {
        let start = shared.len();
        if tokens.len() / PAGE_ROWS == start {
            return Ok(0);
        }
        let parent = shared
            .last()
            .copied()
            .unwrap_or_else(|| match layout.restoration {
                Restoration::CommonPrefix => [0; 32],
                Restoration::Checkpoint { .. } => layout.checkpoint_root(),
                Restoration::Indexed { .. } => unreachable!(),
            });
        let blocks = &tokens[start * PAGE_ROWS..];
        let mut next = shared.to_vec();
        next.extend(chain(parent, blocks).map(|(hash, _)| hash));
        let _guard = store.lock("prefixes")?;
        self.replace_owners(store, shared, &next)?;
        let mut created = 0;
        for (page, hash) in next.iter().enumerate().skip(start) {
            let block = &tokens[page * PAGE_ROWS..(page + 1) * PAGE_ROWS];
            let path = directory(hash);
            let private = format!("{}/pages/{page}/", self.cache);
            if !published(store, &path, block)? {
                if matches!(layout.restoration, Restoration::CommonPrefix) {
                    store.copy_tree(&private, &format!("{path}/layers/"))?;
                }
                let key = format!("{path}/device");
                if store.contains(&key)? {
                    store.invalidate(&key)?;
                }
                history.pages[page].publish_typed(store, &key, &layout.page_type())?;
                store.put_slice(&format!("{path}/tokens"), block)?;
                created += 1;
            }
            if matches!(layout.restoration, Restoration::CommonPrefix) {
                store.delete_tree(&private)?;
            }
        }

        *shared = next;
        Ok(created)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::session::{Layout, Restoration, Session, fork, release};

    const LAYOUT: Layout = Layout {
        layers: 1,
        stride: 128,
        element: crate::storage::session::CacheElement::Float32E8M23,
        restoration: Restoration::CommonPrefix,
    };

    fn fill(store: &mut Store, mut session: Session, tokens: &[u32]) -> Result<usize> {
        for &token in &tokens[session.position()..] {
            session.append(store, 0, &[token as f32; 128])?;
            session.advance(token);
        }
        Ok(session.commit(store)?.published_pages)
    }

    #[test]
    fn late_requests_can_read_only_verified_pages() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut writer = Store::open(directory.path())?;
        let mut reader = Store::open(directory.path())?;
        let prompt = [7; PAGE_ROWS + 2];
        let mut active = Session::start(&mut writer, "active", &prompt, 132, LAYOUT, true)?;
        assert!(Session::start(&mut reader, "active", &prompt, 132, LAYOUT, true).is_err());
        for _ in 0..PAGE_ROWS - 2 {
            active.append(&mut writer, 0, &[7.; 128])?;
            active.advance(7);
        }
        active.begin_verification();
        for token in [7, 9, 9] {
            active
                .history
                .upload(0, active.position(), &[token as f32; 128])?;
            active.advance_device(&[token]);
        }
        assert!(active.publish_completed(&mut writer).is_err());
        active.accept(PAGE_ROWS - 1);
        active.publish_completed(&mut writer)?;
        assert!(writer.children("/prefixes/")?.is_empty());
        active.history.upload(0, active.position(), &[7.; 128])?;
        active.advance_device(&[7]);
        active.publish_completed(&mut writer)?;
        let late = Session::start(&mut reader, "late", &prompt, 132, LAYOUT, true)?;
        assert_eq!(late.position(), PAGE_ROWS);
        assert_eq!(late.activity.device_page_hits, 1);
        assert_eq!(active.commit(&mut writer)?.published_pages, 1);
        release(&mut writer, "active")?;
        late.commit(&mut reader)?;
        release(&mut reader, "late")?;
        assert!(writer.children("/prefixes/")?.is_empty());
        Ok(())
    }

    #[test]
    fn independent_publishers_converge_and_release_last_owner() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let mut first = Store::open(temporary.path())?;
        let mut second = Store::open(temporary.path())?;
        let tokens = [1; PAGE_ROWS];
        let path = "/prefixes/0763f150206acd84ee1e742794bd3f622e4571579b8132a6c73ac6f2fcf1519b/layers/values";
        let left = Session::start(&mut first, "left", &tokens, 129, LAYOUT, true)?;
        let right = Session::start(&mut second, "right", &tokens, 129, LAYOUT, true)?;
        assert_eq!(fill(&mut first, left, &tokens)?, 1);
        let offset = first.resolve(path)?.unwrap();
        assert_eq!(first.langtype(path)?, "[1,128,128]float32");
        let device_key = path.replace("/layers/values", "/device");
        assert_eq!(first.langtype(&device_key)?, "[96]uint8");
        assert_eq!(
            first.device_resource(&device_key)?.unwrap().1,
            "[1,128,128]float32"
        );
        assert_eq!(fill(&mut second, right, &tokens)?, 0);
        assert_eq!(second.resolve(path)?, Some(offset));
        let shared = Session::start(&mut second, "other", &[1; 129], 129, LAYOUT, true)?;
        assert_eq!(shared.position(), 128);
        assert_eq!(shared.activity.shared_tokens, 128);
        assert_eq!(shared.activity.device_page_hits, 1);
        shared.commit(&mut second)?;
        fork(&mut first, "other", "branch")?;
        for name in ["left", "right", "other", "branch"] {
            assert!(!first.contains(&format!("/sessions/{name}/cache/pages/0/values"))?);
            assert_eq!(first.resolve(path)?, Some(offset));
            release(&mut first, name)?;
        }
        assert_eq!(second.resolve(path)?, None);
        Ok(())
    }

    #[test]
    fn checkpoint_prefixes_separate_storage_types() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let layout = Layout {
            restoration: Restoration::Checkpoint {
                paired_width: 0,
                resident_rows: 256,
            },
            stride: 512,
            ..LAYOUT
        };
        let compact = Layout {
            element: super::super::CacheElement::Float16E8M7,
            ..layout
        };
        let tokens = [7; PAGE_ROWS + 1];
        for (name, format) in [("wide", layout), ("compact", compact)] {
            let mut session =
                Session::start(&mut store, name, &tokens, tokens.len(), format, true)?;
            session.history.pages[0].upload_bytes(0, &vec![0; format.page_bytes(1)])?;
            session.advance_device(&tokens[..PAGE_ROWS]);
            assert_eq!(session.commit(&mut store)?.published_pages, 1);
        }
        assert_eq!(store.children("/prefixes/")?.len(), 2);
        assert!(Session::start(&mut store, "wide", &tokens, tokens.len(), compact, true).is_err());
        for (name, format) in [("wide", layout), ("compact", compact)] {
            let session = Session::start(&mut store, name, &tokens, tokens.len(), format, true)?;
            assert_eq!(session.position(), PAGE_ROWS);
            assert_eq!(session.history.pages[0].bytes(), format.page_bytes(1));
            assert_eq!(session.activity.device_page_hits, 1);
            session.commit(&mut store)?;
        }
        Ok(())
    }

    #[test]
    fn checkpoint_shares_sealed_pages_until_sparse_gather() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let mut first = Store::open(temporary.path())?;
        let mut second = Store::open(temporary.path())?;
        let layout = Layout {
            element: crate::storage::session::CacheElement::Float32E8M23,
            restoration: Restoration::Checkpoint {
                paired_width: 0,
                resident_rows: PAGE_ROWS * 2,
            },
            ..LAYOUT
        };
        let tokens = [3; PAGE_ROWS + 1];
        let original = Session::start(&mut first, "original", &tokens, tokens.len(), layout, true)?;
        fill(&mut first, original, &tokens[..PAGE_ROWS])?;
        fork(&mut first, "original", "branch")?;
        let restored = Session::start(&mut second, "branch", &tokens, tokens.len(), layout, true)?;
        assert_eq!(restored.activity.device_page_hits, 1);
        restored.commit(&mut second)?;
        let sparse = Session::start(&mut second, "branch", &tokens, PAGE_ROWS * 3, layout, true)?;
        assert_eq!(sparse.activity.device_page_hits, 0);
        assert_eq!(sparse.position(), PAGE_ROWS);
        assert!(second.contains("/sessions/branch/cache/pages/0/values")?);
        Ok(())
    }

    #[test]
    fn history_changes_the_next_page_and_rewind_is_private() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let mut store = Store::open(temporary.path())?;
        let tokens = [1; 256];
        let mut changed = tokens;
        changed[0] = 2;
        assert_ne!(
            chain([0; 32], &tokens).nth(1).unwrap().0,
            chain([0; 32], &changed).nth(1).unwrap().0
        );
        let original = Session::start(&mut store, "original", &tokens, 257, LAYOUT, true)?;
        assert_eq!(fill(&mut store, original, &tokens)?, 2);
        let shared = Session::start(&mut store, "other", &[1; 257], 257, LAYOUT, true)?;
        assert_eq!(shared.position(), 256);
        shared.commit(&mut store)?;
        let shorter = Session::start(&mut store, "original", &[1, 1, 9], 3, LAYOUT, true)?;
        assert_eq!(shorter.position(), 2);
        fill(&mut store, shorter, &[1, 1, 9])?;
        let private = store.read("/sessions/original/cache/pages/0/values")?;
        assert_eq!(bytemuck::cast_slice::<_, f32>(private)[256], 9.0);
        let (hash, _) = chain([0; 32], &tokens).next().unwrap();
        let shared = store.read(&format!("{}/layers/values", directory(&hash)))?;
        assert_eq!(bytemuck::cast_slice::<_, f32>(shared)[256], 1.0);
        let unrelated = Session::start(&mut store, "unrelated", &changed, 257, LAYOUT, true)?;
        assert_eq!(unrelated.position(), 0);
        Ok(())
    }
}
