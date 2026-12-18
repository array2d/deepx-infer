use crate::nn::modules::transformer::deepseek;
use crate::storage::Store;
use crate::{
    nn::modules::transformer::Architecture,
    weight::{Source, Weights},
};
use anyhow::{Result, ensure};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::{fs::File, path::Path};

use tokenizers::Tokenizer;

#[derive(Serialize, Deserialize)]
pub struct Catalog {
    pub architecture: Architecture,
    pub weights: Weights,
}

impl Catalog {
    pub(crate) fn publish(
        store: &mut Store,
        architecture: Architecture,
        source: Source<'_>,
        tokenizer: &Path,
    ) -> Result<()> {
        let _guard = publishing(store)?;
        Self::publish_locked(store, architecture, source, tokenizer)
    }

    pub(crate) fn publish_locked(
        store: &mut Store,
        architecture: Architecture,
        source: Source<'_>,
        tokenizer: &Path,
    ) -> Result<()> {
        let tokenizer = std::fs::read(tokenizer)?;
        Tokenizer::from_bytes(&tokenizer).map_err(anyhow::Error::from_boxed)?;
        let catalog = Self {
            architecture,
            weights: source.publish(store)?,
        };
        store.write("/model/tokenizer", &tokenizer)?;
        store.write("/model/config", &serde_json::to_vec(&catalog)?)?;
        crate::inference::configuration::Configuration::publish(store, &catalog.architecture)?;
        store.write("/model/published", &[])
    }

    pub fn load(store: &mut Store) -> Result<(Self, Tokenizer)> {
        let _guard = store.lock("catalog")?;
        ensure!(store.contains("/model/published")?, "no published model");
        let catalog = serde_json::from_slice(store.read("/model/config")?)?;
        let tokenizer = Tokenizer::from_bytes(store.read("/model/tokenizer")?)
            .map_err(anyhow::Error::from_boxed)?;
        Ok((catalog, tokenizer))
    }
}

pub fn publishing(store: &mut Store) -> Result<File> {
    let guard = store.lock("catalog")?;
    ensure!(
        !store.contains("/model/published")?
            && !store.contains(deepseek::CATALOG)?
            && !store.contains(deepseek::READY)?,
        "store already contains immutable weights"
    );
    Ok(guard)
}

pub fn map(path: &Path) -> Result<Mmap> {
    Ok(unsafe { Mmap::map(&File::open(path)?)? })
}
