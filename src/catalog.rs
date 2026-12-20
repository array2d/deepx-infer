pub(crate) mod fields;
mod tokenizer;
use crate::nn::modules::transformer::deepseek;
use crate::storage::Store;
use crate::{
    nn::modules::transformer::Architecture,
    weight::{Source, Weights},
};
use anyhow::{Result, ensure};
use memmap2::Mmap;

use std::{fs::File, path::Path};

use tokenizers::Tokenizer;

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
        tokenizer::publish(store, tokenizer)?;
        let weights = source.publish(store)?;
        weights.publish_catalog(store, "/model/weights")?;
        fields::publish(
            store,
            "/model/config",
            &serde_json::to_value(&architecture)?,
        )?;
        crate::inference::configuration::Configuration::publish(store, &architecture)?;
        store.put("/model/published", true)
    }

    pub fn load(store: &mut Store) -> Result<(Self, Tokenizer)> {
        let _guard = store.lock("catalog")?;
        ensure!(store.contains("/model/published")?, "no published model");
        let architecture = serde_json::from_value(fields::read(store, "/model/config")?)?;
        let weights = Weights::load_catalog(store, "/model/weights")?;
        Ok((
            Self {
                architecture,
                weights,
            },
            tokenizer::load(store)?,
        ))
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
