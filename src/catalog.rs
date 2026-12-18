use crate::model::deepseek;
use crate::storage::Store;
use crate::{
    model::{Architecture, qwen2, qwen4},
    weight::{self, Source, Weights},
};
use anyhow::{Result, ensure};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    path::Path,
};

use tokenizers::Tokenizer;

#[derive(Serialize, Deserialize)]
pub struct Catalog {
    pub architecture: Architecture,
    pub weights: Weights,
}

impl Catalog {
    fn publish(
        store: &mut Store,
        architecture: Architecture,
        source: Source<'_>,
        tokenizer: &Path,
    ) -> Result<()> {
        let _guard = publishing(store)?;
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

pub fn publish_qwen2(store: &mut Store, directory: &Path) -> Result<()> {
    let parameters: qwen2::Parameters =
        serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
    let mapping = map(&directory.join("model.safetensors"))?;
    let source = weight::safe_tensors::parse(&mapping)?;
    parameters.validate(&source)?;
    Catalog::publish(
        store,
        Architecture::Qwen2(parameters),
        source,
        &directory.join("tokenizer.json"),
    )
}

pub fn publish_qwen4(store: &mut Store, tokenizer: &Path, first: &str, second: &str) -> Result<()> {
    let shards = [map(Path::new(first))?, map(Path::new(second))?];
    let mut metadata = Default::default();
    let mut source = Source::default();
    for shard in &shards {
        weight::gguf::parse(shard, &mut source, &mut metadata)?;
    }
    let parameters = qwen4::Parameters::parse(&metadata, &source)?;
    Catalog::publish(
        store,
        Architecture::Qwen4(Box::new(parameters)),
        source,
        tokenizer,
    )
}
