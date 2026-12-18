pub mod engram;

use crate::{
    storage::Store,
    weight::{Source, Weights},
};
use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use safetensors::{Dtype, SafeTensors};
use std::{fs, path::Path};

pub const CATALOG: &str = "/model/engram/weights";
const TOKEN_MAP: &str = "/model/engram/token_map";

pub fn publish(store: &mut Store, directory: &Path) -> Result<()> {
    let _guard = crate::catalog::publishing(store)?;
    let mapping = engram::token_map(&directory.join("tokenizer.json"))?;
    let index: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join("model.safetensors.index.json"))?)?;
    let mut shards = Vec::new();
    for layer in engram::LAYERS {
        let name = format!("layers.{layer}.engram.embed.weight");
        let file = index["weight_map"][&name]
            .as_str()
            .context("missing Engram shard")?;
        ensure!(
            Path::new(file).file_name() == Some(file.as_ref()),
            "invalid shard path"
        );
        shards.push((file, crate::catalog::map(&directory.join(file))?));
    }
    let mut source = Source::default();
    for ((layer, rows), (file, shard)) in engram::LAYERS.into_iter().zip(engram::ROWS).zip(&shards)
    {
        let archive = SafeTensors::deserialize(shard)?;
        for (name, path, shape, dtype) in [
            (
                "embed.weight",
                "embedding/weight",
                [rows, 256],
                Dtype::F8_E4M3,
            ),
            ("embed.scale", "embedding/scale", [rows, 8], Dtype::F8_E8M0),
            (
                "wkv.weight",
                "projection/weight",
                [25600, 6144],
                Dtype::F8_E4M3,
            ),
            ("wkv.scale", "projection/scale", [800, 192], Dtype::F8_E8M0),
            ("q_weight", "gate/query", [4, 5120], Dtype::BF16),
            ("k_weight", "gate/key", [4, 5120], Dtype::BF16),
        ] {
            let name = format!("layers.{layer}.engram.{name}");
            ensure!(
                index["weight_map"][&name].as_str() == Some(*file),
                "unexpected shard for {name}"
            );
            source.import_matrix(
                &archive,
                &name,
                &format!("layers/{layer}/engram/{path}"),
                shape,
                dtype,
            )?;
        }
    }
    let weights = source.publish(store)?;
    store.write(TOKEN_MAP, bytemuck::cast_slice(&mapping))?;
    store.write(CATALOG, &serde_json::to_vec(&weights)?)
}

pub struct Engram {
    weights: Weights,
    mapping: Vec<u32>,
    history: engram::History,
}

impl Engram {
    pub fn load(store: &mut Store) -> Result<Self> {
        let _guard = store.lock("catalog")?;
        let weights = serde_json::from_slice(store.read(CATALOG)?)?;
        let mapping: Vec<u32> = bytemuck::cast_slice(store.read(TOKEN_MAP)?).to_vec();
        let history = engram::History::new(&mapping);
        Ok(Self {
            weights,
            mapping,
            history,
        })
    }

    pub fn advance(&mut self, token: u32) -> Result<engram::RowNumbers> {
        self.history.advance(&self.mapping, token)
    }

    pub fn lookup(
        &self,
        store: &mut Store,
        layer: usize,
        rows: &[usize; 24],
    ) -> Result<Vec<Float16E8M7>> {
        self.weights
            .gather_scaled(store, &format!("layers/{layer}/engram/embedding"), rows)
    }
}
