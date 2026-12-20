mod attention;
pub(crate) use attention::{HEAD, PAIRED_WIDTH};
pub(crate) use projection::SOURCES;
mod computation;
pub mod dspark;
pub mod engram;
pub mod execution;
pub mod experts;
pub(crate) mod index;
mod indexer;
#[cfg(test)]
pub(crate) use {attention::cache_shared, indexer::select_index_history};
pub mod loader;
mod mixing;
mod parallel;
mod projection;
pub mod structure;
pub(super) mod text;
mod vocabulary;
#[cfg(test)]
pub(crate) use text::Decoder;

use crate::{
    storage::Store,
    weight::{Source, Weights},
};
use anyhow::Result;
use half::bf16 as Float16E8M7;
use safetensors::Dtype;
use std::path::Path;

pub const READY: &str = "/model/deepseek/ready";
pub const PLACEMENT: &str = "/inference/device/expert_placement";
pub const SHARED_HISTORY_PLAN: &str = "/execution/graphs/attention/history/shared/minimum_batch";
pub const SHARED_HISTORY_MINIMUM: &str = "/inference/device/attention/history/shared/minimum_batch";
pub const REDUCTION_ORDER: &str = "/inference/device/reductions/float32/e8m23/order";

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionOrder {
    Ordered,
    Parallel,
}

pub fn shared_history_minimum(store: &mut Store) -> Result<std::num::NonZeroU32> {
    if !store.contains(SHARED_HISTORY_MINIMUM)? {
        store.write(SHARED_HISTORY_MINIMUM, b"4")?;
    }
    Ok(serde_json::from_slice(store.read(SHARED_HISTORY_MINIMUM)?)?)
}

pub fn reduction_order(store: &mut Store) -> Result<ReductionOrder> {
    if !store.contains(REDUCTION_ORDER)? {
        store.write(REDUCTION_ORDER, br#""ordered""#)?;
    }
    Ok(serde_json::from_slice(store.read(REDUCTION_ORDER)?)?)
}

pub const PARALLEL_VOCABULARY: &str = "/inference/device/projections/vocabulary/parallel";

fn graph_setting<T: serde::Serialize>(
    store: &mut Store,
    key: &str,
    read: fn(&mut Store) -> Result<T>,
) -> Result<T> {
    let mut private = store.private_plan()?;
    let value = {
        let _guard = store.lock("inference")?;
        read(store)?
    };
    let plan = private.as_mut().unwrap_or(store);
    let _guard = plan.lock("inference")?;
    plan.write(key, &serde_json::to_vec(&value)?)?;
    Ok(value)
}

pub(super) fn parallel_vocabulary(store: &mut Store) -> Result<bool> {
    let mut private = store.private_plan()?;
    let store = private.as_mut().unwrap_or(store);
    let _guard = store.lock("inference")?;
    Ok(store.contains(PARALLEL_VOCABULARY)? && store.read(PARALLEL_VOCABULARY)? == [1])
}

pub fn configure(store: &mut Store, path: &str, value: &str) -> Result<()> {
    let _guard = store.lock("inference")?;
    match path {
        PARALLEL_VOCABULARY | experts::RELOCATE => {
            let parallel = value.parse::<bool>()?;
            store.allocate_typed(path, 1, "bool")?[0] = u8::from(parallel);
            Ok(())
        }
        experts::REPLICAS | experts::INTERVAL | experts::SHARED_MINIMUM => {
            experts::configure(store, path, value)
        }
        SHARED_HISTORY_MINIMUM => {
            let minimum = value.parse::<std::num::NonZeroU32>()?;
            store.write(path, &serde_json::to_vec(&minimum)?)
        }
        REDUCTION_ORDER => {
            let order: ReductionOrder = serde_json::from_value(value.into())?;
            store.write(path, &serde_json::to_vec(&order)?)
        }
        PLACEMENT => store.write(
            path,
            &serde_json::to_vec(&experts::placement(value.as_bytes())?)?,
        ),
        crate::nn::linear::float8::MINIMUM => crate::nn::linear::float8::configure(store, value),
        _ => anyhow::bail!("unknown DeepSeek setting {path}"),
    }
}

pub const CATALOG: &str = "/model/engram/weights";
const TOKEN_MAP: &str = "/model/engram/token_map";

pub fn publish(store: &mut Store, directory: &Path) -> Result<()> {
    let _guard = crate::catalog::publishing(store)?;
    structure::index_tensors(store, directory, false, |name| {
        name.starts_with("layers.") && name.contains(".engram.")
    })?;
    publish_tables(store, directory)
}

fn publish_tables(store: &mut Store, directory: &Path) -> Result<()> {
    let mapping = engram::token_map(&directory.join("tokenizer.json"))?;
    let mut shards = Vec::new();
    for layer in engram::LAYERS {
        let file = structure::Tensor::read(
            store,
            &format!("/model/deepseek/layers/{layer}/engram/embed/weight"),
        )?
        .shard;
        let mapping = crate::catalog::map(&directory.join(&file))?;
        shards.push((file, mapping));
    }
    let mut source = Source::default();
    for ((layer, rows), (file, shard)) in engram::LAYERS.into_iter().zip(engram::ROWS).zip(&shards)
    {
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
            let key = format!(
                "/model/deepseek/layers/{layer}/engram/{}",
                name.replace('.', "/")
            );
            let tensor = structure::Tensor::read(store, &key)?;
            source.import_matrix(
                tensor.data(file, shard, dtype, &shape)?,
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

#[test]
fn benchmark_keeps_device_and_graph_plans_private() -> Result<()> {
    use crate::nn::linear::float8;
    let directory = tempfile::tempdir()?;
    let mut model = Store::isolated_benchmark(directory.path())?;
    configure(&mut model, SHARED_HISTORY_MINIMUM, "9")?;
    model.write(SHARED_HISTORY_PLAN, b"4")?;
    model.write("/execution/devices", b"resident")?;
    float8::bind(&mut model, &[0])?;
    graph_setting(&mut model, SHARED_HISTORY_PLAN, shared_history_minimum)?;
    let mut plan = model.private_plan()?.unwrap();
    assert_eq!(plan.read(SHARED_HISTORY_PLAN)?, b"9");
    assert_ne!(plan.read("/execution/devices")?, b"resident");
    assert_eq!(model.read(SHARED_HISTORY_PLAN)?, b"4");
    assert_eq!(model.read("/execution/devices")?, b"resident");
    assert!(!model.contains(float8::MINIMUM)?);
    Ok(())
}
