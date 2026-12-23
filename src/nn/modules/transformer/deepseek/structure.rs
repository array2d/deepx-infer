use super::{PLACEMENT, READY, experts, loader};
use crate::{catalog, storage::Store};
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Deserialize, Serialize)]
pub struct Tensor {
    pub shard: String,
    pub offset: usize,
    pub bytes: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn read(store: &mut Store, path: &str) -> Result<Self> {
        Ok(Self {
            shard: store.text(&format!("{path}/shard"))?.to_owned(),
            offset: store.scalar(&format!("{path}/offset"))?,
            bytes: store.scalar(&format!("{path}/bytes"))?,
            dtype: serde_json::from_value(store.text(&format!("{path}/dtype"))?.into())?,
            shape: store.array::<usize>(&format!("{path}/shape"))?.to_vec(),
        })
    }

    pub(super) fn publish(&self, store: &mut Store, path: &str) -> Result<()> {
        store.put_text(&format!("{path}/shard"), &self.shard)?;
        store.put(&format!("{path}/offset"), self.offset)?;
        store.put(&format!("{path}/bytes"), self.bytes)?;
        store.put_text(
            &format!("{path}/dtype"),
            serde_json::to_value(self.dtype)?
                .as_str()
                .context("tensor dtype")?,
        )?;
        store.put_slice(&format!("{path}/shape"), &self.shape)?;
        store.write_typed(path, &[], "lib")
    }

    pub(super) fn publish_page(&self, store: &mut Store, path: &str, bytes: &[u8]) -> Result<()> {
        let kind = match self.dtype {
            Dtype::F32 => "float32",
            Dtype::BF16 => "bfloat16",
            Dtype::F16 => "float16",
            Dtype::I8 => "int8",
            Dtype::U8 => "uint8",
            Dtype::F8_E8M0 => "float8/e8m0",
            Dtype::F8_E4M3 => "float8/e4m3",
            other => anyhow::bail!("unsupported page dtype {other:?} for {path}"),
        };
        let length = bytes.len() * 8 / self.dtype.bitsize();
        let shape = if bytes.len() == self.bytes && !self.shape.is_empty() {
            self.shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        } else {
            length.to_string()
        };
        store.write_typed(path, bytes, &format!("[{shape}]{kind}"))
    }

    pub fn data<'a>(
        &self,
        shard: &str,
        mapping: &'a [u8],
        dtype: Dtype,
        shape: &[usize],
    ) -> Result<&'a [u8]> {
        ensure!(
            self.shard == shard
                && self.dtype == dtype
                && self.shape == shape
                && self.bytes == shape.iter().product::<usize>() * dtype.bitsize() / 8,
            "invalid tensor in {shard} at {}",
            self.offset
        );
        mapping
            .get(self.offset..self.offset + self.bytes)
            .context("tensor exceeds shard")
    }
}

const WEIGHT_BIT: &str = "/loader/deepseek/experts/routed/weightbit";
const ACTIVATION_BIT: &str = "/loader/deepseek/experts/routed/activitebit";

#[derive(Debug, Eq, PartialEq, Clone, Copy, Default)]
pub(crate) enum RoutedPrecision {
    #[default]
    Checkpoint,
    W4A16,
}

impl RoutedPrecision {
    pub(crate) fn new(weight: Option<u8>, activation: Option<u8>) -> Result<Self> {
        match (weight, activation) {
            (None, None) => Ok(Self::Checkpoint),
            (Some(4), Some(16)) => Ok(Self::W4A16),
            _ => anyhow::bail!("routed experts require weightbit=4 and activitebit=16 together"),
        }
    }

    pub(super) fn read(store: &mut Store) -> Result<Self> {
        let mut read = |key| -> Result<Option<u8>> {
            Ok(if store.contains(key)? {
                Some(store.scalar(key)?)
            } else {
                None
            })
        };
        Self::new(read(WEIGHT_BIT)?, read(ACTIVATION_BIT)?)
    }

    fn publish(self, store: &mut Store) -> Result<()> {
        ensure!(
            !store.contains(WEIGHT_BIT)? && !store.contains(ACTIVATION_BIT)?,
            "store already contains routed precision settings"
        );
        if self == Self::W4A16 {
            store.put(WEIGHT_BIT, 4u8)?;
            store.put(ACTIVATION_BIT, 16u8)?;
        }
        Ok(())
    }
}

pub(crate) fn publish(
    store: &mut Store,
    directory: &Path,
    parameters: &Value,
    deployment: Option<crate::inference::configuration::Deployment>,
    precision: RoutedPrecision,
) -> Result<usize> {
    let limits = deployment
        .map(|deployment| {
            deployment.limits(
                parameters["max_position_embeddings"]
                    .as_u64()
                    .context("missing maximum positions")?,
            )
        })
        .transpose()?;
    let complete = limits.is_some();
    let _guard = catalog::publishing(store)?;
    let directory = directory.canonicalize()?;
    ensure!(
        parameters["num_hidden_layers"] == experts::LAYERS
            && parameters["n_routed_experts"] == experts::COUNT
            && parameters["n_shared_experts"] == 1
            && parameters["num_experts_per_tok"] == experts::ACTIVE
            && parameters["hidden_size"] == experts::WIDTH
            && parameters["moe_intermediate_size"] == experts::INTERMEDIATE
            && parameters["scoring_func"] == "sqrtsoftplus"
            && parameters["norm_topk_prob"] == true
            && parameters["routed_scaling_factor"] == 1.5
            && parameters["swiglu_limit"] == 10.0,
        "unsupported DeepSeek expert configuration"
    );
    let count = index_tensors(store, &directory, complete, |name| {
        matches!(
            name.split('.').next(),
            Some("layers" | "embed" | "head" | "norm")
        ) && !name.ends_with(".bias_vl")
    })?;
    for (name, value) in parameters.as_object().unwrap() {
        catalog::fields::publish(store, &format!("/model/deepseek/parameters/{name}"), value)?;
    }
    for layer in 0..experts::LAYERS {
        loader::publish_bias(store, &directory, layer)?;
    }
    // publish_bias validated every routed matrix and scale against the native FP4 layout.
    precision.publish(store)?;
    if let Some(limits) = limits {
        super::publish_tables(store, &directory)?;
        let tensor = Tensor::read(store, "/model/deepseek/embed/weight")?;
        let mapping = catalog::map(&directory.join(&tensor.shard))?;
        let shape = [super::projection::VOCABULARY, experts::WIDTH];
        let mut source = crate::weight::Source::default();
        source.import_matrix(
            tensor.data(&tensor.shard, &mapping, Dtype::BF16, &shape)?,
            "deepseek/embed/weight",
            shape,
            Dtype::BF16,
        )?;
        limits.publish(store)?;
        catalog::Catalog::publish_locked(
            store,
            super::super::Architecture::DeepSeekV41,
            source,
            &directory.join("tokenizer.json"),
        )?;
    }
    super::execution::publish(store)?;
    store.put_slice(PLACEMENT, &[0i32, 1, 2, 3, 4, 5, 6, 7])?;
    store.put_text(
        loader::SOURCE,
        directory.to_str().context("model path must be UTF-8")?,
    )?;
    store.put_text(READY, if complete { "text" } else { "experts" })?;
    Ok(count)
}

pub(super) fn index_tensors(
    store: &mut Store,
    directory: &Path,
    backbone: bool,
    include: impl Fn(&str) -> bool,
) -> Result<usize> {
    ensure!(
        store.children("/model/deepseek/")?.is_empty(),
        "use an empty store for publication"
    );
    let index: Value =
        serde_json::from_slice(&fs::read(directory.join("model.safetensors.index.json"))?)?;
    let mut files = BTreeMap::<&str, Vec<&str>>::new();
    for (name, file) in index["weight_map"]
        .as_object()
        .context("missing weight index")?
    {
        if include(name) {
            let shard = file.as_str().context("missing shard")?;
            ensure!(
                Path::new(shard).file_name() == Some(shard.as_ref()) && !name.contains('/'),
                "invalid tensor path"
            );
            files.entry(shard).or_default().push(name);
        }
    }
    let mut count = 0;
    for (shard, names) in files {
        let mapping = catalog::map(&directory.join(shard))?;
        let (header, metadata) = SafeTensors::read_metadata(&mapping)?;
        let tensors = metadata.tensors();
        for name in names {
            let info = tensors
                .get(name)
                .with_context(|| format!("missing {name}"))?;
            let (begin, end) = info.data_offsets;
            let tensor = Tensor {
                shard: shard.to_owned(),
                offset: 8 + header + begin,
                bytes: end - begin,
                dtype: info.dtype,
                shape: info.shape.clone(),
            };
            let path = name.replace('.', "/");
            let key = format!("/model/deepseek/{path}");
            if backbone
                && name != "embed.weight"
                && !name.contains(".ffn.")
                && !name.contains(".engram.")
            {
                let data = tensor.data(shard, &mapping, tensor.dtype, &tensor.shape)?;
                for (page, bytes) in data.chunks(crate::weight::PAGE_BYTES).enumerate() {
                    tensor.publish_page(
                        store,
                        &format!("/weights/deepseek/{path}/{page}"),
                        bytes,
                    )?;
                }
            }
            tensor.publish(store, &key)?;
            count += 1;
        }
    }
    Ok(count)
}

pub fn inspect(store: &mut Store, path: &str) -> Result<Value> {
    let _guard = store.lock("catalog")?;
    if matches!(path, WEIGHT_BIT | ACTIVATION_BIT) {
        ensure!(store.contains(READY)?, "missing DeepSeek model tree");
        return Ok(store.scalar::<u8>(path)?.into());
    }
    ensure!(
        store.contains(READY)? && path.starts_with("/model/deepseek/"),
        "missing DeepSeek model tree"
    );
    if path.ends_with('/') {
        let mut children = store.children(path)?;
        children.sort();
        Ok(serde_json::to_value(children)?)
    } else {
        catalog::fields::read(store, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_precision_is_optional_typed_and_paired() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        RoutedPrecision::Checkpoint.publish(&mut store)?;
        assert_eq!(
            RoutedPrecision::read(&mut store)?,
            RoutedPrecision::Checkpoint
        );
        RoutedPrecision::new(Some(4), Some(16))?.publish(&mut store)?;
        drop(store);
        let mut store = Store::open(directory.path())?;
        assert_eq!(store.scalar::<u8>(WEIGHT_BIT)?, 4);
        assert_eq!(store.scalar::<u8>(ACTIVATION_BIT)?, 16);
        assert_eq!(RoutedPrecision::read(&mut store)?, RoutedPrecision::W4A16);
        assert!(RoutedPrecision::Checkpoint.publish(&mut store).is_err());
        assert!(inspect(&mut store, WEIGHT_BIT).is_err());
        store.put_text(READY, "experts")?;
        assert_eq!(inspect(&mut store, WEIGHT_BIT)?, 4);
        assert_eq!(inspect(&mut store, ACTIVATION_BIT)?, 16);
        assert!(inspect(&mut store, loader::SOURCE).is_err());
        store.put(WEIGHT_BIT, 8u8)?;
        assert!(RoutedPrecision::read(&mut store).is_err());
        store.put(WEIGHT_BIT, 4u32)?;
        assert!(RoutedPrecision::read(&mut store).is_err());
        assert!(RoutedPrecision::new(Some(4), None).is_err());
        assert!(RoutedPrecision::new(None, Some(16)).is_err());
        assert!(RoutedPrecision::new(Some(4), Some(8)).is_err());
        Ok(())
    }

    #[test]
    fn scale_pages_preserve_exponent_encoding() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let scale = Tensor {
            shard: "layer".into(),
            offset: 0,
            bytes: 4,
            dtype: Dtype::F8_E8M0,
            shape: vec![2, 2],
        };
        let data = [0, 127, 128, 255];
        let key = "/weights/deepseek/layers/0/attn/wq_b/scale/0";
        scale.publish_page(&mut store, key, &data)?;
        assert_eq!(store.langtype(key)?, "[2,2]float8/e8m0");
        assert_eq!(store.read(key)?, data);
        scale.publish_page(&mut store, key, &data[..2])?;
        assert_eq!(store.langtype(key)?, "[2]float8/e8m0");
        assert_eq!(store.read(key)?, &data[..2]);
        Ok(())
    }

    #[test]
    fn lookup_uses_the_published_range_and_shape() -> Result<()> {
        let tensor = Tensor {
            shard: "layer".into(),
            offset: 4,
            bytes: 4,
            dtype: Dtype::I8,
            shape: vec![2, 2],
        };
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let key = "/model/deepseek/layers/0/ffn/gate/weight";
        tensor.publish(&mut store, key)?;
        store.put_text(READY, "experts")?;
        assert_eq!(inspect(&mut store, key)?, serde_json::to_value(&tensor)?);
        let tensor = Tensor::read(&mut store, key)?;
        let data = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            tensor.data("layer", &data, Dtype::I8, &[2, 2])?,
            &[5, 6, 7, 8]
        );
        assert!(tensor.data("other", &data, Dtype::I8, &[2, 2]).is_err());
        assert!(tensor.data("layer", &data, Dtype::I8, &[4, 1]).is_err());
        assert!(
            tensor
                .data("layer", &data, Dtype::F8_E8M0, &[2, 2])
                .is_err()
        );
        assert!(
            tensor
                .data("layer", &data[..7], Dtype::I8, &[2, 2])
                .is_err()
        );
        Ok(())
    }
}
