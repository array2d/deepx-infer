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
        Ok(serde_json::from_slice(store.read(path)?)?)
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

pub fn publish(
    store: &mut Store,
    directory: &Path,
    parameters: &Value,
    complete: bool,
) -> Result<usize> {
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
        store.write(
            &format!("/model/deepseek/parameters/{name}"),
            &serde_json::to_vec(value)?,
        )?;
    }
    for layer in 0..experts::LAYERS {
        loader::publish_bias(store, &directory, layer)?;
    }
    if complete {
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
        catalog::Catalog::publish_locked(
            store,
            super::super::Architecture::DeepSeekV41,
            source,
            &directory.join("tokenizer.json"),
        )?;
    }
    super::execution::publish(store)?;
    store.write(PLACEMENT, b"[0,1,2,3,4,5,6,7]")?;
    store.write(loader::SOURCE, &serde_json::to_vec(&directory)?)?;
    store.write(
        READY,
        if complete {
            b"\"text\""
        } else {
            b"\"experts\""
        },
    )?;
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
                    store.write(&format!("/weights/deepseek/{path}/{page}"), bytes)?;
                }
            }
            store.write(&key, &serde_json::to_vec(&tensor)?)?;
            count += 1;
        }
    }
    Ok(count)
}

pub fn inspect(store: &mut Store, path: &str) -> Result<Value> {
    let _guard = store.lock("catalog")?;
    ensure!(
        store.contains(READY)? && path.starts_with("/model/deepseek/"),
        "missing DeepSeek model tree"
    );
    if path.ends_with('/') {
        let mut children = store.children(path)?;
        children.sort();
        Ok(serde_json::to_value(children)?)
    } else {
        Ok(serde_json::from_slice(store.read(path)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_uses_the_published_range_and_shape() -> Result<()> {
        let tensor = Tensor {
            shard: "layer".into(),
            offset: 4,
            bytes: 4,
            dtype: Dtype::I8,
            shape: vec![2, 2],
        };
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
