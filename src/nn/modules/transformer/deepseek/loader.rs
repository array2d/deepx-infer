use super::{
    experts::{COUNT, INTERMEDIATE, WIDTH, partitions},
    parallel,
    structure::Tensor,
};
use crate::{
    catalog,
    storage::cuda_memory,
    storage::{DeviceMapping, Store},
};
use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use safetensors::Dtype;
use std::path::{Path, PathBuf};

pub(super) const SOURCE: &str = "/loader/deepseek/source";

struct Layer<'a> {
    router: &'a [u8],
    bias: &'a [u8],
    routed: Vec<Vec<&'a [u8]>>,
    shared: Vec<&'a [u8]>,
}

fn with_layer<T>(
    store: &mut Store,
    directory: &Path,
    layer: usize,
    consume: impl FnOnce(&mut Store, Layer<'_>) -> Result<T>,
) -> Result<T> {
    let root = format!("/model/deepseek/layers/{layer}/ffn");
    let router = Tensor::read(store, &format!("{root}/gate/weight"))?;
    let file = &router.shard;
    let mapping = catalog::map(&directory.join(file))?;
    let mut read = |name: &str, dtype, shape: &[usize]| {
        let path = format!("{root}/{name}");
        Tensor::read(store, &path)?
            .data(file, &mapping, dtype, shape)
            .with_context(|| path)
    };
    let bias = read("gate/bias", Dtype::F32, &[COUNT])?;
    let mut expert = |name: &str, packed: bool| -> Result<Vec<&[u8]>> {
        let mut parts = Vec::with_capacity(6);
        for (projection, rows, columns) in [
            ("w1", INTERMEDIATE, WIDTH),
            ("w2", WIDTH, INTERMEDIATE),
            ("w3", INTERMEDIATE, WIDTH),
        ] {
            let (dtype, stored, scales) = if packed {
                (Dtype::I8, columns / 2, rows)
            } else {
                (Dtype::F8_E4M3, columns, rows / 32)
            };
            parts.push(read(
                &format!("{name}/{projection}/weight"),
                dtype,
                &[rows, stored],
            )?);
            parts.push(read(
                &format!("{name}/{projection}/scale"),
                Dtype::F8_E8M0,
                &[scales, columns / 32],
            )?);
        }
        Ok(parts)
    };
    let routed = (0..COUNT)
        .map(|index| expert(&format!("experts/{index}"), true))
        .collect::<Result<_>>()?;
    let shared = expert("shared_experts", false)?;
    let router = router.data(file, &mapping, Dtype::BF16, &[COUNT, WIDTH])?;
    consume(
        store,
        Layer {
            router,
            bias,
            routed,
            shared,
        },
    )
}

pub fn publish_bias(store: &mut Store, directory: &Path, layer: usize) -> Result<()> {
    with_layer(store, directory, layer, |store, source| {
        store.write_typed(
            &format!("/weights/deepseek/layers/{layer}/ffn/gate/bias/0"),
            source.bias,
            &format!("[{COUNT}]float32"),
        )
    })
}

pub fn resident(store: &mut Store, only: Option<usize>) -> Result<serde_json::Value> {
    let (devices, layers) = partitions(store, only)?;
    let directory = PathBuf::from(store.text(SOURCE)?);
    let _guard = store.lock("device-weights")?;
    for layer in layers.clone() {
        with_layer(store, &directory, layer, |store, source| {
            for partition in &devices {
                cuda_memory::select(partition.device)?;
                let start = partition.start;
                let end = start + partition.count;
                let bytes = partition.bytes;
                let key = partition.key(layer);
                ensure!(
                    store.open_device_bytes(&key, bytes)?.is_none(),
                    "already resident: {key}"
                );
                let mut mapping = DeviceMapping::allocate_bytes(bytes)?;
                let mut offset = 0;
                for part in source.routed[start..end].iter().flatten() {
                    mapping.upload_bytes(offset, part)?;
                    offset += part.len();
                }
                if start == 0 {
                    for part in &source.shared {
                        mapping.upload_bytes(offset, part)?;
                        offset += part.len();
                    }
                    let router: Vec<_> = source
                        .router
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| Float16E8M7::from_le_bytes([pair[0], pair[1]]).to_f32())
                        .collect();
                    mapping.upload(offset / 4, &router)?;
                    offset += router.len() * 4;
                }
                ensure!(offset == bytes, "expert layout size");
                mapping.publish_typed(store, &key, &format!("[{bytes}]uint8"))?;
            }
            Ok(())
        })?;
    }
    let report: Vec<_> = devices
        .iter()
        .map(|partition| partition.report(layers.len(), 0))
        .collect();
    let projection_bytes = if only.is_none() && store.text(super::READY)? == "text" {
        super::projection::Projections::resident(store, devices[0].device)?
    } else {
        0
    };
    let attention_bytes = if projection_bytes > 0 {
        let placement: Vec<_> = devices.iter().map(|part| part.device).collect();
        cuda_memory::connect(&placement)?;
        parallel::publish(store, &placement, layers.len())?
    } else {
        0
    };
    Ok(
        serde_json::json!({"devices":report,"projection_bytes":projection_bytes,"attention_bytes":attention_bytes}),
    )
}

pub fn attention(store: &mut Store) -> Result<serde_json::Value> {
    let (partitions, layers) = partitions(store, None)?;
    let devices: Vec<_> = partitions.iter().map(|part| part.device).collect();
    let _guard = store.lock("device-weights")?;
    cuda_memory::connect(&devices)?;
    let bytes = parallel::publish(store, &devices, layers.len())?;
    Ok(serde_json::json!({"devices":devices,"attention_bytes":bytes}))
}

pub fn indexer(store: &mut Store) -> Result<serde_json::Value> {
    let device = partitions(store, None)?.0[0].device;
    let _guard = store.lock("device-weights")?;
    let bytes = super::projection::Projections::publish_indexer(store, device)?;
    Ok(serde_json::json!({"device":device,"indexer_bytes":bytes}))
}
