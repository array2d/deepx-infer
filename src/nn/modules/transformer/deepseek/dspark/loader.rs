use super::{EXPERTS, INTERMEDIATE, LAYERS, RANK, VOCABULARY, WIDTH};
use crate::{
    catalog,
    storage::{DeviceMapping, Store, cuda_memory},
};
use anyhow::{Result, ensure};
use safetensors::{Dtype, SafeTensors};
use std::{collections::BTreeMap, path::Path};

struct Tensor {
    dtype: Dtype,
    shape: Vec<usize>,
    offset: usize,
}

#[derive(Default)]
struct Layout {
    tensors: BTreeMap<String, Tensor>,
    bytes: usize,
}

impl Layout {
    fn insert(&mut self, name: String, dtype: Dtype, shape: &[usize]) {
        let offset = self.bytes;
        let width = match dtype {
            Dtype::BF16 | Dtype::F32 => 4,
            _ => 1,
        };
        self.bytes += shape.iter().product::<usize>() * width;
        let tensor = Tensor {
            dtype,
            shape: shape.into(),
            offset,
        };
        assert!(self.tensors.insert(name, tensor).is_none());
    }

    fn projection(&mut self, name: String, rows: usize, columns: usize, routed: bool) {
        let (dtype, packed, group) = if routed {
            (Dtype::I8, 2, 1)
        } else {
            (Dtype::F8_E4M3, 1, 32)
        };
        self.insert(format!("{name}.weight"), dtype, &[rows, columns / packed]);
        self.insert(
            format!("{name}.scale"),
            Dtype::F8_E8M0,
            &[rows / group, columns / 32],
        );
    }

    fn new() -> Self {
        let mut layout = Self::default();
        layout.projection("mtp.0.main_proj".into(), WIDTH, LAYERS * WIDTH, false);
        layout.insert("mtp.0.main_norm.weight".into(), Dtype::BF16, &[WIDTH]);
        for layer in 0..LAYERS {
            let root = format!("mtp.{layer}");
            for branch in ["attn", "ffn"] {
                layout.insert(format!("{root}.hc_{branch}_scale"), Dtype::F32, &[3]);
                layout.insert(format!("{root}.hc_{branch}_base"), Dtype::F32, &[24]);
                layout.insert(
                    format!("{root}.hc_{branch}_fn"),
                    Dtype::F32,
                    &[24, 4 * WIDTH],
                );
                layout.insert(
                    format!("{root}.{branch}_norm.weight"),
                    Dtype::BF16,
                    &[WIDTH],
                );
            }
            layout.insert(format!("{root}.attn.attn_sink"), Dtype::F32, &[64]);
            layout.insert(format!("{root}.attn.q_norm.weight"), Dtype::BF16, &[1280]);
            layout.insert(format!("{root}.attn.kv_norm.weight"), Dtype::BF16, &[512]);
            for (name, rows, columns, _) in [("wq_a", 1280, WIDTH, 1), ("wkv", 512, WIDTH, 1)]
                .into_iter()
                .chain(super::super::parallel::MATRICES)
            {
                layout.projection(format!("{root}.attn.{name}"), rows, columns, false);
            }
            layout.insert(
                format!("{root}.ffn.gate.weight"),
                Dtype::BF16,
                &[EXPERTS, WIDTH],
            );
            for bias in ["bias", "bias_vl"] {
                layout.insert(format!("{root}.ffn.gate.{bias}"), Dtype::F32, &[EXPERTS]);
            }
            let experts = (0..EXPERTS).map(|index| format!("experts.{index}"));
            for name in std::iter::once("shared_experts".to_owned()).chain(experts) {
                for (part, rows, columns) in [
                    (1, INTERMEDIATE, WIDTH),
                    (2, WIDTH, INTERMEDIATE),
                    (3, INTERMEDIATE, WIDTH),
                ] {
                    layout.projection(
                        format!("{root}.ffn.{name}.w{part}"),
                        rows,
                        columns,
                        name != "shared_experts",
                    );
                }
            }
        }
        layout.insert("mtp.2.norm.weight".into(), Dtype::BF16, &[WIDTH]);
        for name in ["head", "embed"] {
            layout.insert(
                format!("mtp.2.markov_head.{name}.weight"),
                Dtype::BF16,
                &[VOCABULARY, RANK],
            );
        }
        layout.insert(
            "mtp.2.confidence_head.proj.weight".into(),
            Dtype::BF16,
            &[1, WIDTH + RANK],
        );
        layout
    }
}

fn key(device: i32) -> Result<String> {
    Ok(format!(
        "/device/deepseek/{}/dspark",
        cuda_memory::identity(device)?
    ))
}

fn offset_key(name: &str) -> String {
    format!("/model/deepseek/{}/byte_offset", name.replace('.', "/"))
}

pub fn publish(store: &mut Store, directory: &Path) -> Result<serde_json::Value> {
    let layout = Layout::new();
    let files = (44..=46)
        .map(|number| {
            catalog::map(&directory.join(format!("model-{number:05}-of-00048.safetensors")))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut tensors = BTreeMap::new();
    for (layer, file) in files.iter().enumerate() {
        let prefix = format!("mtp.{layer}.");
        let shard = SafeTensors::deserialize(file)?;
        for (name, view) in shard.tensors() {
            ensure!(name.starts_with(&prefix), "unexpected DSpark tensor {name}");
            tensors.insert(name, view);
        }
    }
    ensure!(
        tensors.len() == layout.tensors.len(),
        "incomplete DSpark checkpoint"
    );
    for (name, tensor) in &layout.tensors {
        ensure!(
            tensors
                .get(name)
                .is_some_and(|view| view.shape() == tensor.shape && view.dtype() == tensor.dtype),
            "invalid DSpark tensor {name}"
        );
    }
    let device = if store.contains(super::super::READY)? {
        super::super::experts::partitions(store, None)?.0[0].device
    } else {
        cuda_memory::current_device()?
    };
    cuda_memory::select(device)?;
    let key = key(device)?;
    let _guard = store.lock("device-weights")?;
    ensure!(
        store.open_device_bytes(&key, layout.bytes)?.is_none(),
        "already resident: {key}"
    );
    let mut mapping = DeviceMapping::allocate_bytes(layout.bytes)?;
    for (name, tensor) in &layout.tensors {
        let data = tensors[name].data();
        if tensor.dtype == Dtype::BF16 {
            mapping.upload(tensor.offset / 4, &super::super::projection::decode(data))?;
        } else {
            mapping.upload_bytes(tensor.offset, data)?;
        }
        store
            .allocate_typed(&offset_key(name), 8, "uint64")?
            .copy_from_slice(&(tensor.offset as u64).to_le_bytes());
    }
    mapping.publish_typed(store, &key, &format!("[{}]uint8", layout.bytes))?;
    Ok(serde_json::json!({"tensors":tensors.len(), "device_bytes":layout.bytes, "device_key":key}))
}

pub(super) struct Parameters {
    pub(super) mapping: DeviceMapping,
    layout: Layout,
    pub(super) plan: crate::nn::linear::float8::Plan,
}

impl Parameters {
    pub(super) fn open(
        store: &mut Store,
        device: i32,
        plan: crate::nn::linear::float8::Plan,
    ) -> Result<Option<Self>> {
        cuda_memory::select(device)?;
        let key = key(device)?;
        let _guard = store.lock("device-weights")?;
        if !store.contains(&key)? {
            return Ok(None);
        }
        let layout = Layout::new();
        let Some(mapping) = store.open_device_bytes(&key, layout.bytes)? else {
            return Ok(None);
        };
        for (name, tensor) in &layout.tensors {
            ensure!(
                store.read(&offset_key(name))? == (tensor.offset as u64).to_le_bytes(),
                "invalid offset for {name}"
            );
        }
        Ok(Some(Self {
            mapping,
            layout,
            plan,
        }))
    }

    pub(super) fn offset(&self, name: &str) -> usize {
        self.layout.tensors[name].offset
    }

    pub(super) fn address(&self, name: &str) -> *const f32 {
        self.mapping.address().wrapping_byte_add(self.offset(name))
    }

    pub(super) fn project(
        &self,
        name: &str,
        input: &cuda_memory::DeviceBuffer,
        output: &mut cuda_memory::DeviceBuffer,
        batch: usize,
    ) -> Result<()> {
        let tensor = &self.layout.tensors[name];
        let matrix = super::super::projection::Matrix {
            rows: tensor.shape[0],
            columns: tensor.shape[1],
            groups: if name.ends_with(".wo_a.weight") { 8 } else { 1 },
            dtype: tensor.dtype,
        };
        matrix.forward(
            &self.plan,
            self.address(name),
            input,
            output,
            batch * matrix.columns * matrix.groups,
        )?;
        Ok(())
    }
}
