use super::{
    computation::{project_quantized, quantize_vector},
    engram,
    experts::{LAYERS, WIDTH},
    structure::Tensor,
};
use crate::{
    nn::{Workspace, modules::linear::project},
    storage::{
        DeviceMapping, Store,
        cuda_memory::{self, check},
    },
    weight::PAGE_BYTES,
};
use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use safetensors::Dtype;
use std::collections::BTreeMap;

pub(super) const VOCABULARY: usize = 129280;
pub(super) const SOURCES: [usize; 4] = [2, 8, 14, 20];

struct Matrix {
    rows: usize,
    columns: usize,
    groups: usize,
    dtype: Dtype,
}

fn layout() -> BTreeMap<String, Matrix> {
    let mut matrices = BTreeMap::new();
    let mut insert = |name: String, rows, columns, groups, dtype| {
        matrices.insert(
            name,
            Matrix {
                rows,
                columns,
                groups,
                dtype,
            },
        );
    };
    insert("head".into(), VOCABULARY, WIDTH, 1, Dtype::BF16);
    for layer in 0..LAYERS {
        let root = format!("layers/{layer}");
        for (name, rows, columns, groups) in [
            ("wq_a", 1280, WIDTH, 1),
            ("wq_b", 32768, 1280, 1),
            ("wkv", 512, WIDTH, 1),
            ("wo_a", 8192, 4096, 8),
            ("wo_b", WIDTH, 8192, 1),
        ] {
            insert(
                format!("{root}/attn/{name}"),
                rows,
                columns,
                groups,
                Dtype::F8_E4M3,
            );
        }
        for name in ["hc_attn_fn", "hc_ffn_fn"] {
            insert(format!("{root}/{name}"), 24, 4 * WIDTH, 1, Dtype::F32);
        }
        if engram::LAYERS.contains(&layer) {
            insert(
                format!("{root}/engram/wkv"),
                5 * WIDTH,
                6144,
                1,
                Dtype::F8_E4M3,
            );
        }
        if SOURCES.contains(&layer) {
            insert(
                format!("{root}/attn/compressor/wkv"),
                512,
                WIDTH,
                1,
                Dtype::BF16,
            );
            if layer < 20 {
                insert(
                    format!("{root}/attn/compressor/wgate"),
                    512,
                    WIDTH,
                    1,
                    Dtype::BF16,
                );
            }
        }
    }
    matrices
}

pub(super) fn decode(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Float16E8M7::from_le_bytes(*pair).to_f32())
        .collect()
}

impl Matrix {
    fn bytes(&self) -> usize {
        let elements = self.rows * self.columns;
        if self.dtype == Dtype::F8_E4M3 {
            elements + elements / 1024
        } else {
            elements * 4
        }
    }

    fn upload(&self, store: &mut Store, name: &str, device: &mut DeviceMapping) -> Result<()> {
        let mut offset = 0;
        let mut copy = |path: &str, dtype: Dtype, shape: [usize; 2]| -> Result<()> {
            let tensor = Tensor::read(store, &format!("/model/deepseek/{path}"))?;
            ensure!(
                tensor.dtype == dtype && tensor.shape == shape,
                "invalid matrix {path}"
            );
            let key = if path.contains("/engram/") {
                path.replace("/wkv/", "/projection/")
            } else {
                format!("deepseek/{path}")
            };
            for index in 0..tensor.bytes.div_ceil(PAGE_BYTES) {
                let data = store.weight_page(&key, index)?;
                if dtype == Dtype::BF16 {
                    device.upload(offset / 4, &decode(data))?;
                    offset += data.len() * 2;
                } else {
                    device.upload_bytes(offset, data)?;
                    offset += data.len();
                }
            }
            Ok(())
        };
        let weight = if self.dtype == Dtype::F32 {
            name.into()
        } else {
            format!("{name}/weight")
        };
        copy(&weight, self.dtype, [self.rows, self.columns])?;
        if self.dtype == Dtype::F8_E4M3 {
            copy(
                &format!("{name}/scale"),
                Dtype::F8_E8M0,
                [self.rows / 32, self.columns / 32],
            )?;
        }
        ensure!(offset == self.bytes(), "wrong data length for {name}");
        Ok(())
    }
}

pub(super) struct Projections(BTreeMap<String, (Matrix, DeviceMapping)>);

impl Projections {
    pub(super) fn resident(store: &mut Store, device: i32) -> Result<usize> {
        cuda_memory::select(device)?;
        let identity = cuda_memory::identity(device)?;
        let mut total = 0;
        for (name, matrix) in layout() {
            let key = format!("/device/deepseek/{identity}/{name}");
            let mut mapping = DeviceMapping::allocate_bytes(matrix.bytes())?;
            matrix.upload(store, &name, &mut mapping)?;
            mapping.publish(store, &key)?;
            total += matrix.bytes();
        }
        Ok(total)
    }

    pub(super) fn load(store: &mut Store, device: i32) -> Result<Self> {
        cuda_memory::select(device)?;
        let identity = cuda_memory::identity(device)?;
        let _guard = store.lock("device-weights")?;
        let mut projections = BTreeMap::new();
        for (name, matrix) in layout() {
            let key = format!("/device/deepseek/{identity}/{name}");
            let mapping = store
                .open_device_bytes(&key, matrix.bytes())?
                .with_context(|| format!("missing {key}"))?;
            projections.insert(name, (matrix, mapping));
        }
        Ok(Self(projections))
    }

    pub(super) fn forward(
        &self,
        work: &mut Workspace,
        name: &str,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let (matrix, mapping) = &self.0[name];
        let columns = matrix.columns;
        let rows = matrix.rows / matrix.groups;
        let batch = input.len() / (matrix.groups * columns);
        ensure!(
            batch > 0
                && input.len() == batch * matrix.groups * columns
                && (batch == 1 || name == "head"),
            "projection shape {name}"
        );
        work.reserve(input.len(), matrix.rows * batch)?;
        work.input.upload(0, input)?;
        if matrix.dtype == Dtype::F8_E4M3 {
            quantize(work, input.len())?;
            let weight = mapping.address().cast::<u8>();
            let scale = weight.wrapping_add(columns * matrix.rows);
            for group in 0..matrix.groups {
                let offset = group * rows * columns;
                check(unsafe {
                    project_quantized(
                        weight.add(offset),
                        scale.add(offset / 1024),
                        work.input.address.add(group * columns),
                        work.output.address.add(group * rows),
                        rows as i32,
                        columns as i32,
                        false,
                    )
                })?;
            }
        } else {
            check(unsafe {
                project(
                    mapping.address(),
                    work.input.address,
                    work.output.address,
                    rows as i32,
                    columns as i32,
                    batch as i32,
                )
            })?;
        }
        work.output.download(matrix.rows * batch)
    }
}

fn quantize(work: &mut Workspace, size: usize) -> Result<()> {
    ensure!(
        size.is_multiple_of(32) && size <= work.output.size,
        "quantization layout"
    );
    check(unsafe { quantize_vector(work.input.address, work.output.address, size as i32) })?;
    std::mem::swap(&mut work.input, &mut work.output);
    Ok(())
}

pub(super) fn window_row(work: &mut Workspace, row: &[f32]) -> Result<Vec<f32>> {
    work.input.upload(0, row)?;
    quantize(work, row.len())?;
    work.input.download(row.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaled_groups_share_one_mapping() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let name = "layers/1/engram/wkv";
        let matrix = Matrix {
            rows: 64,
            columns: 32,
            groups: 2,
            dtype: Dtype::F8_E4M3,
        };
        for (part, dtype, shape, data) in [
            ("weight", Dtype::F8_E4M3, vec![64, 32], vec![56u8; 2048]),
            ("scale", Dtype::F8_E8M0, vec![2, 1], vec![127, 128]),
        ] {
            let tensor = Tensor {
                shard: String::new(),
                offset: 0,
                bytes: data.len(),
                dtype,
                shape,
            };
            store.write(
                &format!("/model/deepseek/{name}/{part}"),
                &serde_json::to_vec(&tensor)?,
            )?;
            store.write(
                &format!("/weights/layers/1/engram/projection/{part}/0"),
                &data,
            )?;
        }
        let mut mapping = DeviceMapping::allocate_bytes(matrix.bytes())?;
        matrix.upload(&mut store, name, &mut mapping)?;
        let projections = Projections(BTreeMap::from([(name.to_string(), (matrix, mapping))]));
        let mut input = [1.0; 64];
        input[32..].fill(-2.0);
        let output = projections.forward(&mut Workspace::new(64)?, name, &input)?;
        assert_eq!(output[..32], [32.; 32]);
        assert_eq!(output[32..], [-128.; 32]);
        Ok(())
    }
}
