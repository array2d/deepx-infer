use super::{
    computation::quantize_vector,
    engram,
    experts::{LAYERS, WIDTH},
    index,
    mixing::COEFFICIENTS,
    parallel,
    structure::Tensor,
};
use crate::{
    nn::{
        Workspace,
        modules::linear::{
            float8::{Plan, project_grouped_float8},
            project,
        },
    },
    storage::{
        DeviceMapping, Store,
        cuda_memory::{self, DeviceBuffer, check},
    },
    weight::PAGE_BYTES,
};
use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use safetensors::Dtype;
use std::collections::BTreeMap;

pub(super) const VOCABULARY: usize = 129280;
pub(crate) const SOURCES: [usize; 4] = [2, 8, 14, 20];

use crate::rwkernel::{project_mixing, project_vocabulary};

pub(super) struct Matrix {
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) groups: usize,
    pub(super) dtype: Dtype,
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
        for (name, rows, columns, groups) in [("wq_a", 1280, WIDTH, 1), ("wkv", 512, WIDTH, 1)]
            .into_iter()
            .chain(parallel::MATRICES)
        {
            insert(
                format!("{root}/attn/{name}"),
                rows,
                columns,
                groups,
                Dtype::F8_E4M3,
            );
        }
        for name in ["hc_attn_fn", "hc_ffn_fn"] {
            insert(
                format!("{root}/{name}"),
                COEFFICIENTS,
                4 * WIDTH,
                1,
                Dtype::F32,
            );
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

fn indexer_layout() -> BTreeMap<String, Matrix> {
    let mut matrices = BTreeMap::new();
    for layer in index::LAYERS {
        let mut insert = |name: &str, rows, columns, dtype| {
            matrices.insert(
                format!("layers/{layer}/attn/indexer/{name}"),
                Matrix {
                    rows,
                    columns,
                    groups: 1,
                    dtype,
                },
            );
        };
        insert(
            "wq_b",
            index::HEADS * index::WIDTH,
            super::attention::LATENT,
            Dtype::F8_E4M3,
        );
        insert("weights_proj", index::HEADS, WIDTH, Dtype::BF16);
        if SOURCES.contains(&layer) {
            insert("wk", index::WIDTH, super::attention::HEAD, Dtype::BF16);
            insert("k_norm", index::WIDTH, 1, Dtype::BF16);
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
        let mut copy = |path: &str, dtype: Dtype, shape: &[usize]| -> Result<()> {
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
        let shape = [self.rows, self.columns];
        copy(
            &weight,
            self.dtype,
            &shape[..if self.columns == 1 { 1 } else { 2 }],
        )?;
        if self.dtype == Dtype::F8_E4M3 {
            copy(
                &format!("{name}/scale"),
                Dtype::F8_E8M0,
                &[self.rows / 32, self.columns / 32],
            )?;
        }
        ensure!(offset == self.bytes(), "wrong data length for {name}");
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Projections {
    #[cfg(feature = "prefill-cublas")]
    pub(super) prefill: super::prefill::Prefill,
    matrices: BTreeMap<String, (Matrix, DeviceMapping)>,
    pub(super) plan: Plan,
}

impl Projections {
    pub(super) fn resident(store: &mut Store, device: i32) -> Result<usize> {
        Self::publish(store, device, layout())
    }

    pub(super) fn publish_indexer(store: &mut Store, device: i32) -> Result<usize> {
        Self::publish(store, device, indexer_layout())
    }

    fn publish(
        store: &mut Store,
        device: i32,
        matrices: BTreeMap<String, Matrix>,
    ) -> Result<usize> {
        cuda_memory::select(device)?;
        let identity = cuda_memory::identity(device)?;
        let mut total = 0;
        for (name, matrix) in matrices {
            let key = format!("/device/deepseek/{identity}/{name}");
            ensure!(
                store.open_device_bytes(&key, matrix.bytes())?.is_none(),
                "already resident: {key}"
            );
            let mut mapping = DeviceMapping::allocate_bytes(matrix.bytes())?;
            matrix.upload(store, &name, &mut mapping)?;
            mapping.publish_typed(store, &key, &matrix.langtype())?;
            total += matrix.bytes();
        }
        Ok(total)
    }

    pub(super) fn load(store: &mut Store, device: i32, plan: Plan) -> Result<Self> {
        cuda_memory::select(device)?;
        let identity = cuda_memory::identity(device)?;
        let _guard = store.lock("device-weights")?;
        let mut projections = Self {
            #[cfg(feature = "prefill-cublas")]
            prefill: Default::default(),
            matrices: BTreeMap::new(),
            plan,
        };
        projections.open(store, &identity, layout())?;
        Ok(projections)
    }

    fn open(
        &mut self,
        store: &mut Store,
        identity: &str,
        layout: BTreeMap<String, Matrix>,
    ) -> Result<()> {
        for (name, matrix) in layout {
            let key = format!("/device/deepseek/{identity}/{name}");
            let mapping = store
                .open_device_bytes(&key, matrix.bytes())?
                .with_context(|| format!("missing {key}"))?;
            self.matrices.insert(name, (matrix, mapping));
        }
        Ok(())
    }

    pub(super) fn open_indexer(&mut self, store: &mut Store, device: i32) -> Result<()> {
        cuda_memory::select(device)?;
        let identity = cuda_memory::identity(device)?;
        let _guard = store.lock("device-weights")?;
        self.open(store, &identity, indexer_layout())
    }

    pub(super) fn index_gain(&self, layer: usize) -> *const f32 {
        self.matrices[&format!("layers/{layer}/attn/indexer/k_norm")]
            .1
            .address()
    }

    #[cfg(test)]
    fn forward(&self, work: &mut Workspace, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        let matrix = &self.matrices[name].0;
        let extent = input
            .len()
            .max(input.len() / (matrix.groups * matrix.columns) * matrix.rows);
        work.reserve(extent, extent)?;
        work.input.upload(0, input)?;
        let (source, destination) = if matrix.dtype == Dtype::F8_E4M3 {
            quantize(work, input.len())?
        } else {
            (&work.input, &mut work.output)
        };
        let length = self.project(name, source, destination, input.len())?;
        destination.download(length)
    }

    pub(super) fn attention_weight(&self, layer: usize, name: &str) -> *const u8 {
        self.matrices[&format!("layers/{layer}/attn/{name}")]
            .1
            .address()
            .cast()
    }

    pub(super) fn vocabulary_weight(&self) -> &DeviceMapping {
        &self.matrices["head"].1
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn shard_weight(&self, name: &str, peers: &[i32]) -> Result<*const u8> {
        let (m, weight) = &self.matrices[name];
        ensure!(m.dtype == Dtype::F8_E4M3, "expected MXFP8 weight");
        weight.share(peers)?;
        Ok(weight.address().cast())
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn index_score_weight(&self, layer: usize) -> &DeviceMapping {
        &self.matrices[&format!("layers/{layer}/attn/indexer/weights_proj")].1
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn mixing_weight(&self, stage: usize) -> &DeviceMapping {
        let part = if stage % 2 == 0 { "attn" } else { "ffn" };
        &self.matrices[&format!("layers/{}/hc_{part}_fn", stage / 2)].1
    }

    pub(super) fn compressor_weight(&self, name: &str) -> &DeviceMapping {
        let (matrix, weights) = &self.matrices[name];
        assert_eq!(
            (matrix.dtype, matrix.rows, matrix.columns),
            (Dtype::BF16, 512, WIDTH)
        );
        weights
    }

    pub(super) fn project_batch(
        &self,
        _recording: &crate::storage::cuda_graph::Recording,
        _branch: &'static str,
        name: &str,
        input: &DeviceBuffer,
        output: &mut DeviceBuffer,
        elements: usize,
    ) -> Result<usize> {
        #[cfg(feature = "prefill-cublas")]
        {
            let (m, mapping) = &self.matrices[name];
            let batch = elements / m.columns;
            if m.dtype == Dtype::F8_E4M3
                && m.groups == 1
                && elements == batch * m.columns
                && elements <= input.size
                && batch * m.rows <= output.size
                && self.plan.kernel(m.rows, m.columns, 1, batch).0 > 0
            {
                let mut chain = crate::storage::cuda_graph::KernelChain {
                    graph: _recording.graph,
                    previous: _recording.last(),
                };
                let w = mapping.address().cast::<u8>();
                if self.prefill.append(
                    &mut chain,
                    _branch,
                    w,
                    w.wrapping_add(m.columns * m.rows),
                    input.address,
                    output.address,
                    m.rows.try_into()?,
                    m.columns.try_into()?,
                    batch.try_into()?,
                    1,
                    false,
                    false,
                )? {
                    _recording.resume(chain.previous);
                    return Ok(batch * m.rows);
                }
            }
        }
        self.project(name, input, output, elements)
    }

    pub(super) fn project(
        &self,
        name: &str,
        input: &DeviceBuffer,
        output: &mut DeviceBuffer,
        elements: usize,
    ) -> Result<usize> {
        measure!("projection");
        let (matrix, mapping) = &self.matrices[name];
        matrix.forward(&self.plan, mapping.address(), input, output, elements)
    }
}

impl Matrix {
    fn langtype(&self) -> String {
        if self.dtype == Dtype::F8_E4M3 {
            format!("[{}]uint8", self.bytes())
        } else {
            format!("[{},{}]float32", self.rows, self.columns)
        }
    }

    pub(super) fn forward(
        &self,
        plan: &Plan,
        address: *const f32,
        input: &DeviceBuffer,
        output: &mut DeviceBuffer,
        elements: usize,
    ) -> Result<usize> {
        let columns = self.columns;
        let batch = elements / (self.groups * columns);
        let length = self.rows * batch;
        ensure!(
            batch > 0
                && elements == batch * self.groups * columns
                && elements <= input.size
                && length <= output.size,
            "projection shape"
        );
        if self.dtype == Dtype::F8_E4M3 {
            let weight = address.cast::<u8>();
            let scale = weight.wrapping_add(columns * self.rows);
            check(unsafe {
                measure!("grouped_projection");
                project_grouped_float8(
                    weight,
                    scale,
                    input.address,
                    output.address,
                    self.rows as i32,
                    columns as i32,
                    self.groups as i32,
                    batch as i32,
                    plan.kernel(self.rows, columns, self.groups, batch).0,
                )
            })?;
        } else if self.rows == COEFFICIENTS && columns == 4 * WIDTH {
            check(unsafe { project_mixing(address, input.address, output.address, batch as i32) })?;
        } else if self.rows == VOCABULARY && self.columns == WIDTH {
            check(unsafe {
                project_vocabulary(address, input.address, output.address, batch as i32)
            })?;
        } else {
            check(unsafe {
                project(
                    address,
                    input.address,
                    output.address,
                    self.rows as i32,
                    columns as i32,
                    batch as i32,
                )
            })?;
        }
        Ok(length)
    }
}

pub(super) fn quantize(
    work: &mut Workspace,
    size: usize,
) -> Result<(&DeviceBuffer, &mut DeviceBuffer)> {
    ensure!(
        size.is_multiple_of(32) && size <= work.input.size && size <= work.output.size,
        "quantization layout"
    );
    check(unsafe { quantize_vector(work.input.address, work.output.address, size as i32) })?;
    Ok((&work.output, &mut work.input))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn verify_parallel_attention(devices: &[i32], plan: Plan, history_matrix: bool) -> Result<()> {
        use super::parallel::{HistoryExecution, Inputs, ParallelAttention};
        cuda_memory::select(0)?;
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let identity = cuda_memory::identity(0)?;
        let mut projections = Projections {
            #[cfg(feature = "prefill-cublas")]
            prefill: Default::default(),
            matrices: BTreeMap::new(),
            plan,
        };
        for (name, rows, columns, groups) in parallel::MATRICES {
            let path = format!("layers/0/attn/{name}");
            let matrix = Matrix {
                rows,
                columns,
                groups,
                dtype: Dtype::F8_E4M3,
            };
            let mut mapping = DeviceMapping::allocate_bytes(matrix.bytes())?;
            let mut weight = vec![0u8; rows * columns];
            for row in 0..rows {
                weight[row * columns + (row * 71 + row / 64) % columns] = 56 + (row % 8) as u8;
            }
            mapping.upload_bytes(0, &weight)?;
            let scale: Vec<_> = (0..rows * columns / 1024)
                .map(|index| 124 + (index % 5) as u8)
                .collect();
            mapping.upload_bytes(rows * columns, &scale)?;
            mapping.publish_typed(
                &mut store,
                &format!("/device/deepseek/{identity}/{path}"),
                &matrix.langtype(),
            )?;
            projections.matrices.insert(path, (matrix, mapping));
        }
        let mut readers = devices.to_vec();
        readers.dedup();
        let mut page = DeviceMapping::allocate_bytes(128 * 512 * size_of::<half::bf16>())?;
        let values: Vec<_> = (0..128 * 512)
            .map(|i| half::bf16::from_f32(((i * 37 % 157) as f32 - 78.) / 64.).to_bits())
            .collect();
        page.upload_bytes(0, bytemuck::cast_slice(&values))?;
        page.share(&readers)?;
        let mut history = DeviceBuffer::new(32 * 641)?;
        let mut addresses = vec![0u64; 32 * 641];
        for sample in 0..32 {
            let count = 61 + sample;
            addresses[sample * 641] = count as u64;
            for row in 0..count {
                addresses[sample * 641 + 1 + row] =
                    page.address().cast::<half::bf16>().wrapping_add(row * 512) as u64;
            }
        }
        history.upload(0, &addresses)?;
        let mut records = DeviceBuffer::new(32 * 2)?;
        records.upload(0, &(0..32).flat_map(|i| [0u64, i]).collect::<Vec<_>>())?;
        let mut rotations = DeviceBuffer::new(512 * 64)?;
        rotations.upload(0, &[0.6, 0.8].repeat(512 * 32))?;
        let mut sink = DeviceBuffer::new(64)?;
        sink.upload(0, &(0..64).map(|i| i as f32 / 16.).collect::<Vec<_>>())?;
        let size = parallel::publish(&mut store, devices, 1)?;
        assert_eq!(size, 117555200 / devices.len() * (devices.len() - 1));
        use super::super::{SHARED_HISTORY_MINIMUM, configure, shared_history_minimum};
        assert_eq!(shared_history_minimum(&mut store)?.get(), 4);
        assert!(configure(&mut store, SHARED_HISTORY_MINIMUM, "0").is_err());
        configure(&mut store, SHARED_HISTORY_MINIMUM, "33")?;
        let mut gain = DeviceBuffer::new(1280)?;
        gain.upload(0, &[1.; 1280])?;
        if history_matrix {
            configure(&mut store, super::super::HISTORY_MATRIX_MINIMUM, "8")?;
            configure(&mut store, super::super::OWNER_HISTORY_MINIMUM, "8")?;
            configure(&mut store, super::super::PRIMARY_HISTORY_MINIMUM, "8")?;
        }
        let mut single = ParallelAttention::load(&mut store, vec![0], 1)?;
        configure(&mut store, SHARED_HISTORY_MINIMUM, "4")?;
        let mut parallel = ParallelAttention::load(&mut store, devices.to_vec(), 1)?;
        for (step, batch) in [1, 2, 3, 4, 5, 9, 1, 8, 9, 16, 24, 32, 17, 32]
            .into_iter()
            .enumerate()
        {
            let latent: Vec<_> = (0..batch * 1280)
                .map(|i| ((i * 11 + step * 17) % 47) as f32 / 32. - 0.7)
                .collect();
            let evaluate = |worker: &mut ParallelAttention| -> Result<Vec<f32>> {
                worker.reserve(batch)?;
                worker.latent().upload(0, &latent)?;
                let size = worker.routing_words(batch);
                let mut routing = DeviceBuffer::<u64>::mapped(size.max(1))?;
                if worker.execution == HistoryExecution::Rows {
                    let primary = step % 3 == 0;
                    worker.plan_history(batch, routing.host_mut(size)?, |source| {
                        (0..batch).map(move |row| {
                            let owner = match step % 3 {
                                0 => Some(0),
                                1 => None,
                                _ => Some((row + source + step) % devices.len()),
                            };
                            (owner, 1)
                        })
                    });
                    assert_eq!(worker.execution == HistoryExecution::Primary, primary);
                }
                let graph = crate::storage::cuda_graph::Graph::define(|recording| {
                    let (_, matrix) = worker.history.matrices(batch);
                    assert_eq!(matrix, history_matrix && batch >= 8);
                    crate::storage::cuda_memory::check(unsafe {
                        crate::rwkernel::set_attention_matrices(0, matrix.into())
                    })?;
                    worker.prepare_queries(recording, &projections, gain.address, batch as i32)?;
                    let query_ready = recording.last();
                    recording.join(&[query_ready])?;
                    worker.forward(
                        recording,
                        Inputs {
                            #[cfg(feature = "parallel-residual")]
                            packed_heads: false,
                            #[cfg(feature = "prefill-cublas")]
                            packed_primary_latent: false,
                            query_ready,
                            projections: &projections,
                            layer: 0,
                            batch: batch as i32,
                            rotations: rotations.address,
                            records: records.address,
                            history: history.address,
                            routing: routing.address,
                            source: Some(step % 4),
                            sink: sink.address,
                        },
                    )
                })?;
                graph.launch()?;
                worker.output.download(batch * WIDTH)
            };
            let reference = evaluate(&mut single)?;
            parallel.execution = HistoryExecution::Heads;
            let result = evaluate(&mut parallel)?;
            parallel.execution = HistoryExecution::Primary;
            assert!(
                result == evaluate(&mut parallel)?,
                "history placement mismatch for {batch} rows"
            );
            if parallel.history.devices.owner_routing(batch) {
                parallel.execution = HistoryExecution::Rows;
                assert!(
                    result == evaluate(&mut parallel)?,
                    "owner routing mismatch for {batch} rows"
                );
            }
            assert!(reference.iter().all(|x| x.is_finite()) && reference.iter().any(|x| *x != 0.));
            assert!(
                reference == result,
                "parallel mismatch, batch {batch}, first difference {:?}",
                reference.iter().zip(&result).position(|(a, b)| a != b)
            );
        }
        drop(parallel);
        cuda_memory::select(0)?;
        Ok(())
    }

    #[test]
    fn partitioned_attention_matches_full_heads() -> Result<()> {
        for count in [2, 4, 8] {
            verify_parallel_attention(&vec![0; count], Plan::default(), false)?;
        }
        verify_parallel_attention(&[0; 8], Plan::narrow_attention(), false)
    }

    #[test]
    #[ignore = "requires eight CUDA devices with all-to-all peer access"]
    fn eight_devices_match_full_attention() -> Result<()> {
        let devices = cuda_memory::eight_peer_devices()?;
        verify_parallel_attention(&devices, Plan::default(), false)?;
        verify_parallel_attention(&devices, Plan::narrow_attention(), false)
    }

    #[test]
    #[ignore = "requires eight CUDA devices with Float16 E8M7 tensor cores"]
    fn eight_tensor_core_devices_match_full_attention() -> Result<()> {
        let devices = cuda_memory::eight_peer_devices()?;
        verify_parallel_attention(&devices, Plan::forced(8), false)?;
        verify_parallel_attention(&devices, Plan::forced(8), true)
    }

    #[test]
    fn scaled_groups_share_one_mapping() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let name = "layers/1/engram/wkv";
        let matrix = Matrix {
            rows: 64,
            columns: 256,
            groups: 2,
            dtype: Dtype::F8_E4M3,
        };
        for (part, dtype, shape, data) in [
            (
                "weight",
                Dtype::F8_E4M3,
                vec![64, 256],
                vec![56u8; 64 * 256],
            ),
            (
                "scale",
                Dtype::F8_E8M0,
                vec![2, 8],
                [vec![127; 8], vec![128; 8]].concat(),
            ),
        ] {
            let tensor = Tensor {
                shard: String::new(),
                offset: 0,
                bytes: data.len(),
                dtype,
                shape,
            };
            tensor.publish(&mut store, &format!("/model/deepseek/{name}/{part}"))?;
            tensor.publish_page(
                &mut store,
                &format!("/weights/layers/1/engram/projection/{part}/0"),
                &data,
            )?;
        }
        let mut mapping = DeviceMapping::allocate_bytes(matrix.bytes())?;
        matrix.upload(&mut store, name, &mut mapping)?;
        let projections = Projections {
            #[cfg(feature = "prefill-cublas")]
            prefill: Default::default(),
            matrices: BTreeMap::from([(name.to_string(), (matrix, mapping))]),
            plan: Plan::default(),
        };
        let mut input = [1.0; 512];
        input[256..].fill(-2.0);
        let mut workspace = Workspace::new(input.len())?;
        let addresses = [workspace.input.address, workspace.output.address];
        let output = projections.forward(&mut workspace, name, &input)?;
        assert_eq!(
            addresses,
            [workspace.input.address, workspace.output.address]
        );
        assert_eq!(output[..32], [256.; 32]);
        assert_eq!(output[32..], [-1024.; 32]);
        let batch: Vec<_> = [1., 2., 4., 8., 16.]
            .into_iter()
            .flat_map(|factor| input.map(|value| value * factor))
            .collect();
        let result = projections.forward(&mut Workspace::new(64)?, name, &batch)?;
        for (row, factor) in result.as_chunks::<64>().0.iter().zip([1., 2., 4., 8., 16.]) {
            assert_eq!(row[..32], [256. * factor; 32]);
            assert_eq!(row[32..], [-1024. * factor; 32]);
        }
        Ok(())
    }
}
