use super::{PLACEMENT, READY, computation::ExpertWorkspace};
use crate::{
    storage::cuda_graph::{Graph, Recording},
    storage::cuda_memory::{self, DeviceBuffer},
    storage::{DeviceMapping, Store},
};
use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const LAYERS: usize = 40;
pub const COUNT: usize = 384;
pub const ACTIVE: usize = 6;
pub const WIDTH: usize = 5120;
pub const INTERMEDIATE: usize = 2304;
const MATRIX: usize = WIDTH * INTERMEDIATE;
const ROUTED_BYTES: usize = 3 * (MATRIX / 2 + MATRIX / 32);
const SHARED_BYTES: usize = 3 * (MATRIX + MATRIX / 1024);

pub fn placement(bytes: &[u8]) -> Result<Vec<i32>> {
    let devices: Vec<i32> = serde_json::from_slice(bytes)?;
    ensure!(
        matches!(devices.len(), 1 | 2 | 4 | 8)
            && devices.iter().all(|&device| device >= 0)
            && devices.iter().collect::<BTreeSet<_>>().len() == devices.len(),
        "expected 1, 2, 4 or 8 distinct devices"
    );
    Ok(devices)
}

pub(super) struct Partition {
    pub device: i32,
    identity: String,
    pub start: usize,
    pub count: usize,
    pub bytes: usize,
}

impl Partition {
    pub fn key(&self, layer: usize) -> String {
        format!(
            "/device/deepseek/{}/layers/{layer}/experts/{}-{}",
            self.identity,
            self.start,
            self.start + self.count
        )
    }

    pub fn report(&self, layers: usize, imported: usize) -> serde_json::Value {
        serde_json::json!({"device": self.device, "first_expert": self.start, "experts": self.count,
            "layers": layers, "imported_layers": imported, "bytes": self.bytes * layers})
    }
}

pub(super) fn partitions(
    store: &mut Store,
    only: Option<usize>,
) -> Result<(Vec<Partition>, std::ops::Range<usize>)> {
    ensure!(store.contains(READY)?, "no published DeepSeek model");
    let _guard = store.lock("inference")?;
    let devices = placement(store.read(PLACEMENT)?)?;
    let layers: usize =
        serde_json::from_slice(store.read("/model/deepseek/parameters/num_hidden_layers")?)?;
    let range = match only {
        Some(layer) => {
            ensure!(layer < layers, "invalid layer");
            layer..layer + 1
        }
        None => 0..layers,
    };
    let count = COUNT / devices.len();
    let partitions = devices
        .into_iter()
        .enumerate()
        .map(|(rank, device)| {
            let shared = if rank == 0 {
                SHARED_BYTES + COUNT * WIDTH * 4
            } else {
                0
            };
            Ok(Partition {
                device,
                identity: cuda_memory::identity(device)?,
                start: rank * count,
                count,
                bytes: count * ROUTED_BYTES + shared,
            })
        })
        .collect::<Result<_>>()?;
    Ok((partitions, range))
}

struct Worker {
    partition: Partition,
    weights: BTreeMap<usize, DeviceMapping>,
    work: ExpertWorkspace,
}

impl Drop for Worker {
    fn drop(&mut self) {
        cuda_memory::select(self.partition.device).expect("release expert device");
    }
}

#[derive(Serialize, Deserialize)]
pub struct Route {
    pub expert: usize,
    pub coefficient: f32,
}

unsafe extern "C" {
    fn distribute_channels(
        inputs: *const f32,
        endpoints: *const u64,
        batch: i32,
        partitions: i32,
        rank: i32,
    ) -> i32;
    fn combine_channels(
        endpoints: *const u64,
        result: *mut f32,
        batch: i32,
        partitions: i32,
        rank: i32,
    ) -> i32;
    fn dispatch_experts(
        routes: *const f32,
        addresses: *const u64,
        statistics: *mut i32,
        batch: i32,
        partitions: i32,
        layer: i32,
        experts: i32,
        stride: i32,
    ) -> i32;
    fn route_experts(
        logits: *const f32,
        bias: *const f32,
        result: *mut f32,
        batch: i32,
        scale: f32,
    ) -> i32;
}

fn read_routes(output: &DeviceBuffer, batch: usize) -> Result<Vec<Route>> {
    output
        .download(batch * ACTIVE * 2)?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[index, coefficient]| {
            let expert = index as usize;
            ensure!(
                expert < COUNT && index == expert as f32 && coefficient.is_finite(),
                "invalid expert route"
            );
            Ok(Route {
                expert,
                coefficient,
            })
        })
        .collect()
}

pub struct Experts {
    pub(super) tensor_core_minimum: i32,
    schedules: BTreeMap<(usize, usize), Graph>,
    computations: BTreeMap<(usize, usize), Graph>,
    pub(super) input: DeviceBuffer,
    workers: Vec<Worker>,
    biases: BTreeMap<usize, DeviceBuffer>,
    routes: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
    statistics: DeviceBuffer<i32>,
    scale: f32,
}

impl Experts {
    pub(super) fn devices(&self) -> Vec<i32> {
        self.workers
            .iter()
            .map(|worker| worker.partition.device)
            .collect()
    }

    pub(super) fn primary(&self) -> i32 {
        self.workers[0].partition.device
    }

    pub fn load(store: &mut Store, only: Option<usize>) -> Result<Self> {
        let (devices, layers) = partitions(store, only)?;
        let placement: Vec<_> = devices.iter().map(|part| part.device).collect();
        let minimum = crate::nn::linear::float8::bind(store, &placement)?;
        let primary = devices[0].device;
        let scale = serde_json::from_slice(
            store.read("/model/deepseek/parameters/routed_scaling_factor")?,
        )?;
        let _guard = store.lock("device-weights")?;
        let mut workers = Vec::new();
        cuda_memory::connect(&placement)?;
        for partition in devices {
            let work = ExpertWorkspace::new(partition.device, 1)?;
            let mut weights = BTreeMap::new();
            for layer in layers.clone() {
                let key = partition.key(layer);
                let mapping = store
                    .open_device_bytes(&key, partition.bytes)?
                    .with_context(|| {
                        format!("start python3 -m model.deepseek_v41 resident before opening {key}")
                    })?;
                weights.insert(layer, mapping);
            }
            workers.push(Worker {
                partition,
                weights,
                work,
            });
        }
        cuda_memory::select(primary)?;
        let mut biases = BTreeMap::new();
        for layer in layers {
            let bias = store.weight_page(&format!("deepseek/layers/{layer}/ffn/gate/bias"), 0)?;
            ensure!(bias.len() == COUNT * size_of::<f32>(), "router bias shape");
            let mut values = DeviceBuffer::new(COUNT)?;
            values.upload(0, bytemuck::cast_slice(bias))?;
            biases.insert(layer, values);
        }
        Self::new(workers, biases, scale, minimum)
    }

    fn new(
        workers: Vec<Worker>,
        biases: BTreeMap<usize, DeviceBuffer>,
        scale: f32,
        tensor_core_minimum: i32,
    ) -> Result<Self> {
        cuda_memory::select(workers[0].partition.device)?;
        let partitions = workers.len();
        let mut experts = Self {
            tensor_core_minimum,
            schedules: BTreeMap::new(),
            computations: BTreeMap::new(),
            input: DeviceBuffer::new(WIDTH)?,
            workers,
            biases,
            addresses: DeviceBuffer::mapped(partitions * (LAYERS + 5))?,
            statistics: DeviceBuffer::mapped(LAYERS * partitions * 2)?,
            routes: DeviceBuffer::new(ACTIVE * 2)?,
            scale,
        };
        experts.bind(1)?;
        Ok(experts)
    }

    fn bind(&mut self, batch: usize) -> Result<()> {
        let primary = self.primary();
        cuda_memory::select(primary)?;
        let table = self.addresses.host_mut(self.addresses.size)?;
        self.schedules.clear();
        self.computations.clear();
        for (row, worker) in table
            .as_chunks_mut::<{ LAYERS + 5 }>()
            .0
            .iter_mut()
            .zip(&mut self.workers)
        {
            worker.work.reserve(batch)?;
            for (&layer, mapping) in &worker.weights {
                row[layer] = mapping.address() as u64;
            }
            row[LAYERS..].copy_from_slice(&worker.work.destinations());
        }
        cuda_memory::select(primary)
    }

    pub(super) fn selected(&self, batch: usize) -> Result<Vec<Route>> {
        read_routes(&self.routes, batch)
    }

    pub fn report(&self) -> serde_json::Value {
        let devices: Vec<_> = self
            .workers
            .iter()
            .map(|worker| {
                worker
                    .partition
                    .report(worker.weights.len(), worker.weights.len())
            })
            .collect();
        serde_json::json!({"devices":devices})
    }

    pub(super) fn reserve(&mut self, batch: usize) -> Result<()> {
        if self.routes.size < batch * ACTIVE * 2 {
            self.bind(batch)?;
            self.input = DeviceBuffer::new(batch * WIDTH)?;
            self.routes = DeviceBuffer::new(batch * ACTIVE * 2)?;
        }
        Ok(())
    }

    pub(super) fn upload_input(&mut self, input: &[f32]) -> Result<()> {
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(WIDTH),
            "router input shape"
        );
        cuda_memory::select(self.primary())?;
        self.reserve(input.len() / WIDTH)?;
        self.input.upload(
            0,
            &input
                .iter()
                .copied()
                .map(super::text::round)
                .collect::<Vec<_>>(),
        )
    }

    fn route(&mut self, layer: usize, batch: usize) -> Result<()> {
        let primary = &mut self.workers[0];
        let bias = self.biases.get(&layer).context("unloaded layer")?;
        let scores = primary
            .work
            .scores(&primary.weights[&layer], &self.input, batch)?;
        cuda_memory::check(unsafe {
            route_experts(
                scores.address,
                bias.address,
                self.routes.address,
                batch.try_into()?,
                self.scale,
            )
        })
    }

    pub(super) fn select_device(&mut self, layer: usize, batch: usize) -> Result<()> {
        let key = (layer, batch);
        if !self.schedules.contains_key(&key) {
            let graph = Graph::define(|_| self.route(layer, batch))?;
            self.schedules.insert(key, graph);
        }
        self.schedules[&key].launch()
    }

    pub(super) fn append(
        &mut self,
        recording: &Recording,
        layer: usize,
        batch: usize,
    ) -> Result<&DeviceBuffer> {
        self.route(layer, batch)?;
        self.compute(recording, layer, batch)?;
        Ok(&self.input)
    }

    fn compute(&mut self, recording: &Recording, layer: usize, batch: usize) -> Result<()> {
        let partitions = self.workers.len();
        let count = self.workers[0].partition.count;
        let primary = self.primary();
        let rows = batch.try_into()?;
        let devices = partitions.try_into()?;
        cuda_memory::check(unsafe {
            dispatch_experts(
                self.routes.address,
                self.addresses.address,
                self.statistics.address.add(layer * partitions * 2),
                rows,
                devices,
                layer.try_into()?,
                count.try_into()?,
                ROUTED_BYTES.try_into()?,
            )
        })?;
        let dispatch = recording.last();
        let mut transfers = Vec::with_capacity(partitions);
        let mut completed = Vec::with_capacity(partitions + 1);
        for (rank, worker) in self.workers.iter_mut().enumerate() {
            recording.resume(dispatch);
            cuda_memory::select(worker.partition.device)?;
            cuda_memory::check(unsafe {
                distribute_channels(
                    self.input.address,
                    worker.work.endpoints.address,
                    rows,
                    devices,
                    rank.try_into()?,
                )
            })?;
            transfers.push(recording.last());
            if rank == 0 {
                worker.work.shared(
                    &worker.weights[&layer],
                    count * ROUTED_BYTES,
                    batch,
                    self.tensor_core_minimum,
                )?;
                worker.work.routed(batch, true)?;
                completed.push(recording.last());
            }
        }
        recording.join(&transfers)?;
        let distributed = recording.last();
        completed.push(distributed);
        for worker in &mut self.workers[1..] {
            recording.resume(distributed);
            cuda_memory::select(worker.partition.device)?;
            worker.work.routed(batch, false)?;
            completed.push(recording.last());
        }
        recording.join(&completed)?;
        let ready = recording.last();
        let mut results = Vec::with_capacity(partitions);
        for (rank, worker) in self.workers.iter().enumerate() {
            recording.resume(ready);
            cuda_memory::select(worker.partition.device)?;
            cuda_memory::check(unsafe {
                combine_channels(
                    worker.work.endpoints.address,
                    self.input.address,
                    rows,
                    devices,
                    rank.try_into()?,
                )
            })?;
            results.push(recording.last());
        }
        cuda_memory::select(primary)?;
        recording.join(&results)
    }

    pub(super) fn forward_device(&mut self, layer: usize, batch: usize) -> Result<&DeviceBuffer> {
        let key = (layer, batch);
        if !self.computations.contains_key(&key) {
            let graph = Graph::define(|recording| self.compute(recording, layer, batch))?;
            self.computations.insert(key, graph);
        }
        self.computations[&key].launch()?;
        Ok(&self.input)
    }

    pub(super) fn verify_schedule(
        &mut self,
        layers: std::ops::Range<usize>,
        batch: usize,
    ) -> Result<()> {
        let partitions = self.workers.len();
        measure!(
            "expert_schedule",
            layers.len() * partitions * 2 * size_of::<i32>()
        );
        let statistics = self
            .statistics
            .host_mut(self.statistics.size)?
            .as_chunks::<2>()
            .0;
        for layer in layers {
            let row = &statistics[layer * partitions..(layer + 1) * partitions];
            ensure!(
                row.iter().all(|&[count, samples]| samples >= 0
                    && samples <= count
                    && samples as usize <= batch)
                    && row.iter().map(|entry| entry[0]).sum::<i32>() as usize == batch * ACTIVE,
                "invalid expert assignments at layer {layer}"
            );
            #[cfg(feature = "inference-profile")]
            {
                let stripe = WIDTH * size_of::<f32>() / partitions;
                let remote = &row[1..];
                let sources = stripe * batch * remote.len();
                let targets = remote
                    .iter()
                    .map(|&[_, samples]| samples as usize)
                    .sum::<usize>();
                let metadata = remote
                    .iter()
                    .map(|&[count, _]| {
                        batch * (partitions * 2 * size_of::<u64>() + ACTIVE * size_of::<i32>())
                            + (1 + count as usize * 3) * size_of::<u64>()
                    })
                    .sum::<usize>();
                measure!("dispatch_metadata_write", metadata);
                measure!("source_stripe_read", sources);
                measure!("shared_stripe_read", sources);
                measure!("result_stripe_write", sources);
                measure!("dispatch_stripe_write", targets * stripe * remote.len() / 2);
                measure!("combine_stripe_read", targets * stripe * remote.len());
            }
        }
        Ok(())
    }

    pub(super) fn forward(&mut self, layer: usize, batch: usize) -> Result<Vec<f32>> {
        let mut output = self.forward_device(layer, batch)?.download(batch * WIDTH)?;
        self.verify_schedule(layer..layer + 1, batch)?;
        for value in &mut output {
            *value = Float16E8M7::from_f32(*value).to_f32();
        }
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "non-finite expert output"
        );
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_partition(rank: usize, device: i32) -> Result<Worker> {
        let work = ExpertWorkspace::new(device, 1)?;
        let routed = ACTIVE * ROUTED_BYTES;
        let bytes = routed
            + if rank == 0 {
                SHARED_BYTES + COUNT * WIDTH * 4
            } else {
                0
            };
        let mut mapping = DeviceMapping::allocate_bytes(bytes)?;
        let mut matrix = vec![114u8; ROUTED_BYTES / 3];
        for index in 0..ACTIVE {
            matrix[..MATRIX / 2].fill(0x11 * (1 + index as u8));
            for part in 0..3 {
                mapping.upload_bytes(index * ROUTED_BYTES + part * matrix.len(), &matrix)?;
            }
        }
        if rank == 0 {
            let mut matrix = vec![114u8; SHARED_BYTES / 3];
            matrix[..MATRIX].fill(56);
            for part in 0..3 {
                mapping.upload_bytes(routed + part * matrix.len(), &matrix)?;
            }
            let mut router = vec![0f32; WIDTH * COUNT];
            for index in 0..ACTIVE {
                router[index * WIDTH] = 1.;
                router[index * WIDTH + 1] = (index % 2) as f32;
                router[(ACTIVE + index) * WIDTH + 1] = (index % 2) as f32;
                router[(ACTIVE + index) * WIDTH] = -1.;
            }
            mapping.upload((routed + SHARED_BYTES) / 4, &router)?;
        }
        Ok(Worker {
            partition: Partition {
                device,
                identity: String::new(),
                start: rank * ACTIVE,
                count: ACTIVE,
                bytes,
            },
            weights: BTreeMap::from([(0, mapping)]),
            work,
        })
    }

    fn expert_outputs(peer: i32) -> Result<Vec<f32>> {
        cuda_memory::select(0)?;
        let mut bias = DeviceBuffer::new(COUNT)?;
        bias.upload(0, &[0.; COUNT])?;
        let mut experts = Experts::new(
            vec![test_partition(0, 0)?, test_partition(1, peer)?],
            BTreeMap::from([(0, bias)]),
            1.5,
            0,
        )?;
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for value in [1., -2., -0.5, 3., -1., 2., 1.5, -4.] {
            let mut input = [value; WIDTH];
            input[1] = if value == 3. { 12. } else { 0. };
            experts.upload_input(&input)?;
            experts.select_device(0, 1)?;
            let routes = experts.selected(1)?;
            if value == 3. {
                assert_eq!(
                    routes.iter().map(|route| route.expert).collect::<Vec<_>>(),
                    [1, 3, 5, 7, 9, 11]
                );
            } else {
                assert_eq!(routes[0].expert, if value > 0. { 0 } else { ACTIVE });
            }
            expected.extend(experts.forward(0, 1)?);
            inputs.extend(input);
        }
        assert_eq!(experts.schedules.len(), 1);
        assert!(expected.iter().all(|&value| value != 0.));
        for batch in [2, 4, 5, 8, 1] {
            experts.upload_input(&inputs[..batch * WIDTH])?;
            experts.select_device(0, batch)?;
            assert_eq!(experts.forward(0, batch)?, expected[..batch * WIDTH]);
        }
        experts.upload_input(&inputs)?;
        experts.select_device(0, 8)?;
        let mut reference = experts.forward_device(0, 8)?.download(inputs.len())?;
        let graph = Graph::define(|recording| {
            experts.append(recording, 0, 8)?;
            Ok(())
        })?;
        for _ in 0..3 {
            inputs.rotate_left(WIDTH);
            reference.rotate_left(WIDTH);
            experts.upload_input(&inputs)?;
            graph.launch()?;
            experts.verify_schedule(0..1, 8)?;
            assert_eq!(experts.input.download(inputs.len())?, reference);
        }
        assert_eq!(experts.schedules.len(), 2);
        Ok(expected)
    }

    #[test]
    fn batched_experts_match_individual_positions_across_partitions() -> Result<()> {
        expert_outputs(0)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires two CUDA devices with bidirectional peer access"]
    fn peer_reads_match_local_experts() -> Result<()> {
        let local = expert_outputs(0)?;
        cuda_memory::connect(&[0, 1])?;
        assert_eq!(expert_outputs(1)?, local);
        Ok(())
    }

    fn exchange(devices: &[i32; 8]) -> Result<()> {
        let mut workers = devices
            .iter()
            .enumerate()
            .map(|(rank, &device)| test_partition(rank, device))
            .collect::<Result<Vec<_>>>()?;
        cuda_memory::select(devices[0])?;
        let mut router = vec![0.; COUNT * WIDTH];
        for rank in 0..8 {
            router[rank * ACTIVE * WIDTH + rank] = 1.;
        }
        for expert in 0..ACTIVE {
            router[expert * WIDTH + 8] = 1.;
        }
        workers[0]
            .weights
            .get_mut(&0)
            .unwrap()
            .upload((ACTIVE * ROUTED_BYTES + SHARED_BYTES) / 4, &router)?;
        let mut bias = DeviceBuffer::new(COUNT)?;
        bias.upload(0, &[0.; COUNT])?;
        let mut experts = Experts::new(workers, BTreeMap::from([(0, bias)]), 1., 0)?;
        let mut routes_seen = [false; 8];
        for batch in [8, 1, 5, 9, 8] {
            let mut inputs = vec![0.; batch * WIDTH];
            for (sample, row) in inputs.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                for (column, value) in row.iter_mut().enumerate() {
                    *value = ((column * 3 + sample + column / 640) % 13 + 1) as f32 * 0.125;
                }
                for (rank, value) in row[..8].iter_mut().enumerate() {
                    *value = ((rank + sample) % 8 + 1) as f32;
                }
                row[8] = if sample == 8 || batch == 1 { 16. } else { 0. };
            }
            experts.upload_input(&inputs)?;
            experts.select_device(0, batch)?;
            let output = experts.forward_device(0, batch)?.download(inputs.len())?;
            experts.verify_schedule(0..1, batch)?;
            let routes = experts.selected(batch)?;
            let mut expected = vec![0.; inputs.len()];
            for (rank, worker) in experts.workers.iter().enumerate() {
                cuda_memory::select(worker.partition.device)?;
                let distributed: Vec<_> = worker
                    .work
                    .input
                    .download(inputs.len())?
                    .into_iter()
                    .map(|bits| Float16E8M7::from_bits(bits).to_f32())
                    .collect();
                let sums = worker.work.sum.download(inputs.len())?;
                for (sample, selected) in routes.as_chunks::<ACTIVE>().0.iter().enumerate() {
                    let active = selected.iter().any(|route| route.expert / ACTIVE == rank);
                    routes_seen[rank] |= active;
                    let range = sample * WIDTH..(sample + 1) * WIDTH;
                    if rank == 0 || active {
                        assert_eq!(distributed[range.clone()], inputs[range.clone()]);
                        for index in range {
                            expected[index] += sums[index];
                        }
                    }
                }
            }
            cuda_memory::select(devices[0])?;
            assert_eq!(output, expected);
        }
        assert!(routes_seen.into_iter().all(|active| active));
        Ok(())
    }

    #[test]
    fn eight_partitions_exchange_every_channel() -> Result<()> {
        exchange(&[0; 8])
    }

    #[test]
    #[ignore = "requires eight CUDA devices with all-to-all peer access"]
    fn eight_devices_exchange_every_channel() -> Result<()> {
        let devices = [0, 1, 2, 3, 4, 5, 6, 7];
        cuda_memory::connect(&devices)?;
        exchange(&devices)
    }

    #[test]
    fn routing_bias_only_changes_membership() -> Result<()> {
        let mut bias = vec![0.0; COUNT];
        let expected = [0, 47, 48, 191, 254, 383];
        for (index, expert) in expected.iter().enumerate() {
            bias[*expert] = index as f32 + 1.0;
        }
        let mut scores = DeviceBuffer::new(COUNT)?;
        scores.upload(0, &[0.; COUNT])?;
        let mut priorities = DeviceBuffer::new(COUNT)?;
        priorities.upload(0, &bias)?;
        let output = DeviceBuffer::new(ACTIVE * 2)?;
        let route = |scores: &DeviceBuffer| {
            cuda_memory::check(unsafe {
                route_experts(scores.address, priorities.address, output.address, 1, 1.5)
            })
        };
        route(&scores)?;
        let routes = read_routes(&output, 1)?;
        assert_eq!(
            routes.iter().map(|r| r.expert).collect::<Vec<_>>(),
            expected
        );
        assert!(
            routes
                .iter()
                .all(|item| (item.coefficient - 0.25).abs() < 1e-6)
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            scores.upload(1, &[invalid])?;
            route(&scores)?;
            assert!(read_routes(&output, 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn device_order_partitions_all_experts() -> Result<()> {
        let devices = placement(b"[7,6,5,4,3,2,1,0]")?;
        assert_eq!(devices[0], 7);
        assert_eq!(COUNT / devices.len(), 48);
        assert_eq!(ROUTED_BYTES * 48, 902430720);
        for invalid in ["[]", "[0,0]", "[-1]", "[0,1,2]"] {
            assert!(placement(invalid.as_bytes()).is_err());
        }
        Ok(())
    }
}
