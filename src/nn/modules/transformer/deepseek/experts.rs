use super::{PLACEMENT, READY, computation::ExpertWorkspace};
use crate::{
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

struct Assignments {
    records: Vec<[u64; 3]>,
    indices: Vec<[i32; ACTIVE]>,
}

impl Assignments {
    fn new(batch: usize) -> Self {
        Self {
            records: Vec::new(),
            indices: vec![[-1; ACTIVE]; batch],
        }
    }

    fn push(&mut self, slot: usize, address: u64, coefficient: f32) {
        let sample = slot / ACTIVE;
        self.indices[sample][slot % ACTIVE] = self.records.len() as i32;
        self.records
            .push([address, sample as u64, coefficient.to_bits() as u64]);
    }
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
    fn route_experts(
        logits: *const f32,
        bias: *const f32,
        result: *mut f32,
        batch: i32,
        scale: f32,
    ) -> i32;
}

fn route(
    scores: &DeviceBuffer,
    bias: &DeviceBuffer,
    output: &mut DeviceBuffer,
    batch: usize,
    scale: f32,
) -> Result<Vec<Route>> {
    let length = batch * ACTIVE * 2;
    ensure!(
        batch * COUNT <= scores.size && bias.size == COUNT && length <= output.size,
        "router shape"
    );
    measure!("mapped_write", length * size_of::<f32>());
    cuda_memory::check(unsafe {
        route_experts(
            scores.address,
            bias.address,
            output.address,
            batch.try_into()?,
            scale,
        )
    })?;
    output
        .host_mut(length)?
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
    workers: Vec<Worker>,
    biases: BTreeMap<usize, DeviceBuffer>,
    routes: DeviceBuffer,
    scale: f32,
}

impl Experts {
    pub(super) fn primary(&self) -> i32 {
        self.workers[0].partition.device
    }

    pub fn load(store: &mut Store, only: Option<usize>) -> Result<Self> {
        let (devices, layers) = partitions(store, only)?;
        let primary = devices[0].device;
        let scale = serde_json::from_slice(
            store.read("/model/deepseek/parameters/routed_scaling_factor")?,
        )?;
        let _guard = store.lock("device-weights")?;
        let mut workers = Vec::new();
        for partition in devices {
            if partition.device != primary {
                cuda_memory::connect(primary, partition.device)?;
            }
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
        Ok(Self {
            workers,
            biases,
            routes: DeviceBuffer::mapped(ACTIVE * 2)?,
            scale,
        })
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

    pub(super) fn upload_input(&self, input: &[f32]) -> Result<DeviceBuffer> {
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(WIDTH),
            "router input shape"
        );
        cuda_memory::select(self.primary())?;
        let mut values = DeviceBuffer::new(input.len())?;
        values.upload(
            0,
            &input
                .iter()
                .copied()
                .map(super::text::round)
                .collect::<Vec<_>>(),
        )?;
        Ok(values)
    }

    pub(super) fn select_device(
        &mut self,
        layer: usize,
        input: &DeviceBuffer,
        batch: usize,
    ) -> Result<Vec<Route>> {
        measure!("route");
        let bias = self.biases.get(&layer).context("unloaded layer")?;
        let primary = &mut self.workers[0];
        primary.work.reserve(batch)?;
        let scores = primary
            .work
            .scores(&primary.weights[&layer], input, batch)?;
        if self.routes.size < batch * ACTIVE * 2 {
            self.routes = DeviceBuffer::mapped(batch * ACTIVE * 2)?;
        }
        route(scores, bias, &mut self.routes, batch, self.scale)
    }

    pub(super) fn forward_device(
        &mut self,
        layer: usize,
        input: &DeviceBuffer,
        routes: &[Route],
    ) -> Result<&DeviceBuffer> {
        measure!("expert_execution");
        ensure!(
            !routes.is_empty() && routes.len().is_multiple_of(ACTIVE),
            "invalid routes"
        );
        let batch = routes.len() / ACTIVE;
        ensure!(batch * WIDTH <= input.size, "expert input length");
        let mut plans: Vec<_> = self
            .workers
            .iter()
            .map(|_| Assignments::new(batch))
            .collect();
        let count = self.workers[0].partition.count;
        let mut sorted: Vec<_> = routes.iter().enumerate().collect();
        sorted.sort_by_key(|(_, route)| route.expert);
        for (slot, route) in sorted {
            let rank = route.expert / count;
            let worker = self.workers.get(rank).context("invalid expert")?;
            let address = worker.weights[&layer]
                .address()
                .cast::<u8>()
                .wrapping_add((route.expert % count) * ROUTED_BYTES);
            plans[rank].push(slot, address as u64, route.coefficient);
        }
        let (primary, peers) = self.workers.split_first_mut().unwrap();
        let (local, remote) = plans.split_first().unwrap();
        for (peer, plan) in peers
            .iter_mut()
            .zip(remote)
            .filter(|(_, plan)| !plan.records.is_empty())
        {
            measure!("peer_dispatch");
            cuda_memory::select(peer.partition.device)?;
            peer.work.reserve(batch)?;
            peer.work.prepare(&plan.records, &plan.indices)?;
            {
                measure!("peer_input_read", batch * WIDTH * size_of::<f32>());
                peer.work.quantize(input, batch)?;
            }
            peer.work.routed(batch, plan.records.len(), false)?;
            peer.work.complete()?;
        }
        cuda_memory::select(primary.partition.device)?;
        if !local.records.is_empty() {
            primary.work.prepare(&local.records, &local.indices)?;
        }
        primary.work.quantize(input, batch)?;
        primary
            .work
            .shared(&primary.weights[&layer], count * ROUTED_BYTES, batch)?;
        if !local.records.is_empty() {
            primary.work.routed(batch, local.records.len(), true)?;
        }
        for (peer, _) in peers
            .iter()
            .zip(remote)
            .filter(|(_, plan)| !plan.records.is_empty())
        {
            primary.work.merge(&peer.work, batch)?;
        }
        Ok(&primary.work.sum)
    }

    pub(super) fn forward(
        &mut self,
        layer: usize,
        input: &DeviceBuffer,
        routes: &[Route],
    ) -> Result<Vec<f32>> {
        let mut output = self
            .forward_device(layer, input, routes)?
            .download(routes.len() / ACTIVE * WIDTH)?;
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
        let mut experts = Experts {
            biases: BTreeMap::from([(0, bias)]),
            routes: DeviceBuffer::mapped(ACTIVE * 2)?,
            workers: vec![test_partition(0, 0)?, test_partition(1, peer)?],
            scale: 1.5,
        };
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for value in [1., -2., -0.5, 3., -1., 2., 1.5, -4.] {
            let mut input = [value; WIDTH];
            input[1] = if value == 3. { 12. } else { 0. };
            let values = experts.upload_input(&input)?;
            let routes = experts.select_device(0, &values, 1)?;
            if value == 3. {
                assert_eq!(
                    routes.iter().map(|route| route.expert).collect::<Vec<_>>(),
                    [1, 3, 5, 7, 9, 11]
                );
            } else {
                assert_eq!(routes[0].expert, if value > 0. { 0 } else { ACTIVE });
            }
            expected.extend(experts.forward(0, &values, &routes)?);
            inputs.extend(input);
        }
        assert!(expected.iter().all(|&value| value != 0.));
        for batch in [2, 4, 5, 8, 1] {
            let values = experts.upload_input(&inputs[..batch * WIDTH])?;
            let routes = experts.select_device(0, &values, batch)?;
            assert_eq!(
                experts.forward(0, &values, &routes)?,
                expected[..batch * WIDTH]
            );
        }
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
        cuda_memory::connect(0, 1)?;
        assert_eq!(expert_outputs(1)?, local);
        Ok(())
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
        let mut output = DeviceBuffer::mapped(ACTIVE * 2)?;
        let routes = route(&scores, &priorities, &mut output, 1, 1.5)?;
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
            assert!(route(&scores, &priorities, &mut output, 1, 1.5).is_err());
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
