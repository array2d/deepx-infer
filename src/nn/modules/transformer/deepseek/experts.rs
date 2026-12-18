use super::{PLACEMENT, READY, computation::ExpertWorkspace};
use crate::{
    storage::cuda_memory,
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

impl Worker {
    fn local(&self, routes: &[Route]) -> impl Iterator<Item = (usize, f32)> {
        let start = self.partition.start;
        let end = start + self.partition.count;
        routes
            .iter()
            .filter(move |route| (start..end).contains(&route.expert))
            .map(move |route| (route.expert - start, route.coefficient))
    }

    fn evaluate(&mut self, layer: usize, routes: &[Route], mut first: bool) -> Result<()> {
        let selected: Vec<_> = self.local(routes).collect();
        for (index, coefficient) in selected {
            self.work.apply(
                &self.weights[&layer],
                index * ROUTED_BYTES,
                true,
                coefficient,
                first,
            )?;
            first = false;
        }
        Ok(())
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

fn route(mut scores: Vec<f32>, bias: &[f32], scale: f32) -> Result<Vec<Route>> {
    ensure!(
        scores.len() == COUNT
            && bias.len() == COUNT
            && scores.iter().chain(bias).all(|value| value.is_finite()),
        "invalid router scores"
    );
    for value in &mut scores {
        *value = (value.max(0.0) + (-value.abs()).exp().ln_1p()).sqrt();
    }
    let mut indices: Vec<_> = (0..COUNT).collect();
    let priority = |index: usize| scores[index] + bias[index];
    indices.select_nth_unstable_by(ACTIVE, |&left, &right| {
        priority(right)
            .total_cmp(&priority(left))
            .then(left.cmp(&right))
    });
    indices.truncate(ACTIVE);
    indices.sort_unstable();
    let total = indices.iter().map(|&index| scores[index]).sum::<f32>() + 1e-20;
    Ok(indices
        .into_iter()
        .map(|expert| Route {
            expert,
            coefficient: scores[expert] / total * scale,
        })
        .collect())
}

pub struct Experts {
    workers: Vec<Worker>,
    biases: BTreeMap<usize, Vec<f32>>,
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
            let work = ExpertWorkspace::new(partition.device, WIDTH, INTERMEDIATE)?;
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
        let mut biases = BTreeMap::new();
        for layer in layers {
            let bias = store.weight_page(&format!("deepseek/layers/{layer}/ffn/gate/bias"), 0)?;
            biases.insert(
                layer,
                bytemuck::try_cast_slice(bias)
                    .map_err(|_| anyhow::anyhow!("unaligned bias"))?
                    .to_vec(),
            );
        }
        Ok(Self {
            workers,
            biases,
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

    pub fn select(&mut self, layer: usize, input: &[f32]) -> Result<Vec<Route>> {
        measure!("route");
        let bias = self.biases.get(&layer).context("unloaded layer")?;
        let primary = &mut self.workers[0];
        let input: Vec<_> = input
            .iter()
            .map(|&value| Float16E8M7::from_f32(value).to_f32())
            .collect();
        let scores = primary
            .work
            .scores(&primary.weights[&layer], &input, COUNT)?;
        route(scores, bias, self.scale)
    }

    pub fn forward(&mut self, layer: usize, routes: &[Route]) -> Result<Vec<f32>> {
        measure!("expert_execution");
        let (primary, peers) = self.workers.split_first_mut().unwrap();
        primary.work.apply(
            &primary.weights[&layer],
            primary.partition.count * ROUTED_BYTES,
            false,
            1.0,
            true,
        )?;
        primary.evaluate(layer, routes, false)?;
        for peer in peers {
            if peer.local(routes).next().is_none() {
                continue;
            }
            measure!("peer_round_trip");
            peer.work.receive(&primary.work)?;
            peer.evaluate(layer, routes, true)?;
            primary.work.merge(&peer.work)?;
        }
        let mut output = primary.work.output()?;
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

    #[test]
    fn routing_bias_only_changes_membership() -> Result<()> {
        let mut bias = vec![0.0; COUNT];
        let expected = [0, 47, 48, 191, 254, 383];
        for (index, expert) in expected.iter().enumerate() {
            bias[*expert] = index as f32 + 1.0;
        }
        let routes = route(vec![0.0; COUNT], &bias, 1.5)?;
        assert_eq!(
            routes.iter().map(|r| r.expert).collect::<Vec<_>>(),
            expected
        );
        assert!(
            routes
                .iter()
                .all(|item| (item.coefficient - 0.25).abs() < 1e-6)
        );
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
