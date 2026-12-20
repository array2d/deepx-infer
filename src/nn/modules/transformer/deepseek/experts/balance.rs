use super::{COUNT, LAYERS, ROUTED_BYTES, SHARED_BYTES, Worker};
use crate::storage::{
    DeviceMapping, Store,
    cuda_memory::{self, DeviceBuffer},
};
use anyhow::{Result, ensure};
use serde_json::Value;

pub const REPLICAS: &str = "/inference/device/experts/replicas_per_device";
pub const RELOCATE: &str = "/inference/device/experts/relocate";
pub const INTERVAL: &str = "/inference/device/experts/rebalance_steps";
pub const SHARED_MINIMUM: &str = "/inference/device/experts/shared_minimum_batch";
const LOAD: &str = "/execution/experts/statistics/expert_tokens";
const OWNERS: &str = "/execution/experts/placement/stripe_devices";
const PLACEMENT: &str = "/execution/experts/placement/replica_experts";
const STEPS: &str = "/execution/experts/placement/updates";
const STRIPES: usize = 8;

pub fn configure(store: &mut Store, key: &str, text: &str) -> Result<()> {
    let value: u32 = text.parse()?;
    ensure!(
        key != REPLICAS || value <= 8,
        "at most eight additional experts per device per layer"
    );
    ensure!(
        key != INTERVAL || value <= 1_000_000,
        "invalid observation interval"
    );
    store
        .allocate_typed(key, 4, "uint32")?
        .copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn read(store: &mut Store, path: &str) -> Result<usize> {
    if !store.contains(path)? {
        return Ok(0);
    }
    Ok(u32::from_le_bytes(store.read(path)?.try_into()?) as usize)
}

pub fn settings(store: &mut Store) -> Result<serde_json::Map<String, Value>> {
    let mut settings = serde_json::Map::new();
    for key in [REPLICAS, INTERVAL, SHARED_MINIMUM] {
        if store.contains(key)? {
            settings.insert(key.into(), read(store, key)?.into());
        }
    }
    for key in [super::super::PARALLEL_VOCABULARY, RELOCATE] {
        if store.contains(key)? {
            settings.insert(key.into(), (store.read(key)? == [1]).into());
        }
    }
    Ok(settings)
}

pub fn snapshot(store: &mut Store, plan: &mut Value) -> Result<()> {
    let _guard = store.lock("inference")?;
    plan.as_object_mut().unwrap().extend(settings(store)?);
    if store.contains(STEPS)? {
        plan[STEPS] = read(store, STEPS)?.into();
    }
    if store.contains(OWNERS)? {
        plan[OWNERS] = serde_json::json!(store.read(OWNERS)?);
    }
    if store.contains(PLACEMENT)? {
        let ids = store
            .read(PLACEMENT)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| u16::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        plan[PLACEMENT] = serde_json::json!(ids);
    }
    Ok(())
}

pub fn record(store: &mut Store, bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() == LAYERS * COUNT * 4,
        "expected [40][384]uint32 expert counts"
    );
    let _guard = store.lock("inference")?;
    store
        .allocate_typed(LOAD, bytes.len(), "[40][384]uint32")?
        .copy_from_slice(bytes);
    Ok(())
}

struct Placement {
    replicas: Vec<u16>,
    stripes: Vec<[usize; STRIPES]>,
}

fn distribute(load: &[u32], devices: usize, slots: usize, relocate: bool) -> Placement {
    let count = load.len() / devices;
    let mut stripes: Vec<_> = (0..load.len())
        .map(|expert| [expert / count; STRIPES])
        .collect();
    let mut work: Vec<u64> = load
        .chunks_exact(count)
        .map(|row| row.iter().map(|&x| u64::from(x) * STRIPES as u64).sum())
        .collect();
    let mut replicas = vec![u16::MAX; devices * slots];
    let mut occupied = vec![0; devices];
    for _ in 0..slots * devices {
        let mut best = None;
        for (expert, &weight) in load.iter().enumerate().filter(|(_, n)| **n != 0) {
            let source = expert / count;
            let available = stripes[expert]
                .iter()
                .filter(|&&owner| owner == source)
                .count();
            if available < 2 {
                continue;
            }
            for target in 0..devices {
                if occupied[target] == slots
                    || stripes[expert].contains(&target)
                    || work[source] <= work[target]
                {
                    continue;
                }
                let difference = work[source] - work[target];
                let unit = u64::from(weight);
                let pieces = if relocate {
                    available as u64
                } else {
                    ((difference + unit) / (2 * unit)).min((available / 2) as u64)
                };
                let transfer = pieces * unit;
                if transfer == 0 || transfer >= difference {
                    continue;
                }
                let gain = u128::from(transfer) * u128::from(difference - transfer);
                let proposal = (gain, expert, target, pieces, transfer);
                if best.is_none_or(|previous| proposal > previous) {
                    best = Some(proposal);
                }
            }
        }
        let Some((_, expert, target, pieces, transfer)) = best else {
            break;
        };
        let source = expert / count;
        work[source] -= transfer;
        work[target] += transfer;
        replicas[target * slots + occupied[target]] = expert as u16;
        occupied[target] += 1;
        let mut remaining = pieces;
        for step in [0, 4, 2, 6, 1, 5, 3, 7] {
            let stripe = &mut stripes[expert][(step + expert) % STRIPES];
            if *stripe == source {
                *stripe = target;
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
    Placement { replicas, stripes }
}

pub(super) struct Balance {
    slots: usize,
    relocate: bool,
    shared_minimum: usize,
    interval: usize,
    observed: usize,
    updates: u32,
    previous: Vec<u16>,
    weights: Vec<Option<DeviceMapping>>,
    private: Option<Store>,
    pub(super) addresses: DeviceBuffer<u64>,
    pub(super) histogram: Option<DeviceBuffer<i32>>,
    pub(super) outputs: DeviceBuffer<u64>,
}

impl Balance {
    pub(super) fn load(store: &mut Store, workers: &[Worker]) -> Result<Option<Self>> {
        let mut private = super::super::private_plan()?;
        let settings = private.as_mut().unwrap_or(store);
        let _guard = settings.lock("inference")?;
        let slots = read(settings, REPLICAS)?;
        let interval = read(settings, INTERVAL)?;
        let relocate = settings.contains(RELOCATE)? && settings.read(RELOCATE)? == [1];
        ensure!(
            slots != 0 || (!relocate && interval == 0),
            "expert reassignment needs replica slots"
        );
        let shared_minimum = read(settings, SHARED_MINIMUM)?;
        if slots == 0 && shared_minimum == 0 {
            return Ok(None);
        }
        let devices = workers.len();
        ensure!(
            devices > 1 && workers.iter().all(|w| w.weights.len() == LAYERS),
            "parallel experts require all layers and multiple devices"
        );
        ensure!(
            slots <= 8 && (slots == 0 || interval > 0 || settings.contains(LOAD)?),
            "provide expert counts or configure an observation interval"
        );
        let load = if slots != 0 && settings.contains(LOAD)? {
            let bytes = settings.read(LOAD)?;
            ensure!(
                bytes.len() == LAYERS * COUNT * 4,
                "invalid expert histogram"
            );
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect()
        } else {
            vec![0; LAYERS * COUNT]
        };
        drop(_guard);
        let mut plan = Self::allocate(workers, slots, relocate, shared_minimum, interval, private)?;
        plan.install(store, workers, &load)?;
        Ok(Some(plan))
    }

    pub(super) fn allocate(
        workers: &[Worker],
        slots: usize,
        relocate: bool,
        shared_minimum: usize,
        interval: usize,
        private: Option<Store>,
    ) -> Result<Self> {
        let primary = &workers[0];
        let mut weights = Vec::new();
        for worker in workers {
            let device = worker.partition.device;
            cuda_memory::select(device)?;
            let peers: Vec<_> = workers
                .iter()
                .map(|w| w.partition.device)
                .filter(|&d| d != device)
                .collect();
            if slots != 0 || (worker.partition.start == 0 && shared_minimum != 0) {
                for original in worker.weights.values() {
                    original.share(&peers)?;
                }
            }
        }
        for worker in workers {
            cuda_memory::select(worker.partition.device)?;
            let shared = shared_minimum != 0 && worker.partition.start != 0;
            let bytes = workers[0].weights.len()
                * (slots * ROUTED_BYTES + usize::from(shared) * SHARED_BYTES);
            let allocation = (bytes != 0)
                .then(|| DeviceMapping::allocate_bytes(bytes))
                .transpose()?;
            if shared {
                for (&layer, source) in &primary.weights {
                    let offset = primary.partition.count * ROUTED_BYTES;
                    cuda_memory::copy_shard(
                        allocation.as_ref().unwrap(),
                        layer * SHARED_BYTES,
                        &[(
                            source.address().cast::<u8>().wrapping_add(offset),
                            SHARED_BYTES,
                        )],
                    )?;
                }
            }
            weights.push(allocation);
        }
        cuda_memory::select(primary.partition.device)?;
        let layers = primary.weights.len();
        Ok(Self {
            slots,
            relocate,
            shared_minimum,
            interval,
            observed: 0,
            updates: 0,
            previous: Vec::new(),
            weights,
            private,
            addresses: DeviceBuffer::new(layers * COUNT * STRIPES)?,
            histogram: (interval > 0)
                .then(|| DeviceBuffer::mapped(LAYERS * COUNT))
                .transpose()?,
            outputs: DeviceBuffer::new(7)?,
        })
    }

    pub(super) fn reserve(&mut self, batch: usize) -> Result<()> {
        if self.outputs.size < batch * 7 {
            self.outputs = DeviceBuffer::new(batch * 7)?;
        }
        Ok(())
    }

    pub(super) fn shared_rows(&self, batch: usize, devices: usize) -> usize {
        if self.shared_minimum != 0 && batch >= self.shared_minimum && batch.is_multiple_of(devices)
        {
            batch / devices
        } else {
            batch
        }
    }

    pub(super) fn shared(&self, rank: usize, layer: usize) -> (&DeviceMapping, usize) {
        (self.weights[rank].as_ref().unwrap(), layer * SHARED_BYTES)
    }

    pub(super) fn install(
        &mut self,
        store: &mut Store,
        workers: &[Worker],
        load: &[u32],
    ) -> Result<()> {
        let devices = workers.len();
        let count = workers[0].partition.count;
        let layers = workers[0].weights.len();
        let mut table = vec![[0u64; STRIPES]; layers * COUNT];
        let mut replicas = Vec::with_capacity(layers * devices * self.slots);
        for layer in 0..layers {
            let start = layer * COUNT;
            let plan = distribute(
                &load[start..start + devices * count],
                devices,
                self.slots,
                self.relocate,
            );
            for (expert, targets) in plan.stripes.iter().enumerate() {
                for (stripe, &target) in targets.iter().enumerate() {
                    let primary = expert / count;
                    let address = if target == primary {
                        workers[primary].weights[&layer].address() as usize
                            + expert % count * ROUTED_BYTES
                    } else {
                        let slot = plan.replicas[target * self.slots..(target + 1) * self.slots]
                            .iter()
                            .position(|&id| id == expert as u16)
                            .unwrap();
                        self.weights[target].as_ref().unwrap().address() as usize
                            + self.offset(target, layer, slot, layers)
                    };
                    assert_eq!(address % 8, 0);
                    table[start + expert][stripe] = address as u64 | target as u64;
                }
            }
            replicas.extend(plan.replicas);
        }
        for (target, worker) in workers.iter().enumerate() {
            cuda_memory::select(worker.partition.device)?;
            for layer in 0..layers {
                for slot in 0..self.slots {
                    let index = (layer * devices + target) * self.slots + slot;
                    let id = replicas[index];
                    if id == u16::MAX || self.previous.get(index) == Some(&id) {
                        continue;
                    }
                    let expert = id as usize;
                    let source = workers[expert / count].weights[&layer]
                        .address()
                        .cast::<u8>()
                        .wrapping_add(expert % count * ROUTED_BYTES);
                    cuda_memory::copy_shard(
                        self.weights[target].as_ref().unwrap(),
                        self.offset(target, layer, slot, layers),
                        &[(source, ROUTED_BYTES)],
                    )?;
                }
            }
        }
        cuda_memory::select(workers[0].partition.device)?;
        self.addresses.upload(0, table.as_flattened())?;
        self.observed = 0;
        self.previous = replicas;
        self.updates += 1;
        let settings = self.private.as_mut().unwrap_or(store);
        let _guard = settings.lock("inference")?;
        let owners = settings.allocate_typed(
            OWNERS,
            table.len() * STRIPES,
            &format!("[{layers}][{COUNT}][{STRIPES}]uint8"),
        )?;
        for (owner, &tagged) in owners.iter_mut().zip(table.as_flattened()) {
            *owner = (tagged & 7) as u8;
        }
        if self.slots > 0 {
            let kind = format!("[{layers}][{devices}][{}]uint16", self.slots);
            settings
                .allocate_typed(PLACEMENT, self.previous.len() * 2, &kind)?
                .copy_from_slice(bytemuck::cast_slice(&self.previous));
        }
        settings
            .allocate_typed(STEPS, 4, "uint32")?
            .copy_from_slice(&self.updates.to_le_bytes());
        Ok(())
    }

    fn offset(&self, rank: usize, layer: usize, slot: usize, layers: usize) -> usize {
        let shared = usize::from(rank != 0 && self.shared_minimum != 0) * layers * SHARED_BYTES;
        shared + (layer * self.slots + slot) * ROUTED_BYTES
    }

    pub(super) fn observe(&mut self, store: &mut Store, workers: &[Worker]) -> Result<()> {
        if self.interval == 0 {
            return Ok(());
        }
        self.observed += 1;
        if self.observed < self.interval {
            return Ok(());
        }
        let mut histogram = self.histogram.take().unwrap();
        let result = histogram.host_mut(LAYERS * COUNT).and_then(|counts| {
            measure!("expert_histogram", std::mem::size_of_val(counts));
            record(
                self.private.as_mut().unwrap_or(store),
                bytemuck::cast_slice(counts),
            )?;
            self.install(store, workers, bytemuck::cast_slice(counts))?;
            counts.fill(0);
            Ok(())
        });
        self.histogram = Some(histogram);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replicas_retain_local_weights_and_only_copy_hot_experts() {
        let mut load = vec![0; COUNT];
        for expert in [218, 234, 235, 236] {
            load[expert] = 400;
        }
        let placement = distribute(&load, 8, 1, false);
        let mut totals = [0; 8];
        for (expert, stripes) in placement.stripes.iter().enumerate() {
            assert!(stripes.contains(&(expert / 48)));
            for &device in stripes {
                if device != expert / 48 {
                    assert_eq!(placement.replicas[device], expert as u16);
                }
                totals[device] += load[expert];
            }
        }
        assert!(totals.into_iter().max().unwrap() < 8 * 1600 / 2);
        assert_eq!(totals.iter().sum::<u32>(), 8 * 1600);
    }

    #[test]
    fn relocation_keeps_one_active_owner_per_expert() {
        let mut load = [0; COUNT];
        load[..6].fill(100);
        let plan = distribute(&load, 8, 1, true);
        let owners: std::collections::BTreeSet<_> =
            plan.stripes[..6].iter().map(|row| row[0]).collect();
        assert_eq!(owners.len(), 6);
        assert!(plan.stripes.iter().all(|row| row == &[row[0]; STRIPES]));
    }

    #[test]
    fn uniform_load_stays_local() {
        let plan = distribute(&[7; COUNT], 8, 2, false);
        assert!(plan.replicas.iter().all(|&id| id == u16::MAX));
        for (i, row) in plan.stripes.iter().enumerate() {
            assert_eq!(*row, [i / 48; STRIPES]);
        }
    }
}
