use super::{
    attention::{HEAD, LATENT},
    experts::WIDTH,
    projection::Projections,
};
use crate::storage::{
    DeviceMapping, Store,
    cuda_graph::{Handle, Recording},
    cuda_memory::{self, DeviceBuffer, check},
};
use anyhow::{Context, Result, ensure};

const HEADS: usize = 64;
const GROUPS: usize = 8;
const OUTPUT: usize = 8192;
pub(super) const MATRICES: [(&str, usize, usize, usize); 3] = [
    ("wq_b", HEADS * HEAD, LATENT, 1),
    ("wo_a", OUTPUT, HEADS * HEAD / GROUPS, GROUPS),
    ("wo_b", WIDTH, OUTPUT, 1),
];

fn bytes(elements: usize) -> usize {
    elements + elements / 1024
}

fn layer_bytes() -> usize {
    MATRICES
        .iter()
        .map(|&(_, rows, columns, _)| bytes(rows * columns))
        .sum()
}

fn shard_key(device: i32, rank: usize, count: usize) -> Result<String> {
    let identity = cuda_memory::identity(device)?;
    Ok(format!(
        "/device/deepseek/{identity}/attention/{rank}-{count}"
    ))
}

pub(super) fn publish(store: &mut Store, devices: &[i32], layers: usize) -> Result<usize> {
    let count = devices.len();
    if count == 1 {
        return Ok(0);
    }
    let size = layer_bytes() / count * layers;
    let mut shards = Vec::new();
    for (rank, &device) in devices.iter().enumerate().skip(1) {
        cuda_memory::select(device)?;
        let key = shard_key(device, rank, count)?;
        ensure!(
            store.open_device_bytes(&key, size)?.is_none(),
            "already resident: {key}"
        );
        shards.push((device, key, DeviceMapping::allocate_bytes(size)?));
    }
    let primary = devices[0];
    let identity = cuda_memory::identity(primary)?;
    let peers: Vec<_> = devices
        .iter()
        .copied()
        .filter(|&device| device != primary)
        .collect();
    cuda_memory::select(primary)?;
    let mut offset = 0;
    for layer in 0..layers {
        for (name, rows, columns, _) in MATRICES {
            let path = format!("/device/deepseek/{identity}/layers/{layer}/attn/{name}");
            let elements = rows * columns;
            let source = store
                .open_device_bytes(&path, bytes(elements))?
                .with_context(|| path)?;
            source.share(&peers)?;
            let length = elements / count;
            for (index, (device, _, destination)) in shards.iter().enumerate() {
                cuda_memory::select(*device)?;
                let start = (index + 1) * length;
                let base = source.address().cast::<u8>();
                cuda_memory::copy_shard(
                    destination,
                    offset,
                    &[
                        (base.wrapping_add(start), length),
                        (base.wrapping_add(elements + start / 1024), length / 1024),
                    ],
                )?;
            }
            offset += bytes(length);
            cuda_memory::select(primary)?;
        }
    }
    assert_eq!(offset, size);
    for (device, key, mapping) in shards {
        cuda_memory::select(device)?;
        mapping.publish(store, &key)?;
    }
    cuda_memory::select(primary)?;
    Ok(size * (count - 1))
}

#[repr(C)]
struct Chain {
    graph: Handle,
    previous: Handle,
}

unsafe extern "C" {
    fn append_quantization(
        chain: &mut Chain,
        source: *const f32,
        result: *mut f32,
        columns: i32,
    ) -> i32;
    fn append_grouped(
        chain: &mut Chain,
        weight: *const u8,
        scale: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        groups: i32,
        batch: i32,
        partitions: i32,
        tensor_core_minimum: i32,
        narrow_tile: i32,
    ) -> i32;
    fn append_rotation(
        chain: &mut Chain,
        values: *mut f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
        heads: i32,
        direction: f32,
    ) -> i32;
    fn append_attention(
        chain: &mut Chain,
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        batch: i32,
        heads: i32,
        grouped: i32,
    ) -> i32;
    fn append_gather(
        chain: &mut Chain,
        source: *const f32,
        destinations: *const u64,
        batch: i32,
        partitions: i32,
        rank: i32,
        width: i32,
    ) -> i32;
}

struct Worker {
    device: i32,
    rank: usize,
    count: usize,
    weights: Option<DeviceMapping>,
    first: DeviceBuffer,
    second: DeviceBuffer,
    combined: DeviceBuffer,
}

impl Drop for Worker {
    fn drop(&mut self) {
        cuda_memory::select(self.device).expect("release attention device");
    }
}

impl Worker {
    fn new(device: i32, rank: usize, count: usize, weights: Option<DeviceMapping>) -> Result<Self> {
        cuda_memory::select(device)?;
        let width = HEADS * HEAD / count;
        Ok(Self {
            device,
            rank,
            count,
            weights,
            first: DeviceBuffer::new(width)?,
            second: DeviceBuffer::new(width)?,
            combined: DeviceBuffer::new(OUTPUT)?,
        })
    }

    fn project(
        &self,
        chain: &mut Chain,
        input: &Inputs<'_>,
        matrix: usize,
        vector: &DeviceBuffer,
        result: &DeviceBuffer,
    ) -> Result<()> {
        let (name, rows, columns, groups) = MATRICES[matrix];
        let length = rows * columns;
        let (weight, scale) = match &self.weights {
            Some(shard) => {
                let before: usize = MATRICES[..matrix]
                    .iter()
                    .map(|&(_, r, c, _)| bytes(r * c))
                    .sum();
                let start = (input.layer * layer_bytes() + before) / self.count;
                let weight = shard
                    .address()
                    .cast::<u8>()
                    .wrapping_add(start)
                    .cast_const();
                (weight, weight.wrapping_add(length / self.count))
            }
            None => {
                let weight = input.projections.attention_weight(input.layer, name);
                (weight, weight.wrapping_add(length))
            }
        };
        let (partitions, offset) = match name {
            "wo_b" => (self.count, self.rank * rows / self.count),
            _ => (1, 0),
        };
        let rows = rows / self.count;
        let groups = groups.div_ceil(self.count);
        let (minimum, narrow_tile) =
            input
                .projections
                .plan
                .kernel(rows, columns, groups, input.batch as usize);
        check(unsafe {
            append_grouped(
                chain,
                weight,
                scale,
                vector.address,
                result.address.add(offset),
                rows as i32,
                columns as i32,
                groups as i32,
                input.batch,
                partitions as i32,
                minimum,
                narrow_tile,
            )
        })
    }

    fn heads(
        &self,
        recording: &Recording,
        input: &Inputs<'_>,
        latent: &DeviceBuffer,
        destinations: &DeviceBuffer<u64>,
        grouped: bool,
    ) -> Result<Handle> {
        cuda_memory::select(self.device)?;
        let mut chain = Chain {
            graph: recording.graph,
            previous: recording.last(),
        };
        let heads = (HEADS / self.count) as i32;
        let batch = input.batch;
        let first = self.first.address;
        let second = self.second.address;
        unsafe {
            check(append_quantization(
                &mut chain,
                latent.address,
                first,
                batch * LATENT as i32,
            ))?;
            self.project(&mut chain, input, 0, &self.first, &self.second)?;
            check(append_rotation(
                &mut chain,
                second,
                input.rotations,
                input.records,
                batch,
                heads,
                1.,
            ))?;
            check(append_attention(
                &mut chain,
                second,
                input.history,
                input.sink.add(self.rank * heads as usize),
                first,
                batch,
                heads,
                grouped.into(),
            ))?;
            check(append_rotation(
                &mut chain,
                first,
                input.rotations,
                input.records,
                batch,
                heads,
                -1.,
            ))?;
            check(append_quantization(
                &mut chain,
                first,
                second,
                batch * heads * HEAD as i32,
            ))?;
            self.project(&mut chain, input, 1, &self.second, &self.first)?;
            check(append_gather(
                &mut chain,
                first,
                destinations.address,
                batch,
                self.count as i32,
                self.rank as i32,
                (OUTPUT / self.count) as i32,
            ))?;
        }
        Ok(chain.previous)
    }
}

pub(super) struct Inputs<'a> {
    pub projections: &'a Projections,
    pub layer: usize,
    pub batch: i32,
    pub rotations: *const f32,
    pub records: *const u64,
    pub history: *const u64,
    pub sink: *const f32,
}

pub(super) struct ParallelAttention {
    shared_history_minimum: std::num::NonZeroU32,
    workers: Vec<Worker>,
    destinations: DeviceBuffer<u64>,
    pub latent: DeviceBuffer,
    pub output: DeviceBuffer,
    pub devices: Vec<i32>,
}

impl ParallelAttention {
    pub fn load(store: &mut Store, devices: Vec<i32>, layers: usize) -> Result<Self> {
        let count = devices.len();
        let shared_history_minimum = {
            let _guard = store.lock("inference")?;
            let minimum = super::shared_history_minimum(store)?;
            store.write(super::SHARED_HISTORY_PLAN, &serde_json::to_vec(&minimum)?)?;
            minimum
        };
        let _guard = store.lock("device-weights")?;
        let mut workers = Vec::new();
        for (rank, &device) in devices.iter().enumerate() {
            cuda_memory::select(device)?;
            let weights = if rank == 0 {
                None
            } else {
                let key = shard_key(device, rank, count)?;
                Some(
                    store
                        .open_device_bytes(&key, layer_bytes() / count * layers)?
                        .with_context(|| {
                            format!("publish attention partitions before opening {key}")
                        })?,
                )
            };
            workers.push(Worker::new(device, rank, count, weights)?);
        }
        cuda_memory::select(devices[0])?;
        let mut parallel = Self {
            shared_history_minimum,
            workers,
            devices,
            destinations: DeviceBuffer::mapped(count)?,
            latent: DeviceBuffer::new(LATENT)?,
            output: DeviceBuffer::new(WIDTH)?,
        };
        parallel.bind()?;
        Ok(parallel)
    }

    fn bind(&mut self) -> Result<()> {
        let slots = self.destinations.host_mut(self.workers.len())?;
        for (slot, worker) in slots.iter_mut().zip(&self.workers) {
            *slot = worker.combined.address as u64;
        }
        Ok(())
    }

    fn grouped(&self, batch: usize) -> bool {
        batch >= self.shared_history_minimum.get() as usize
    }

    #[cfg(feature = "inference-profile")]
    pub(super) fn remote_history_bytes(
        &self,
        batch: usize,
        blocks: &[super::super::TokenBlock<'_>],
    ) -> usize {
        let partitions = self.devices.len();
        let remote_heads = HEADS / partitions * (partitions - 1);
        let groups = if self.grouped(batch) {
            remote_heads / 8
        } else {
            remote_heads
        };
        let rows = blocks
            .iter()
            .flat_map(|block| block.positions())
            .map(|position| {
                let length = position + 1;
                40 * length.min(128)
                    + 18 * (length / 2).min(super::index::SELECTED_ROWS)
                    + 20 * length.min(super::index::SELECTED_ROWS)
            })
            .sum::<usize>();
        rows * groups * 2 * HEAD * size_of::<f32>()
    }

    pub fn reserve(&mut self, batch: usize) -> Result<()> {
        if batch * WIDTH <= self.output.size {
            return Ok(());
        }
        for worker in &mut self.workers {
            cuda_memory::select(worker.device)?;
            let size = batch * HEADS * HEAD / worker.count;
            worker.first = DeviceBuffer::new(size)?;
            worker.second = DeviceBuffer::new(size)?;
            worker.combined = DeviceBuffer::new(batch * OUTPUT)?;
        }
        cuda_memory::select(self.devices[0])?;
        self.latent = DeviceBuffer::new(batch * LATENT)?;
        self.output = DeviceBuffer::new(batch * WIDTH)?;
        self.bind()
    }

    pub fn forward(&mut self, recording: &Recording, input: Inputs<'_>) -> Result<()> {
        let grouped = self.grouped(input.batch as usize);
        let nodes = self
            .workers
            .iter()
            .map(|worker| {
                worker.heads(recording, &input, &self.latent, &self.destinations, grouped)
            })
            .collect::<Result<Vec<_>>>()?;
        recording.join(&nodes)?;
        let mut outputs = Vec::with_capacity(self.workers.len());
        for worker in &self.workers {
            cuda_memory::select(worker.device)?;
            let mut chain = Chain {
                graph: recording.graph,
                previous: recording.last(),
            };
            worker.project(&mut chain, &input, 2, &worker.combined, &self.output)?;
            outputs.push(chain.previous);
        }
        cuda_memory::select(self.devices[0])?;
        recording.join(&outputs)
    }
}
