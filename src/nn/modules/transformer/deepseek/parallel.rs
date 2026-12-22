use super::{
    attention::{HEAD, LATENT},
    experts::WIDTH,
    projection::Projections,
};
use crate::storage::{
    DeviceMapping, Store,
    cuda_graph::{Handle, KernelChain, Recording},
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
        mapping.publish_typed(store, &key, &format!("[{size}]uint8"))?;
    }
    cuda_memory::select(primary)?;
    Ok(size * (count - 1))
}

use crate::rwkernel::{
    append_attention_gather, append_grouped, append_history_attention, distribute_attention_queries,
};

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
        chain: &mut KernelChain,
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
        destinations: &[u64; GROUPS],
        heads_per_block: usize,
        history_device: i32,
    ) -> Result<Handle> {
        cuda_memory::select(self.device)?;
        let mut chain = KernelChain {
            graph: recording.graph,
            previous: input.query_ready,
        };
        let heads = (HEADS / self.count) as i32;
        let batch = input.batch;
        let first = self.first.address;
        let second = self.second.address;
        unsafe {
            self.project(&mut chain, input, 0, &self.first, &self.second)?;
            cuda_memory::on_device(history_device, || {
                check(append_history_attention(
                    &mut chain,
                    second,
                    input.history,
                    input.sink.add(self.rank * heads as usize),
                    input.rotations,
                    input.records,
                    first,
                    batch,
                    heads,
                    batch,
                    heads_per_block as i32,
                ))
            })?;
            chain.depends_on(recording.last())?;
            self.project(&mut chain, input, 1, &self.first, &self.second)?;
            check(append_attention_gather(
                &mut chain,
                second,
                destinations,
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
    pub query_ready: Handle,
    pub projections: &'a Projections,
    pub layer: usize,
    pub batch: i32,
    pub rotations: *const f32,
    pub records: *const u64,
    pub history: *const u64,
    pub sink: *const f32,
}

pub(super) struct ParallelAttention {
    pub(super) history: super::HistoryPlan,
    pub(super) primary_history: bool,
    workers: Vec<Worker>,
    pub output: DeviceBuffer,
}

impl ParallelAttention {
    pub fn load(store: &mut Store, devices: Vec<i32>, layers: usize) -> Result<Self> {
        let count = devices.len();
        let history = super::history_plan(store, &devices)?;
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
        Ok(Self {
            history,
            primary_history: false,
            workers,
            output: DeviceBuffer::new(WIDTH)?,
        })
    }

    fn destinations(&self, buffer: impl Fn(&Worker) -> *mut f32) -> [u64; GROUPS] {
        let mut addresses = [0; GROUPS];
        for worker in &self.workers {
            addresses[worker.rank] = buffer(worker) as u64;
        }
        addresses
    }

    pub(super) fn latent(&mut self) -> &mut DeviceBuffer {
        &mut self.workers[0].first
    }

    pub(super) fn prepare_queries(&self, gain: *const f32, batch: i32) -> Result<&DeviceBuffer> {
        let count = self.workers.len();
        let values = &self.workers[0].first;
        check(unsafe {
            distribute_attention_queries(
                values.address,
                gain,
                &self.destinations(|worker| worker.first.address),
                batch,
                count.try_into()?,
            )
        })?;
        Ok(values)
    }

    #[cfg(feature = "inference-profile")]
    pub(super) fn remote_history_bytes(
        &self,
        batch: usize,
        blocks: &[super::super::TokenBlock<'_>],
        layers: usize,
    ) -> usize {
        if self.primary_history {
            return 0;
        }
        let partitions = self.workers.len();
        let remote_heads = HEADS / partitions * (partitions - 1);
        let heads_per_block = self.history.group(batch);
        let groups = remote_heads / heads_per_block;
        let alignment = if heads_per_block == 8 {
            1
        } else {
            crate::rwkernel::direct_attention_alignment()
        };
        let rows = blocks
            .iter()
            .flat_map(|block| {
                let floor = self.history.window_floor(block);
                block.positions().map(move |position| {
                    let length = position + 1;
                    let fetched = |rows: usize, first: usize| {
                        ((length - first).min(super::index::PAGE_ROWS)
                            + rows.min(super::index::SELECTED_ROWS))
                        .next_multiple_of(alignment)
                    };
                    2 * fetched(0, 0)
                        + 18 * fetched(length / 2, 0)
                        + fetched(length, 0)
                        + (layers - super::SOURCE_LAYERS) * fetched(length, floor)
                })
            })
            .sum::<usize>();
        rows * groups * HEAD * size_of::<half::bf16>()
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
        cuda_memory::select(self.workers[0].device)?;
        self.output = DeviceBuffer::new(batch * WIDTH)?;
        Ok(())
    }

    pub fn forward(&mut self, recording: &Recording, input: Inputs<'_>) -> Result<()> {
        let heads_per_block = self.history.group(input.batch as usize);
        let destinations = self.destinations(|worker| worker.combined.address);
        let nodes = self
            .workers
            .iter()
            .map(|worker| {
                let device = if self.primary_history {
                    self.workers[0].device
                } else {
                    worker.device
                };
                worker.heads(recording, &input, &destinations, heads_per_block, device)
            })
            .collect::<Result<Vec<_>>>()?;
        recording.join(&nodes)?;
        let mut outputs = Vec::with_capacity(self.workers.len());
        for worker in &self.workers {
            cuda_memory::select(worker.device)?;
            let mut chain = KernelChain {
                graph: recording.graph,
                previous: recording.last(),
            };
            worker.project(&mut chain, &input, 2, &worker.combined, &self.output)?;
            outputs.push(chain.previous);
        }
        cuda_memory::select(self.workers[0].device)?;
        recording.join(&outputs)
    }
}
