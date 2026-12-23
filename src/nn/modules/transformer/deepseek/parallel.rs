use super::{
    attention::{HEAD, LATENT},
    experts::WIDTH,
    projection::{Projections, SOURCES},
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
    append_attention_gather, append_grouped, append_history_attention,
    append_owned_history_attention, distribute_attention_queries,
};

struct Worker {
    device: i32,
    rank: usize,
    count: usize,
    weights: Option<DeviceMapping>,
    first: DeviceBuffer,
    second: DeviceBuffer,
    combined: DeviceBuffer,
    #[cfg(feature = "prefill-cublas")]
    packed: bool,
    #[cfg(feature = "parallel-compressor")]
    compression: [Option<DeviceMapping>; SOURCES.len()],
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
            #[cfg(feature = "prefill-cublas")]
            packed: false,
            #[cfg(feature = "parallel-compressor")]
            compression: Default::default(),
        })
    }

    #[cfg(feature = "prefill-cublas")]
    fn local_history(&self, batch: i32) -> *mut u64 {
        // Only the lower half of combined is addressed by packed BF16 wo_a.
        self.combined
            .address
            .wrapping_add(batch as usize * OUTPUT / 2)
            .cast()
    }

    #[cfg(feature = "prefill-cublas")]
    fn packed_latent(&self, projections: &Projections, batch: i32) -> bool {
        if !self.packed || batch < 1024 || batch % 128 != 0 {
            return false;
        }
        let (min, narrow) =
            projections
                .plan
                .kernel(HEADS * HEAD / GROUPS, LATENT, 1, batch as usize);
        min > 0 && narrow == 0
    }

    #[cfg(feature = "prefill-cublas")]
    fn packed_gather(&self, input: &Inputs<'_>, chain: &KernelChain) -> bool {
        if !self.packed || input.batch < 1024 || input.batch % 128 != 0 || chain.graph.is_null() {
            return false;
        }
        let (minimum, narrow) =
            input
                .projections
                .plan
                .kernel(WIDTH / GROUPS, OUTPUT, 1, input.batch as usize);
        minimum > 0 && narrow == 0
    }

    #[cfg(feature = "prefill-cublas")]
    fn packed_heads(input: &Inputs<'_>) -> bool {
        #[cfg(feature = "parallel-residual")]
        {
            input.packed_heads
        }
        #[cfg(not(feature = "parallel-residual"))]
        {
            let _ = input;
            false
        }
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
        #[cfg(feature = "prefill-cublas")]
        let packed_output = if matrix == 2 {
            self.packed_gather(input, chain)
        } else {
            Self::packed_heads(input)
        };
        #[cfg(feature = "prefill-cublas")]
        if groups == 1
            && minimum > 0
            && narrow_tile == 0
            && input.projections.prefill.append(
                chain,
                name,
                weight,
                scale,
                vector.address,
                result
                    .address
                    .wrapping_add(if packed_output { offset / 2 } else { offset }),
                rows.try_into()?,
                columns.try_into()?,
                input.batch,
                partitions.try_into()?,
                (matrix == 2 && self.packed_gather(input, chain))
                    || (matrix == 1 && Self::packed_heads(input))
                    || (matrix == 0
                        && (self.rank != 0 || input.packed_primary_latent)
                        && self.packed_latent(input.projections, input.batch)),
                packed_output,
            )?
        {
            return Ok(());
        }
        #[cfg(feature = "prefill-cublas")]
        ensure!(
            !Self::packed_heads(input),
            "BF16 attention requires packed projections"
        );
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
        chain: &mut KernelChain,
        history_ready: Handle,
        input: &Inputs<'_>,
        destinations: &[u64; GROUPS],
        heads_per_block: usize,
        execution: HistoryExecution,
        primary: i32,
    ) -> Result<()> {
        let heads = (HEADS / self.count) as i32;
        let batch = input.batch;
        let first = self.first.address;
        let second = self.second.address;
        unsafe {
            self.project(chain, input, 0, &self.first, &self.second)?;
            let (history_device, rank) = match execution {
                HistoryExecution::Primary => (primary, 0),
                HistoryExecution::Replicated => (self.device, self.rank),
                _ => (self.device, 0),
            };
            let history = input
                .history
                .add(rank * batch as usize * super::attention::HISTORY);
            #[cfg(feature = "parallel-residual")]
            let history = if execution == HistoryExecution::Replicated
                && input.projections.prefill.residual.get().is_some()
            {
                ensure!(
                    self.packed_gather(input, chain),
                    "local history requires packed gather"
                );
                self.local_history(batch).cast_const()
            } else {
                history
            };
            cuda_memory::on_device(history_device, || {
                #[cfg(feature = "parallel-residual")]
                if input.packed_heads && heads == 8 {
                    return check(super::prefill::append_sparse_mla(
                        chain.graph,
                        &mut chain.previous,
                        second.cast(),
                        history,
                        input.sink.add(self.rank * heads as usize),
                        input.rotations,
                        input.records,
                        first.cast(),
                        batch,
                    ));
                }
                #[cfg(feature = "parallel-residual")]
                if input.packed_heads {
                    return check(crate::rwkernel::append_packed_history(
                        chain,
                        second.cast(),
                        history,
                        input.sink.add(self.rank * heads as usize),
                        input.rotations,
                        input.records,
                        first.cast(),
                        batch,
                        heads,
                    ));
                }
                check(append_history_attention(
                    chain,
                    second,
                    history,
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
            chain.depends_on(history_ready)?;
        }
        self.gather(chain, input, destinations)
    }

    fn gather(
        &self,
        chain: &mut KernelChain,
        input: &Inputs<'_>,
        destinations: &[u64; GROUPS],
    ) -> Result<()> {
        self.project(chain, input, 1, &self.first, &self.second)?;
        #[cfg(feature = "prefill-cublas")]
        if self.packed_gather(input, chain) {
            return check(unsafe {
                super::prefill::append_packed_gather(
                    chain.graph,
                    &mut chain.previous,
                    self.second.address,
                    destinations.as_ptr(),
                    input.batch,
                    self.rank as i32,
                    Self::packed_heads(input).into(),
                    if input.projections.prefill.residual.get().is_some() {
                        input.batch / 8
                    } else {
                        0
                    },
                )
            });
        }
        unsafe {
            check(append_attention_gather(
                chain,
                self.second.address,
                destinations,
                input.batch,
                self.count as i32,
                self.rank as i32,
                (OUTPUT / self.count) as i32,
            ))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum HistoryExecution {
    Heads,
    Replicated,
    Primary,
    Rows,
}

impl super::HistoryPlan {
    fn execution<Requests: Iterator<Item = (Option<usize>, usize)>>(
        &self,
        batch: usize,
        requests: impl Fn(usize) -> Requests,
    ) -> HistoryExecution {
        if self.primary_minimum > 0
            && batch >= self.primary_minimum
            && self.devices.ranks().len() > 1
            && (0..SOURCES.len()).all(|source| requests(source).all(|(owner, _)| owner == Some(0)))
        {
            HistoryExecution::Primary
        } else if self.devices.owner_routing(batch) {
            HistoryExecution::Rows
        } else {
            HistoryExecution::Heads
        }
    }
}

fn row_rank(owner: Option<usize>, row: usize, ranks: usize) -> usize {
    owner.unwrap_or_else(|| row % ranks)
}

fn route_samples(
    rows: &mut [i32],
    batch: usize,
    requests: impl Iterator<Item = (Option<usize>, usize)>,
) {
    let stride = batch + 1;
    let ranks = rows.len() / stride;
    for count in rows.iter_mut().step_by(stride) {
        *count = 0;
    }
    let mut first = 0;
    for (owner, length) in requests {
        for row in first..first + length {
            let start = row_rank(owner, row, ranks) * stride;
            rows[start] += 1;
            rows[start + rows[start] as usize] = row as i32;
        }
        first += length;
    }
    assert_eq!(first, batch);
}

pub(super) struct Inputs<'a> {
    #[cfg(feature = "parallel-residual")]
    pub packed_heads: bool,
    #[cfg(feature = "prefill-cublas")]
    pub packed_primary_latent: bool,
    pub query_ready: Handle,
    pub projections: &'a Projections,
    pub layer: usize,
    pub batch: i32,
    pub rotations: *const f32,
    pub records: *const u64,
    pub history: *const u64,
    pub routing: *const u64,
    pub source: Option<usize>,
    pub sink: *const f32,
}

pub(super) struct ParallelAttention {
    pub(super) history: super::HistoryPlan,
    pub(super) execution: HistoryExecution,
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
        #[cfg(feature = "prefill-cublas")]
        if count == GROUPS
            && devices
                .iter()
                .all(|&d| matches!(cuda_memory::compute_capability(d), Ok(80)))
        {
            for worker in &mut workers {
                worker.packed = true;
            }
        }
        cuda_memory::select(devices[0])?;
        Ok(Self {
            history,
            execution: HistoryExecution::Heads,
            workers,
            output: DeviceBuffer::new(WIDTH)?,
        })
    }

    // The first buffer can already hold the sharded latent. The second
    // is unused until wq_b, after the compressor has finished.
    #[cfg(feature = "parallel-compressor")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_pairs(
        &mut self,
        recording: &Recording,
        weights: &DeviceMapping,
        gates: Option<&DeviceMapping>,
        compressed: &DeviceBuffer,
        input: &DeviceBuffer,
        pairs: &DeviceBuffer<u64>,
        records: &DeviceBuffer<u64>,
        batch: usize,
        index: usize,
    ) -> Result<()> {
        let devices = self.history.devices.ranks();
        let rows = batch / devices.len();
        let elements = rows * WIDTH;
        let size = HEAD * WIDTH;
        let fork = recording.last();
        let mut completed = [std::ptr::null_mut(); GROUPS];
        let peers = &devices[1..];
        weights.share(peers)?;
        if let Some(g) = gates {
            g.share(peers)?;
        }
        for worker in &mut self.workers {
            let rank = worker.rank;
            let start = rank * rows;
            recording.resume(fork);
            cuda_memory::on_device(worker.device, || {
                let src = input.address.wrapping_add(start * WIDTH);
                let (data, w, g) = if rank == 0 {
                    (
                        src,
                        weights.address(),
                        gates.map_or(std::ptr::null_mut(), |g| g.address()),
                    )
                } else {
                    if worker.compression[index].is_none() {
                        let mut parts = vec![(weights.address().cast_const().cast(), size * 4)];
                        if let Some(g) = gates {
                            parts.push((g.address().cast_const().cast(), size * 4));
                        }
                        let local = DeviceMapping::allocate(parts.len() * size)?;
                        cuda_memory::copy_shard(&local, 0, &parts)?;
                        worker.compression[index] = Some(local);
                    }
                    let w = worker.compression[index].as_ref().unwrap().address();
                    ensure!(elements <= worker.second.size, "paired projection input");
                    check(unsafe {
                        crate::rwkernel::distribute_vocabulary_input(
                            src,
                            worker.second.address,
                            elements.try_into()?,
                        )
                    })?;
                    (worker.second.address, w, w.wrapping_add(size))
                };
                if gates.is_none() {
                    check(unsafe {
                        crate::rwkernel::project(
                            w,
                            data,
                            compressed.address.add(start * HEAD),
                            HEAD as i32,
                            WIDTH as i32,
                            rows.try_into()?,
                        )
                    })?;
                } else {
                    check(unsafe {
                        crate::rwkernel::project_pair(
                            data,
                            w,
                            g,
                            pairs.address.add(start),
                            records.address.add(2 * start),
                            rows.try_into()?,
                            index as i32,
                        )
                    })?;
                }
                completed[rank] = recording.last();
                Ok(())
            })?;
        }
        recording.join(&completed[..devices.len()])
    }

    fn destinations(&self, buffer: impl Fn(&Worker) -> *mut f32) -> [u64; GROUPS] {
        let mut addresses = [0; GROUPS];
        for worker in &self.workers {
            addresses[worker.rank] = buffer(worker) as u64;
        }
        addresses
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn packed_primary_latent(
        &self,
        projections: &Projections,
        layer: usize,
        batch: i32,
    ) -> bool {
        !super::index::LAYERS.contains(&layer) && self.workers[0].packed_latent(projections, batch)
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn latent_destinations(&self, start: usize, packed_primary: bool) -> [u64; 8] {
        self.destinations(|w| {
            w.first
                .address
                .wrapping_add(start * LATENT / if w.rank == 0 && !packed_primary { 1 } else { 2 })
        })
    }

    pub(super) fn latent(&mut self) -> &mut DeviceBuffer {
        &mut self.workers[0].first
    }

    pub(super) fn prepare_queries(
        &self,
        _recording: &Recording,
        _projections: &Projections,
        gain: *const f32,
        batch: i32,
    ) -> Result<&DeviceBuffer> {
        #[cfg(feature = "prefill-cublas")]
        let packed = self.workers[0].packed_latent(_projections, batch);
        #[cfg(not(feature = "prefill-cublas"))]
        let packed = false;
        let count = if packed { 1 } else { self.workers.len() };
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
        #[cfg(feature = "prefill-cublas")]
        if packed {
            let mut last = _recording.last();
            check(unsafe {
                super::prefill::append_latent(
                    _recording.graph,
                    &mut last,
                    values.address,
                    self.destinations(|worker| worker.first.address).as_ptr(),
                    batch,
                    0,
                )
            })?;
            _recording.resume(last);
        }
        Ok(values)
    }

    pub(super) fn routing_words(&self, batch: usize) -> usize {
        if self.history.devices.owner_routing(batch) {
            GROUPS * 2 + SOURCES.len() * self.workers.len() * (batch + 1) / 2
        } else {
            0
        }
    }

    pub(super) fn plan_history<Requests: Iterator<Item = (Option<usize>, usize)>>(
        &mut self,
        batch: usize,
        routing: &mut [u64],
        requests: impl Fn(usize) -> Requests,
    ) {
        self.execution = self.history.execution(batch, &requests);
        if self.execution == HistoryExecution::Rows {
            let (buffers, orders) = routing.split_at_mut(GROUPS * 2);
            let groups = GROUPS / self.workers.len();
            for (group, pair) in buffers.chunks_exact_mut(2).enumerate() {
                let worker = &self.workers[group / groups];
                let start = group % groups * (HEADS / GROUPS) * HEAD;
                pair[0] = worker.second.address.wrapping_add(start) as u64;
                pair[1] = worker.first.address.wrapping_add(start) as u64;
            }
            for (source, rows) in bytemuck::cast_slice_mut(orders)
                .chunks_exact_mut(self.workers.len() * (batch + 1))
                .enumerate()
            {
                route_samples(rows, batch, requests(source));
            }
        }
    }

    #[cfg(feature = "inference-profile")]
    pub(super) fn profile_history(
        &self,
        batch: usize,
        blocks: &[super::super::TokenBlock<'_>],
        layers: usize,
    ) {
        let ranks = self.workers.len();
        let remote = HEADS - HEADS / ranks;
        let heads = self.history.group(batch);
        let alignment = if heads == 8 {
            1
        } else {
            crate::rwkernel::direct_attention_alignment()
        };
        let mut rows = 0;
        let mut distributed = 0;
        let mut first = 0;
        let mut queries = 0;
        let mut sinks = 0;
        for block in blocks {
            let floor = self.history.window_floor(block);
            let window_rank = block.session.window_rank();
            for layer in 0..layers {
                let source = SOURCES
                    .partition_point(|&start| start <= layer)
                    .checked_sub(1);
                let owner = source
                    .and_then(|index| block.session.history_owner(index, block.positions().end));
                for (row, position) in (first..).zip(block.positions()) {
                    let length = position + 1;
                    let floor = if layer <= super::LAST_SOURCE {
                        0
                    } else {
                        floor
                    };
                    let window = (length - floor).min(super::index::PAGE_ROWS);
                    let compressed = source.map_or(0, |index| {
                        (length / if index == 3 { 1 } else { 2 }).min(super::index::SELECTED_ROWS)
                    });
                    match (self.execution, source) {
                        (HistoryExecution::Rows, Some(_)) => {
                            let rank = row_rank(owner, row, ranks);
                            queries += remote;
                            sinks += usize::from(rank != 0) * HEADS;
                            rows += usize::from(rank != window_rank) * window * (HEADS / 16);
                            distributed += usize::from(owner.is_none()) * compressed * (HEADS / 16);
                        }
                        (HistoryExecution::Primary, _) => queries += remote,
                        (HistoryExecution::Replicated, _) if block.session.replicated_history() => {
                            sinks += remote
                        }
                        _ => {
                            sinks += remote;
                            rows += (window + compressed).next_multiple_of(alignment)
                                * (remote / heads);
                        }
                    }
                }
            }
            first += block.tokens.len();
        }
        measure!(
            "distributed_history_read_limit",
            distributed * HEAD * size_of::<half::bf16>()
        );
        measure!(
            "remote_history_query_read",
            queries * HEAD * size_of::<f32>()
        );
        measure!("remote_history_sink_read", sinks * size_of::<f32>());
        measure!("remote_history_read", rows * HEAD * size_of::<half::bf16>());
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

    fn stage(
        &self,
        recording: &Recording,
        previous: Handle,
        run: impl Fn(&Worker, &mut KernelChain) -> Result<()>,
    ) -> Result<()> {
        let mut completed = [std::ptr::null_mut(); GROUPS];
        for worker in &self.workers {
            cuda_memory::select(worker.device)?;
            let mut chain = KernelChain {
                graph: recording.graph,
                previous,
            };
            run(worker, &mut chain)?;
            completed[worker.rank] = chain.previous;
        }
        cuda_memory::select(self.workers[0].device)?;
        recording.join(&completed[..self.workers.len()])
    }

    #[cfg(feature = "parallel-residual")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn local_history(
        &self,
        r: &Recording,
        records: *const u64,
        selected: *const i32,
        layer: usize,
        ratio: i32,
        source: Option<usize>,
        rows: i32,
    ) -> Result<()> {
        const {
            assert!(
                super::index::TABLE_SIZE == 384
                    && super::index::PAGE_ROWS == 128
                    && super::index::SEGMENT_ROWS == 32768
                    && super::index::WINDOW_PAGES == 128
                    && super::index::SEGMENTS == 32
                    && super::attention::HISTORY == 641
            )
        }
        let refresh = super::index::LAYERS.contains(&layer) || layer > super::LAST_SOURCE;
        self.stage(r, r.last(), |w, c| {
            check(unsafe {
                super::prefill::append_local_history(
                    c.graph,
                    &mut c.previous,
                    records,
                    selected,
                    w.local_history(rows),
                    w.rank as i32,
                    layer as i32,
                    ratio,
                    source.map_or(-1, |s| s as i32),
                    rows,
                    refresh.into(),
                )
            })
        })
    }

    pub fn forward(&mut self, recording: &Recording, input: Inputs<'_>) -> Result<()> {
        let destinations = self.destinations(|worker| worker.combined.address);
        let history_ready = recording.last();
        if let (HistoryExecution::Rows, Some(source)) = (self.execution, input.source) {
            self.stage(recording, input.query_ready, |worker, chain| {
                worker.project(chain, &input, 0, &worker.first, &worker.second)
            })?;
            recording.join(&[history_ready, recording.last()])?;
            self.stage(recording, recording.last(), |worker, chain| {
                let offset = (source * worker.count + worker.rank) * (input.batch as usize + 1);
                check(unsafe {
                    append_owned_history_attention(
                        chain,
                        input.routing,
                        input.history,
                        input.records,
                        input.rotations,
                        input.routing.add(GROUPS * 2).cast::<i32>().add(offset),
                        input.sink,
                        input.batch,
                        (HEADS / worker.count) as i32,
                    )
                })
            })?;
            #[cfg(feature = "inference-profile")]
            recording.section("gpu_attention_owned_history")?;
            self.stage(recording, recording.last(), |worker, chain| {
                worker.gather(chain, &input, &destinations)
            })?;
        } else {
            let heads_per_block = self.history.group(input.batch as usize);
            self.stage(recording, input.query_ready, |worker, chain| {
                worker.heads(
                    chain,
                    history_ready,
                    &input,
                    &destinations,
                    heads_per_block,
                    self.execution,
                    self.workers[0].device,
                )
            })?;
        }
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_attention_heads_and_gather")?;
        #[cfg(feature = "prefill-cublas")]
        if self.workers[0].packed_gather(
            &input,
            &KernelChain {
                graph: recording.graph,
                previous: recording.last(),
            },
        ) {
            #[cfg(feature = "parallel-residual")]
            if let Some(owners) = input.projections.prefill.residual.get() {
                // Each wo_a slice was sent only to the GPU owning its row.
                // This preserves the entire K reduction on one device.
                let w = input.projections.shard_weight(
                    &format!("layers/{}/attn/wo_b", input.layer),
                    &self.history.devices.ranks()[1..],
                )?;
                return self.stage(recording, recording.last(), |worker, chain| {
                    ensure!(
                        input.projections.prefill.append(
                            chain,
                            "local_output",
                            w,
                            w.wrapping_add(WIDTH * OUTPUT),
                            worker.combined.address,
                            owners[worker.rank] as *mut f32,
                            WIDTH as i32,
                            OUTPUT as i32,
                            input.batch / 8,
                            1,
                            true,
                            true,
                        )?,
                        "row-sharded output projection"
                    );
                    Ok(())
                });
            }
            // The attention query buffers are dead after all wo_a gathers.
            // Rank zero has room for 4096 floats or 8192 BF16 values per row.
            let buffer = &self.workers[0].first;
            ensure!(
                buffer.size * 2 >= input.batch as usize * WIDTH,
                "packed wo_b capacity"
            );
            self.stage(recording, recording.last(), |worker, chain| {
                worker.project(chain, &input, 2, &worker.combined, buffer)
            })?;
            let mut last = recording.last();
            check(unsafe {
                super::prefill::append_unpack_rows(
                    recording.graph,
                    &mut last,
                    buffer.address.cast(),
                    self.output.address,
                    input.batch,
                )
            })?;
            recording.resume(last);
            return Ok(());
        }
        #[cfg(feature = "parallel-residual")]
        ensure!(
            input.projections.prefill.residual.get().is_none(),
            "row-sharded attention requires packed output"
        );
        self.stage(recording, recording.last(), |worker, chain| {
            worker.project(chain, &input, 2, &worker.combined, &self.output)
        })
    }
}

#[test]
fn history_placement_follows_every_request_and_source() {
    use HistoryExecution::{Heads, Primary, Rows};
    let mut plan = super::HistoryPlan {
        devices: super::CacheDevices::new(&[3, 5]),
        heads: [8; 8],
        bounded_replay: false,
        index_matrix: 0,
        history_matrix: 128,
        primary_minimum: 256,
        minimum: 4,
    };
    let primary = |_| [(Some(0), 128), (Some(0), 128)].into_iter();
    let mixed = |source| [(Some(0), 128), (Some(usize::from(source == 3)), 128)].into_iter();
    let segmented = |_| [(None, 256)].into_iter();
    assert_eq!(plan.execution(256, mixed), Heads);
    plan.devices.history_owner_minimum = 128;
    assert_eq!(plan.execution(127, |_| [(Some(0), 127)].into_iter()), Heads);
    assert_eq!(plan.execution(128, |_| [(Some(0), 128)].into_iter()), Rows);
    assert_eq!(plan.execution(256, primary), Primary);
    assert_eq!(plan.execution(256, mixed), Rows);
    assert_eq!(plan.execution(256, segmented), Rows);
    assert_eq!(plan.execution(256, |_| [(Some(1), 256)].into_iter()), Rows);
    assert_eq!(plan.execution(256, primary), Primary);
    plan.primary_minimum = 0;
    assert_eq!(plan.execution(256, primary), Rows);
    plan.devices = super::CacheDevices::new(&[3]);
    plan.primary_minimum = 128;
    assert_eq!(plan.execution(256, primary), Heads);
}

#[test]
fn owner_sample_lists_preserve_rows_when_requests_move() {
    let mut rows = [-1; 8 * 18];
    route_samples(
        &mut rows,
        17,
        [(Some(7), 3), (Some(2), 9), (Some(7), 5)].into_iter(),
    );
    assert_eq!(&rows[7 * 18..7 * 18 + 9], &[8, 0, 1, 2, 12, 13, 14, 15, 16]);
    assert_eq!(
        &rows[2 * 18..2 * 18 + 10],
        &[9, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
    route_samples(&mut rows, 17, [(Some(1), 17)].into_iter());
    assert_eq!(rows[7 * 18], 0);
    assert_eq!(rows[2 * 18], 0);
    assert_eq!(rows[18], 17);
    route_samples(&mut rows, 17, [(Some(1), 3), (None, 14)].into_iter());
    assert_eq!(&rows[18..23], &[4, 0, 1, 2, 9]);
    assert_eq!(&rows[..3], &[2, 8, 16]);
    assert_eq!(&rows[7 * 18..7 * 18 + 3], &[2, 7, 15]);
    for ranks in [2, 4, 8] {
        for batch in [1, 17, 128, 1024, 1919] {
            let mut lists = vec![-1; ranks * (batch + 1)];
            route_samples(&mut lists, batch, [(None, batch)].into_iter());
            for (rank, list) in lists.chunks_exact(batch + 1).enumerate() {
                let expected: Vec<i32> =
                    (rank..batch).step_by(ranks).map(|row| row as i32).collect();
                assert_eq!(&list[1..1 + list[0] as usize], expected);
            }
        }
    }
}
