mod balance;
use super::{PLACEMENT, READY, computation::ExpertWorkspace, structure::RoutedPrecision};
use crate::{
    nn::linear::float8::Plan,
    storage::cuda_graph::{Graph, Recording},
    storage::cuda_memory::{self, DeviceBuffer},
    storage::{DeviceMapping, Store},
};
use anyhow::{Context, Result, ensure};
use balance::{Balance, RoutedPlan};
pub use balance::{
    INTERVAL, RELOCATE, REPLICAS, ROUTED_MINIMUM, ROUTED_WIDE_MINIMUM, SHARED_MINIMUM, configure,
    record, settings, snapshot,
};
pub(crate) use balance::{ROUTED_PLAN, ROUTED_WIDE_PLAN};
use half::bf16 as Float16E8M7;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ExpertTile {
    Scalar,
    Rows16,
    Rows32,
    #[cfg(feature = "experts-64")]
    Rows64,
}

pub const LAYERS: usize = 40;
pub const COUNT: usize = 384;
pub const ACTIVE: usize = 6;
pub const WIDTH: usize = 5120;
pub const INTERMEDIATE: usize = 2304;
const MATRIX: usize = WIDTH * INTERMEDIATE;
const ROUTED_BYTES: usize = 3 * (MATRIX / 2 + MATRIX / 32);
const SHARED_BYTES: usize = 3 * (MATRIX + MATRIX / 1024);

pub fn placement(bytes: &[u8]) -> Result<Vec<i32>> {
    validate_placement(serde_json::from_slice(bytes)?)
}

pub fn devices(store: &mut Store) -> Result<Vec<i32>> {
    validate_placement(store.array::<i32>(PLACEMENT)?.to_vec())
}

fn validate_placement(devices: Vec<i32>) -> Result<Vec<i32>> {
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
    let devices = devices(store)?;
    partition_layers(store, only, &devices)
}

fn partition_layers(
    store: &mut Store,
    only: Option<usize>,
    devices: &[i32],
) -> Result<(Vec<Partition>, std::ops::Range<usize>)> {
    let layers: usize = store.scalar("/model/deepseek/parameters/num_hidden_layers")?;
    let range = match only {
        Some(layer) => {
            ensure!(layer < layers, "invalid layer");
            layer..layer + 1
        }
        None => 0..layers,
    };
    let count = COUNT / devices.len();
    let partitions = devices
        .iter()
        .copied()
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

use crate::rwkernel::{
    combine_balanced, combine_channels, dispatch_balanced, dispatch_balanced_tiled_16,
    dispatch_balanced_tiled_32, dispatch_experts, dispatch_experts_tiled_16,
    dispatch_experts_tiled_32, distribute_channels, route_experts,
};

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
    #[cfg(feature = "prefill-cublas")]
    shared_cache: super::prefill::Prefill,
    pub(super) plan: Plan,
    schedules: BTreeMap<(usize, usize), Graph>,
    computations: BTreeMap<(usize, usize), Graph>,
    pub(super) input: DeviceBuffer,
    workers: Vec<Worker>,
    biases: BTreeMap<usize, DeviceBuffer>,
    routes: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
    statistics: DeviceBuffer<i32>,
    balance: Option<Balance>,
    routing: RoutedPlan,
    precision: RoutedPrecision,
    pub(super) decoding: bool,
    #[cfg(feature = "parallel-residual")]
    pub(super) residual: Option<[u64; 8]>,
    scale: f32,
}

impl Experts {
    pub(super) fn devices(&self) -> Vec<i32> {
        self.workers
            .iter()
            .map(|worker| worker.partition.device)
            .collect()
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn can_shard(&self, batch: usize) -> bool {
        self.workers.len() == 8
            && batch >= 4096
            && batch % 128 == 0
            && self.routing.tile(batch) == ExpertTile::Rows64
            && self
                .balance
                .as_ref()
                .is_some_and(|b| b.shared_rows(batch, 8) == batch / 8)
            && self
                .workers
                .iter()
                .all(|w| matches!(cuda_memory::compute_capability(w.partition.device), Ok(80)))
    }

    #[cfg(feature = "parallel-router")]
    fn row_input(&self, _rank: usize) -> Option<*mut f32> {
        #[cfg(feature = "parallel-residual")]
        if let Some(owners) = self.residual {
            return Some(owners[_rank] as *mut f32);
        }
        None
    }

    pub(super) fn primary(&self) -> i32 {
        self.workers[0].partition.device
    }

    pub(super) fn load(
        store: &mut Store,
        only: Option<usize>,
        placement: &[i32],
        projection_minimum: i32,
    ) -> Result<Self> {
        ensure!(store.contains(READY)?, "no published DeepSeek model");
        let (devices, layers) = partition_layers(store, only, placement)?;
        let (plan, supports_bfloat16) =
            crate::nn::linear::float8::bind(store, placement, projection_minimum)?;
        let precision = RoutedPrecision::read(store)?;
        ensure!(
            precision != RoutedPrecision::W4A16 || supports_bfloat16,
            "W4A16 routed experts require BF16 support on every device"
        );
        let primary = devices[0].device;
        let scale = store.scalar::<f64>("/model/deepseek/parameters/routed_scaling_factor")? as f32;
        let _guard = store.lock("device-weights")?;
        let mut workers = Vec::new();
        cuda_memory::connect(placement)?;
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
        drop(_guard);
        let mut experts = Self::new(workers, biases, scale, plan)?;
        experts.precision = precision;
        if only.is_none() {
            (experts.balance, experts.routing) =
                Balance::load(store, &experts.workers, supports_bfloat16)?;
        }
        Ok(experts)
    }

    fn new(
        workers: Vec<Worker>,
        biases: BTreeMap<usize, DeviceBuffer>,
        scale: f32,
        plan: Plan,
    ) -> Result<Self> {
        cuda_memory::select(workers[0].partition.device)?;
        let partitions = workers.len();
        let mut experts = Self {
            #[cfg(feature = "prefill-cublas")]
            shared_cache: Default::default(),
            plan,
            balance: None,
            routing: RoutedPlan::default(),
            precision: RoutedPrecision::default(),
            decoding: false,
            #[cfg(feature = "parallel-residual")]
            residual: None,
            schedules: BTreeMap::new(),
            computations: BTreeMap::new(),
            input: DeviceBuffer::new(WIDTH)?,
            workers,
            biases,
            addresses: DeviceBuffer::mapped(partitions * (LAYERS + 6))?,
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
            .as_chunks_mut::<{ LAYERS + 6 }>()
            .0
            .iter_mut()
            .zip(&mut self.workers)
        {
            worker
                .work
                .reserve(batch, self.routing.activation_rows(batch))?;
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

    pub(super) fn observe(&mut self, store: &mut Store, scored: usize, batch: usize) -> Result<()> {
        #[cfg(feature = "prefill-replicas")]
        if let Some(plan) = &mut self.balance {
            plan.calibrate(store, &self.workers, batch, scored)?;
        }
        let decoding = scored == batch;
        if let Some(plan) = &mut self.balance
            && decoding
        {
            plan.observe(store, &self.workers)?;
        }
        Ok(())
    }

    pub(super) fn reserve(&mut self, batch: usize) -> Result<()> {
        if let Some(plan) = &mut self.balance {
            plan.reserve(batch)?;
        }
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

    // Keep each sharded row on its owner through top-k. The routed input
    // buffer is idle until scatter, even when the shared expert overlaps.
    #[cfg(feature = "parallel-router")]
    fn parallel_scores(
        &self,
        recording: &Recording,
        plan: &Balance,
        layer: usize,
        rows: usize,
    ) -> Result<()> {
        use crate::rwkernel::{distribute_vocabulary_input, project_router};
        let primary = &self.workers[0];
        let fork = recording.last();
        let mut completed = [std::ptr::null_mut(); 8];
        for (rank, worker) in self.workers.iter().enumerate() {
            recording.resume(fork);
            cuda_memory::on_device(worker.partition.device, || {
                let (mapping, offset) = if rank == 0 {
                    (
                        &primary.weights[&layer],
                        primary.partition.count * ROUTED_BYTES,
                    )
                } else {
                    plan.shared(rank, layer)
                };
                let weight = mapping
                    .address()
                    .cast::<u8>()
                    .wrapping_add(offset + SHARED_BYTES)
                    .cast::<f32>();
                let elements = rows * WIDTH;
                let source = self.input.address.wrapping_add(rank * elements);
                let local = if let Some(local) = self.row_input(rank) {
                    local
                } else if rank == 0 {
                    source
                } else {
                    let local = worker.work.sum.address;
                    cuda_memory::check(unsafe {
                        distribute_vocabulary_input(source, local, elements.try_into()?)
                    })?;
                    local
                };
                let sharded = self.row_input(rank).is_some();
                let scores = if sharded {
                    ensure!(
                        worker.work.input.size >= rows * COUNT * 2,
                        "local router scores"
                    );
                    worker.work.input.address.cast::<f32>()
                } else {
                    primary.work.sum.address.wrapping_add(rank * rows * COUNT)
                };
                cuda_memory::check(unsafe {
                    project_router(weight, local, scores, rows.try_into()?)
                })?;
                if sharded {
                    cuda_memory::check(unsafe {
                        route_experts(
                            scores,
                            self.biases[&layer].address,
                            self.routes.address.add(rank * rows * ACTIVE * 2),
                            rows.try_into()?,
                            self.scale,
                        )
                    })?;
                }
                completed[rank] = recording.last();
                Ok(())
            })?;
        }
        recording.join(&completed[..self.workers.len()])
    }

    fn router_scores(&mut self, _recording: &Recording, layer: usize, batch: usize) -> Result<()> {
        #[cfg(feature = "parallel-router")]
        if let Some(plan) = &self.balance {
            let rows = plan.shared_rows(batch, self.workers.len());
            if rows < batch && rows >= 256 {
                return self.parallel_scores(_recording, plan, layer, rows);
            }
        }
        #[cfg(feature = "parallel-residual")]
        ensure!(
            self.residual.is_none(),
            "sharded residuals require parallel router scores"
        );
        let primary = &mut self.workers[0];
        primary
            .work
            .scores(&primary.weights[&layer], &self.input, batch)?;
        Ok(())
    }

    fn route(&mut self, _recording: &Recording, layer: usize, batch: usize) -> Result<()> {
        ensure!(self.biases.contains_key(&layer), "unloaded layer");
        #[cfg(feature = "inference-profile")]
        _recording.section("gpu_expert_prepare")?;
        self.router_scores(_recording, layer, batch)?;
        #[cfg(feature = "inference-profile")]
        _recording.section("gpu_expert_router_projection")?;
        #[cfg(feature = "parallel-residual")]
        if self.residual.is_some() {
            return Ok(());
        }
        cuda_memory::check(unsafe {
            route_experts(
                self.workers[0].work.sum.address,
                self.biases[&layer].address,
                self.routes.address,
                batch.try_into()?,
                self.scale,
            )
        })
    }

    pub(super) fn select_device(&mut self, layer: usize, batch: usize) -> Result<()> {
        let key = (layer, batch);
        if !self.schedules.contains_key(&key) {
            let graph = Graph::define(|recording| self.route(recording, layer, batch))?;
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
        let start = recording.last();
        self.route(recording, layer, batch)?;
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_expert_selection")?;
        #[cfg(feature = "prefill-replicas")]
        if batch >= 4096
            && !self.decoding
            && let Some(plan) = &self.balance
        {
            plan.count_routes(recording, layer, self.routes.address, batch)?;
        }
        self.compute(recording, layer, batch, Some(start))?;
        Ok(&self.input)
    }

    fn compute(
        &mut self,
        recording: &Recording,
        layer: usize,
        batch: usize,
        _route_start: Option<crate::storage::cuda_graph::Handle>,
    ) -> Result<()> {
        let partitions = self.workers.len();
        let count = self.workers[0].partition.count;
        let primary = self.primary();
        let rows = batch.try_into()?;
        let devices = partitions.try_into()?;
        let statistics = self.statistics.address.wrapping_add(layer * partitions * 2);
        let tile = self.routing.tile(batch);
        let distribute = match self.precision {
            RoutedPrecision::Checkpoint => distribute_channels,
            RoutedPrecision::W4A16 => crate::rwkernel::distribute_channels_a16,
        };
        let schedule_balanced = match tile {
            ExpertTile::Scalar => dispatch_balanced,
            ExpertTile::Rows16 => dispatch_balanced_tiled_16,
            ExpertTile::Rows32 => dispatch_balanced_tiled_32,
            #[cfg(feature = "experts-64")]
            ExpertTile::Rows64 => crate::rwkernel::dispatch_balanced_tiled_64,
        };
        let schedule = match tile {
            ExpertTile::Scalar => dispatch_experts,
            ExpertTile::Rows16 => dispatch_experts_tiled_16,
            ExpertTile::Rows32 => dispatch_experts_tiled_32,
            #[cfg(feature = "experts-64")]
            ExpertTile::Rows64 => crate::rwkernel::dispatch_experts_tiled_64,
        };
        let shared_rows = self
            .balance
            .as_ref()
            .map_or(batch, |plan| plan.shared_rows(batch, partitions));
        cuda_memory::check(unsafe {
            match &self.balance {
                // The sharded graph consumes only the token owner's endpoint
                // rows. Routing has finished with the primary score buffer,
                // so dispatch can reuse that space until the next layer.
                #[cfg(feature = "parallel-residual")]
                Some(plan)
                    if self.residual.is_some() && !self.decoding && self.can_shard(batch) =>
                {
                    let destinations: [_; 8] =
                        std::array::from_fn(|i| self.workers[i].work.destinations());
                    let mut last = recording.last();
                    let status = super::prefill::append_sharded_dispatch(
                        recording.graph,
                        &mut last,
                        self.routes.address,
                        destinations.as_ptr(),
                        statistics,
                        plan.placement(true).add(layer * COUNT * 8),
                        plan.outputs.address,
                        self.input.address,
                        rows,
                    );
                    if status == 0 {
                        recording.resume(last);
                    }
                    status
                }
                Some(plan) => schedule_balanced(
                    self.routes.address,
                    self.addresses.address,
                    statistics,
                    rows,
                    devices,
                    count.try_into()?,
                    plan.placement(!self.decoding && batch >= 4096)
                        .add(layer * COUNT * 8),
                    plan.histogram
                        .as_ref()
                        .filter(|_| self.decoding)
                        .map_or(std::ptr::null_mut(), |values| {
                            values.address.add(layer * COUNT)
                        }),
                    plan.outputs.address,
                    shared_rows.try_into()?,
                ),
                None => schedule(
                    self.routes.address,
                    self.addresses.address,
                    statistics,
                    rows,
                    devices,
                    layer.try_into()?,
                    count.try_into()?,
                    ROUTED_BYTES.try_into()?,
                ),
            }
        })?;
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_expert_dispatch")?;
        // Only the fused route + compute graph owns the local copies left by
        // parallel_scores. A standalone compute may have different inputs.
        #[cfg(all(feature = "prefill-cublas", feature = "parallel-router"))]
        let local_scatter = _route_start.is_some()
            && partitions == 8
            && shared_rows * partitions == batch
            && shared_rows >= 256
            && self
                .workers
                .iter()
                .all(|w| matches!(cuda_memory::compute_capability(w.partition.device), Ok(80)));
        #[cfg(feature = "experts-64")]
        let packed_rows = tile == ExpertTile::Rows64
            && partitions == 8
            && self.balance.is_some()
            && self
                .workers
                .iter()
                .all(|w| matches!(cuda_memory::compute_capability(w.partition.device), Ok(80)));
        #[cfg(not(feature = "experts-64"))]
        let packed_rows = false;
        #[cfg(all(feature = "prefill-cublas", feature = "parallel-router"))]
        let row_inputs: [_; 8] = std::array::from_fn(|i| self.row_input(i));
        #[cfg(feature = "prefill-cublas")]
        let mut packed_shared = [false; 8];
        let dispatch = recording.last();
        let mut transfers = Vec::with_capacity(partitions);
        let mut completed = Vec::with_capacity(partitions + 1);
        // Both branches read the same normalized residual. Dispatch and
        // scatter depend on routing, but the shared expert can start now.
        // Join both before the routed experts reuse gate/up/activation.
        #[cfg(feature = "parallel-residual")]
        let overlap = local_scatter
            && self.residual.is_some()
            && matches!(shared_rows, 1024 | 2048)
            && self.workers[0]
                .work
                .packed_shared(&self.plan, shared_rows)?;
        #[cfg(not(feature = "parallel-residual"))]
        let overlap = false;
        #[cfg(feature = "parallel-residual")]
        if overlap {
            for (rank, worker) in self.workers.iter_mut().enumerate() {
                cuda_memory::select(worker.partition.device)?;
                let mut last = _route_start.unwrap();
                cuda_memory::check(unsafe {
                    super::prefill::append_pack_activations(
                        recording.graph,
                        &mut last,
                        row_inputs[rank].unwrap().cast(),
                        std::ptr::null(),
                        worker.work.sum.address.cast(),
                        (shared_rows * WIDTH).try_into()?,
                    )
                })?;
                recording.resume(last);
                let (weights, offset) = if rank == 0 {
                    (&worker.weights[&layer], count * ROUTED_BYTES)
                } else {
                    self.balance.as_ref().unwrap().shared(rank, layer)
                };
                worker.work.shared_inner(
                    weights,
                    offset,
                    shared_rows,
                    &self.plan,
                    Some((recording, &self.shared_cache, true)),
                )?;
                transfers.push(recording.last());
            }
        }
        for (rank, worker) in self.workers.iter_mut().enumerate() {
            recording.resume(dispatch);
            cuda_memory::select(worker.partition.device)?;
            #[cfg(all(feature = "prefill-cublas", feature = "parallel-router"))]
            if local_scatter {
                let shared = worker.work.sum.address;
                let local = if let Some(local) = row_inputs[rank] {
                    local
                } else if rank == 0 {
                    self.input.address
                } else {
                    shared
                };
                // Never overwrite an in-place FP32 source with shorter BF16 rows.
                packed_shared[rank] =
                    local != shared && worker.work.packed_shared(&self.plan, shared_rows)?;
                let mut last = dispatch;
                cuda_memory::check(unsafe {
                    super::prefill::append_router_scatter(
                        recording.graph,
                        &mut last,
                        local,
                        if overlap {
                            std::ptr::null_mut()
                        } else {
                            shared
                        },
                        worker
                            .work
                            .endpoints
                            .address
                            .add(rank * shared_rows * partitions * 2),
                        shared_rows.try_into()?,
                        packed_shared[rank].into(),
                        (self.precision == RoutedPrecision::W4A16).into(),
                    )
                })?;
                transfers.push(last);
                continue;
            }
            cuda_memory::check(unsafe {
                distribute(
                    self.input.address,
                    worker.work.endpoints.address,
                    rows,
                    devices,
                    rank.try_into()?,
                )
            })?;
            transfers.push(recording.last());
            if rank == 0 && shared_rows == batch {
                worker.work.shared(
                    &worker.weights[&layer],
                    count * ROUTED_BYTES,
                    batch,
                    &self.plan,
                )?;
                match self.balance {
                    Some(_) => {
                        worker
                            .work
                            .project_routes(batch, tile, packed_rows, self.precision)?
                    }
                    None => worker.work.reduce(batch, true, tile, self.precision)?,
                }
                completed.push(recording.last());
            }
        }
        recording.join(&transfers)?;
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_expert_distribute")?;
        let distributed = recording.last();
        completed.push(distributed);
        for (rank, worker) in self
            .workers
            .iter_mut()
            .enumerate()
            .skip(usize::from(shared_rows == batch))
        {
            recording.resume(distributed);
            cuda_memory::select(worker.partition.device)?;
            if shared_rows != batch && !overlap {
                let (weights, offset) = if rank == 0 {
                    (&worker.weights[&layer], count * ROUTED_BYTES)
                } else {
                    self.balance.as_ref().unwrap().shared(rank, layer)
                };
                worker.work.shared_inner(
                    weights,
                    offset,
                    shared_rows,
                    &self.plan,
                    #[cfg(feature = "prefill-cublas")]
                    Some((recording, &self.shared_cache, packed_shared[rank])),
                )?;
            }
            match self.balance {
                Some(_) => worker
                    .work
                    .project_routes(batch, tile, packed_rows, self.precision)?,
                None => worker.work.reduce(batch, false, tile, self.precision)?,
            }
            completed.push(recording.last());
        }
        recording.join(&completed)?;
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_expert_compute")?;
        let ready = recording.last();
        let mut results = Vec::with_capacity(partitions);
        for (rank, worker) in self.workers.iter().enumerate() {
            recording.resume(ready);
            cuda_memory::select(worker.partition.device)?;
            #[cfg(feature = "parallel-residual")]
            if let Some(dst) = row_inputs[rank] {
                ensure!(packed_rows && local_scatter, "residual expert plan");
                let table = self
                    .balance
                    .as_ref()
                    .unwrap()
                    .outputs
                    .address
                    .wrapping_add(rank * shared_rows * 7);
                cuda_memory::check(unsafe {
                    crate::rwkernel::combine_token_rows(table, dst, rows / 8)
                })?;
                results.push(recording.last());
                continue;
            }
            cuda_memory::check(unsafe {
                match &self.balance {
                    #[cfg(feature = "experts-64")]
                    Some(plan) if packed_rows => crate::rwkernel::combine_packed_64(
                        plan.outputs.address,
                        self.input.address,
                        rows,
                        rank.try_into()?,
                    ),
                    Some(plan) => combine_balanced(
                        plan.outputs.address,
                        self.input.address,
                        rows,
                        devices,
                        rank.try_into()?,
                    ),
                    None => combine_channels(
                        worker.work.endpoints.address,
                        self.input.address,
                        rows,
                        devices,
                        rank.try_into()?,
                    ),
                }
            })?;
            results.push(recording.last());
        }
        cuda_memory::select(primary)?;
        recording.join(&results)?;
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_expert_combine")?;
        Ok(())
    }

    pub(super) fn forward_device(&mut self, layer: usize, batch: usize) -> Result<&DeviceBuffer> {
        let key = (layer, batch);
        if !self.computations.contains_key(&key) {
            let graph = Graph::define(|recording| self.compute(recording, layer, batch, None))?;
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
        let statistics = self
            .statistics
            .host_mut(self.statistics.size)?
            .as_chunks::<2>()
            .0;
        measure!(
            "expert_schedule",
            layers.len() * partitions * 2 * size_of::<i32>()
        );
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
            Plan::default(),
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

    #[cfg(feature = "parallel-router")]
    #[test]
    fn parallel_router_matches_all_scores_and_uneven_fallback() -> Result<()> {
        cuda_memory::select(0)?;
        let workers = vec![test_partition(0, 0)?, test_partition(1, 0)?];
        let mut model = Experts::new(workers, BTreeMap::new(), 1., Plan::default())?;
        let mut plan = Some(Balance::allocate(&model.workers, 0, false, 512, 0, None)?);
        for batch in [512, 513, 510, 514] {
            let inputs: Vec<_> = (0..batch * WIDTH)
                .map(|i| ((i * 7) % 127) as f32 - 63.)
                .collect();
            model.upload_input(&inputs)?;
            let reference = Graph::define(|r| model.router_scores(r, 0, batch))?;
            reference.launch()?;
            let expected = model.workers[0].work.sum.download(batch * COUNT)?;
            model.balance = plan.take();
            let graph = Graph::define(|r| model.router_scores(r, 0, batch))?;
            for _ in 0..2 {
                model.workers[0]
                    .work
                    .sum
                    .upload(0, &vec![f32::NAN; batch * COUNT])?;
                graph.launch()?;
                let actual = model.workers[0].work.sum.download(batch * COUNT)?;
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
            plan = model.balance.take();
        }
        Ok(())
    }

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn sharded_topk_matches_primary_on_replay() -> Result<()> {
        cuda_memory::select(0)?;
        const B: usize = 512;
        let mut bias = DeviceBuffer::new(COUNT)?;
        bias.upload(
            0,
            &(0..COUNT).map(|i| (i % 7) as f32 / 16.).collect::<Vec<_>>(),
        )?;
        let workers = vec![test_partition(0, 0)?, test_partition(1, 0)?];
        let mut model = Experts::new(workers, BTreeMap::from([(0, bias)]), 1.5, Plan::default())?;
        model.reserve(B)?;
        model.balance = Some(Balance::allocate(&model.workers, 0, false, 512, 0, None)?);
        let reference = Graph::define(|r| model.route(r, 0, B))?;
        let mut owners = [0; 8];
        owners[0] = model.input.address as u64;
        owners[1] = model.input.address.wrapping_add(B / 2 * WIDTH) as u64;
        model.residual = Some(owners);
        let local = Graph::define(|r| model.route(r, 0, B))?;
        for step in [0, 1, 2] {
            let mut values = vec![0.; B * WIDTH];
            for (i, row) in values.chunks_mut(WIDTH).enumerate() {
                row[0] = ((i + step) % 5) as f32 - 2.;
                row[1] = ((i + step) % 3) as f32;
            }
            model.upload_input(&values)?;
            reference.launch()?;
            let expected = model.routes.download(B * ACTIVE * 2)?;
            model.routes.upload(0, &vec![f32::NAN; B * ACTIVE * 2])?;
            local.launch()?;
            assert_eq!(model.routes.download(B * ACTIVE * 2)?, expected);
        }
        Ok(())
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
        let mut experts = Experts::new(workers, BTreeMap::from([(0, bias)]), 1., Plan::default())?;
        let mut routes_seen = [false; 8];
        for batch in [8, 1, 5, 9, 8, 33, 48, 63, 64] {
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
        let batch = 64;
        let mut inputs = vec![0.; batch * WIDTH];
        for (sample, row) in inputs.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            for (column, value) in row.iter_mut().enumerate() {
                *value = ((column * 3 + sample) % 13 + 1) as f32 * 0.125;
            }
            row[8] = if sample % 4 == 0 { 0. } else { 16. };
        }
        experts.upload_input(&inputs)?;
        experts.select_device(0, batch)?;
        let reference = experts.forward_device(0, batch)?.download(inputs.len())?;
        let mut expected = vec![0i32; COUNT];
        for route in experts.selected(batch)? {
            expected[route.expert] += 1;
        }
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut balance = Balance::allocate(&experts.workers, 1, false, 8, 1, None)?;
        balance.install(&mut store, &experts.workers, &[0; COUNT])?;
        experts.balance = Some(balance);
        experts.decoding = true;
        experts.reserve(batch)?;
        let graph = Graph::define(|recording| {
            experts.append(recording, 0, batch)?;
            Ok(())
        })?;
        let mut peak = Vec::new();
        for _ in 0..2 {
            experts.upload_input(&inputs)?;
            graph.launch()?;
            experts.verify_schedule(0..1, batch)?;
            let output = experts.input.download(inputs.len())?;
            assert!(
                output
                    .iter()
                    .zip(&reference)
                    .all(|(left, right)| left.to_bits() == right.to_bits())
            );
            let histogram = experts
                .balance
                .as_mut()
                .unwrap()
                .histogram
                .as_mut()
                .unwrap()
                .host_mut(COUNT)?;
            assert_eq!(histogram, expected);
            peak.push(
                *experts
                    .statistics
                    .host_mut(16)?
                    .iter()
                    .step_by(2)
                    .max()
                    .unwrap(),
            );
            experts.observe(&mut store, batch, batch)?;
        }
        assert!(peak[1] < peak[0], "{peak:?}");
        let mut plan = serde_json::json!({});
        snapshot(&mut store, &mut plan)?;
        assert_eq!(plan["/execution/experts/placement/updates"], 3);
        let owners = plan["/execution/experts/placement/stripe_devices"]
            .as_array()
            .unwrap();
        assert_eq!(owners.len(), COUNT * 8);
        assert!(owners[..ACTIVE * 8].iter().any(|rank| rank != 0));
        Ok(())
    }

    #[test]
    fn eight_partitions_exchange_every_channel() -> Result<()> {
        exchange(&[0; 8])
    }

    #[test]
    #[ignore = "requires eight CUDA devices with all-to-all peer access"]
    fn eight_devices_exchange_every_channel() -> Result<()> {
        let devices = cuda_memory::eight_peer_devices()?;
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
