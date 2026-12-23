use super::super::{TokenBlock, Workspace};
#[cfg(test)]
use super::text::{normalize, round};
use super::{
    dspark,
    experts::{LAYERS, WIDTH},
    index, indexer,
    parallel::{HistoryExecution, Inputs, ParallelAttention},
    projection::{Projections, SOURCES, quantize},
    text::vector,
};
use crate::storage::{
    Store,
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::Result;
use std::sync::LazyLock;

pub(super) const CONTEXT: usize = 512;
pub(crate) const HEAD: usize = 512;
pub(crate) const PAIRED_WIDTH: usize = (SOURCES.len() - 1) * 2 * HEAD;
pub(super) const LATENT: usize = 1280;
pub(super) const HISTORY: usize = 1 + 128 + super::index::SELECTED_ROWS;

pub(crate) use crate::rwkernel::cache_attention_input;
pub(super) use crate::rwkernel::normalize_projection;
use crate::rwkernel::{normalize_compressed_projection, project_pair};

pub(super) fn search_extent(end: usize, context: usize) -> usize {
    end.next_power_of_two().max(CONTEXT).min(context)
}

fn frequencies(compressed: bool) -> [f32; 32] {
    let base: f32 = if compressed { 160000.0 } else { 10000.0 };
    let correction =
        |rotations: f32| 32.0 * (65536.0 / (rotations * std::f32::consts::TAU)).ln() / base.ln();
    let low = correction(32.0).floor();
    let high = correction(1.0).ceil();
    std::array::from_fn(|index| {
        let mut frequency = base.powf(-(index as f32) / 32.0);
        if compressed {
            let ramp = ((index as f32 - low) / (high - low)).clamp(0.0, 1.0);
            frequency = frequency / 16.0 * ramp + frequency * (1.0 - ramp);
        }
        frequency
    })
}

pub(super) fn rotations(position: usize, compressed: bool) -> [f32; 64] {
    static FREQUENCIES: LazyLock<[[f32; 32]; 2]> =
        LazyLock::new(|| [frequencies(false), frequencies(true)]);
    let mut pairs = [0.; 64];
    for (index, frequency) in FREQUENCIES[usize::from(compressed)].iter().enumerate() {
        let (sine, cosine) = (position as f32 * frequency).sin_cos();
        pairs[index * 2] = sine;
        pairs[index * 2 + 1] = cosine;
    }
    pairs
}

#[cfg(test)]
pub(super) fn rotate(row: &mut [f32], pairs: &[f32; 64]) {
    let start = row.len() - 64;
    for (values, &[sine, cosine]) in row[start..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(pairs.as_chunks::<2>().0)
    {
        let [left, right] = *values;
        *values = [
            round(left * cosine - right * sine),
            round(left * sine + right * cosine),
        ];
    }
}

#[cfg(feature = "parallel-residual")]
pub(super) struct ShardedQueries<'a> {
    pub(super) owners: &'a super::mixing::Shards,
    pub(super) keys_ready: [crate::storage::cuda_graph::Handle; 8],
}

pub(super) struct Attention {
    pub(super) indexer: Option<indexer::Indexer>,
    pub(super) context: usize,
    pub(super) extent: usize,
    prepared_positions: usize,
    pub(super) parallel: ParallelAttention,
    sink: DeviceBuffer,
    requests: DeviceBuffer<u64>,
    records: DeviceBuffer<u64>,
    pub(super) query_gain: DeviceBuffer,
    key_gain: DeviceBuffer,
    pub(super) keys: DeviceBuffer,
    compressed: DeviceBuffer,
    pairs: DeviceBuffer<u64>,
    compressor_gain: DeviceBuffer,
    pub(super) rotations: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
}

impl Attention {
    pub(super) fn new(store: &mut Store, devices: Vec<i32>, context: usize) -> Result<Self> {
        let mut sink = DeviceBuffer::new(LAYERS * 64)?;
        let mut query_gain = DeviceBuffer::new(LAYERS * LATENT)?;
        let mut key_gain = DeviceBuffer::new(LAYERS * HEAD)?;
        for layer in 0..LAYERS {
            let data = store.weight_page(&format!("deepseek/layers/{layer}/attn/attn_sink"), 0)?;
            anyhow::ensure!(data.len() == 64 * 4, "attention sink length");
            sink.upload(layer * 64, bytemuck::cast_slice(data))?;
            let root = format!("layers/{layer}/attn");
            query_gain.upload(
                layer * LATENT,
                &vector(store, &format!("{root}/q_norm/weight"), LATENT)?,
            )?;
            key_gain.upload(
                layer * HEAD,
                &vector(store, &format!("{root}/kv_norm/weight"), HEAD)?,
            )?;
        }
        let mut compressor_gain = DeviceBuffer::new(SOURCES.len() * HEAD)?;
        for (index, layer) in SOURCES.iter().enumerate() {
            let path = format!("layers/{layer}/attn/compressor/norm/weight");
            compressor_gain.upload(index * HEAD, &vector(store, &path, HEAD)?)?;
        }
        let rotations = DeviceBuffer::new((context + dspark::BLOCK) * 128)?;
        let parallel = ParallelAttention::load(store, devices, LAYERS)?;
        let requests = DeviceBuffer::mapped(7 + parallel.routing_words(1))?;
        Ok(Self {
            context,
            extent: 0,
            prepared_positions: 0,
            indexer: (context > CONTEXT)
                .then(|| indexer::Indexer::new(1, CONTEXT))
                .transpose()?,
            parallel,
            sink,
            requests,
            records: DeviceBuffer::new(2)?,
            query_gain,
            key_gain,
            keys: DeviceBuffer::new(HEAD)?,
            compressed: DeviceBuffer::new(HEAD)?,
            pairs: DeviceBuffer::new(1)?,
            compressor_gain,
            rotations,
            addresses: DeviceBuffer::new(HISTORY)?,
        })
    }

    pub(super) fn prepare(
        &mut self,
        blocks: &mut [TokenBlock<'_>],
        sharded: bool,
    ) -> Result<(bool, usize)> {
        let layers = self.parallel.history.layers(
            blocks
                .iter()
                .map(|block| (block.transient_prompt, block.positions().end)),
        );
        #[cfg(feature = "parallel-residual")]
        let layers = if layers == LAYERS
            && self.indexer.is_some()
            && blocks
                .iter()
                .all(|b| b.score_from == b.tokens.len() && b.configuration.speculative_tokens == 0)
        {
            blocks
                .iter()
                .map(|b| {
                    self.parallel
                        .history
                        .replay_depth(b.transient_prompt, b.positions().end)
                })
                .max()
                .unwrap_or(LAYERS)
        } else {
            layers
        };
        let batch = blocks.iter().map(|block| block.tokens.len()).sum::<usize>();
        self.parallel.reserve(batch)?;
        let replicated = blocks
            .iter()
            .any(|block| block.session.replicated_history());
        let tables = self.parallel.history.devices.history_tables();
        let expanded = batch * tables * HISTORY > self.addresses.size;
        if expanded {
            self.addresses = DeviceBuffer::new(batch * tables * HISTORY)?;
            self.requests =
                DeviceBuffer::mapped(1 + 6 * batch + self.parallel.routing_words(batch))?;
            self.records = DeviceBuffer::new(batch * 2)?;
            self.keys = DeviceBuffer::new(batch * HEAD)?;
            self.compressed = DeviceBuffer::new(batch * HEAD)?;
            self.pairs = DeviceBuffer::new(batch)?;
        }
        let end = blocks
            .iter()
            .map(|block| block.positions().end)
            .max()
            .unwrap();
        anyhow::ensure!(
            end <= self.context,
            "attention position outside rotation table"
        );
        self.extent = search_extent(end, self.context);
        let capacity = self.rotations.size / 128;
        while self.prepared_positions < end + dspark::BLOCK {
            let stop = (self.prepared_positions + 4096).min(capacity);
            for compressed in [false, true] {
                let angles: Vec<_> = (self.prepared_positions..stop)
                    .map(|position| rotations(position, compressed))
                    .collect();
                self.rotations.upload(
                    (usize::from(compressed) * capacity + self.prepared_positions) * 64,
                    angles.as_flattened(),
                )?;
            }
            self.prepared_positions = stop;
        }
        measure!(
            "position_records",
            (1 + 6 * blocks.len()) * size_of::<u64>()
        );
        let offset = 1 + 6 * batch;
        let (requests, routing) = self
            .requests
            .host_mut(offset + self.parallel.routing_words(batch))?
            .split_at_mut(offset);
        if replicated {
            self.parallel.execution = HistoryExecution::Replicated;
        } else {
            self.parallel.plan_history(batch, routing, |source| {
                blocks.iter().map(move |block| {
                    (
                        block.session.history_owner(source, block.positions().end),
                        block.tokens.len(),
                    )
                })
            });
        }
        #[cfg(feature = "inference-profile")]
        self.parallel.profile_history(batch, blocks, layers);
        requests[0] = blocks.len() as u64;
        let mut destination = 0;
        let mut score_extent = end;
        for (block, span) in blocks.iter_mut().zip(requests[1..].as_chunks_mut::<6>().0) {
            let positions = block.positions();
            score_extent = score_extent.max(block.transient_prompt.unwrap_or(0));
            let table = block
                .session
                .attention_table(positions.end, &self.parallel.history.devices.ranks()[1..])?;
            let (base, capacity) = block.session.pair_storage();
            let floor = self.parallel.history.window_floor(block);
            #[cfg(feature = "parallel-residual")]
            let floor = if self.indexer.is_some() && block.configuration.speculative_tokens == 0 {
                // Bit 30 selects a layer-dependent floor. The low 30 bits
                // encode a signed offset, negative for prompts shorter than
                // the decoder dependency span. Clamp only after adding each
                // layer's offset, in both the native and TileLang kernels.
                match block.transient_prompt {
                    Some(tokens) if self.parallel.history.bounded_replay => {
                        (1 << 30) | (tokens.wrapping_sub(super::SINGLE_SCORE_TAIL) & 0x3fff_ffff)
                    }
                    _ => floor,
                }
            } else {
                floor
            };
            *span = [
                table,
                positions.start as u64 | (floor as u64) << 32,
                destination,
                positions.len() as u64,
                base,
                capacity,
            ];
            destination += positions.len() as u64;
        }
        let resized = match &mut self.indexer {
            Some(indexer) => {
                let extent = search_extent(score_extent, self.context);
                let rows = indexer::Indexer::primary_rows(
                    self.parallel.history.devices,
                    batch,
                    extent,
                    sharded,
                );
                indexer.reserve_rows(batch, extent, rows)?
            }
            None => false,
        };
        Ok((expanded || resized, layers))
    }

    pub(super) fn expand_positions(&self, batch: usize) -> Result<()> {
        check(unsafe {
            crate::rwkernel::expand_attention_windows(
                self.requests.address,
                self.records.address,
                self.pairs.address,
                batch.try_into()?,
            )
        })
    }

    fn prepare_history<'a>(
        &mut self,
        _recording: Option<&crate::storage::cuda_graph::Recording>,
        work: &Workspace,
        projections: &'a Projections,
        layer: usize,
        batch: usize,
    ) -> Result<indexer::Inputs<'a>> {
        let elements = batch * WIDTH;
        let count = batch.try_into()?;
        let rotations = self
            .rotations
            .address
            .wrapping_add(usize::from(layer >= 2) * (self.rotations.size / 2));
        let sources = SOURCES.partition_point(|&first| first <= layer);
        let ratio = if layer < super::LAST_SOURCE { 2 } else { 1 };
        let inputs = indexer::Inputs {
            projections,
            layer,
            batch,
            rotations,
            records: self.records.address,
            extent: self.extent,
            ratio,
            source: sources as i32 - 1,
        };
        if SOURCES.contains(&layer) {
            let path = format!("layers/{layer}/attn/compressor");
            let index = sources - 1;
            if ratio == 2 {
                let weights = projections.compressor_weight(&format!("{path}/wkv"));
                let gates = projections.compressor_weight(&format!("{path}/wgate"));
                #[cfg(feature = "parallel-compressor")]
                let distributed = _recording.filter(|_| {
                    batch >= 2048
                        && batch.is_multiple_of(8)
                        && self.parallel.history.devices.ranks().len() == 8
                });
                #[cfg(not(feature = "parallel-compressor"))]
                let distributed: Option<&crate::storage::cuda_graph::Recording> = None;
                if distributed.is_none() {
                    check(unsafe {
                        project_pair(
                            work.input.address,
                            weights.address(),
                            gates.address(),
                            self.pairs.address,
                            self.records.address,
                            count,
                            index as i32,
                        )
                    })?;
                }
                #[cfg(feature = "parallel-compressor")]
                if let Some(recording) = distributed {
                    self.parallel.project_pairs(
                        recording,
                        weights,
                        Some(gates),
                        &self.compressed,
                        &work.input,
                        &self.pairs,
                        &self.records,
                        batch,
                        index,
                    )?;
                }
            } else {
                #[cfg(feature = "parallel-compressor")]
                let distributed = _recording.filter(|_| {
                    batch >= 2048
                        && batch % 8 == 0
                        && self.parallel.history.devices.ranks().len() == 8
                });
                #[cfg(not(feature = "parallel-compressor"))]
                let distributed: Option<&crate::storage::cuda_graph::Recording> = None;
                #[cfg(feature = "parallel-compressor")]
                if let Some(r) = distributed {
                    self.parallel.project_pairs(
                        r,
                        projections.compressor_weight(&format!("{path}/wkv")),
                        None,
                        &self.compressed,
                        &work.input,
                        &self.pairs,
                        &self.records,
                        batch,
                        index,
                    )?;
                }
                if distributed.is_none() {
                    projections.project(
                        &format!("{path}/wkv"),
                        &work.input,
                        &mut self.compressed,
                        elements,
                    )?;
                }
            }
            check(unsafe {
                normalize_compressed_projection(
                    self.pairs.address,
                    self.records.address,
                    self.compressor_gain.address.add(index * HEAD),
                    self.compressed.address,
                    count,
                    index as i32,
                )
            })?;
            if let Some(indexer) = &mut self.indexer {
                indexer.key(&inputs, &self.compressed)?;
            }
        }
        Ok(inputs)
    }

    pub(super) fn store_replay_source(
        &mut self,
        recording: &crate::storage::cuda_graph::Recording,
        work: &mut Workspace,
        projections: &Projections,
        batch: usize,
    ) -> Result<()> {
        let layer = super::LAST_SOURCE;
        let inputs = self.prepare_history(Some(recording), work, projections, layer, batch)?;
        let (quantized_input, _) = quantize(work, batch * WIDTH)?;
        projections.project_batch(
            recording,
            "wkv",
            &format!("layers/{layer}/attn/wkv"),
            quantized_input,
            &mut self.keys,
            batch * WIDTH,
        )?;
        check(unsafe {
            let store = match self.parallel.execution {
                HistoryExecution::Replicated => crate::rwkernel::store_replicated_replay_source,
                _ => crate::rwkernel::store_replay_source,
            };
            store(
                inputs.records,
                self.keys.address,
                self.key_gain.address.add(layer * HEAD),
                inputs.rotations,
                self.compressed.address,
                batch.try_into()?,
                layer as i32,
                LAYERS as i32 + inputs.source,
            )
        })
    }

    #[cfg(feature = "parallel-residual")]
    fn append_local_keys(
        keys: &DeviceBuffer,
        key_gain: &DeviceBuffer,
        compressed: &DeviceBuffer,
        recording: &crate::storage::cuda_graph::Recording,
        inputs: &indexer::Inputs<'_>,
    ) -> Result<crate::storage::cuda_graph::Handle> {
        let layer = inputs.layer;
        let mut ready = recording.last();
        check(unsafe {
            super::prefill::append_cache_keys(
                recording.graph,
                &mut ready,
                inputs.records,
                keys.address,
                key_gain.address.add(layer * HEAD),
                inputs.rotations,
                compressed.address,
                inputs.batch.try_into()?,
                layer as i32,
                inputs.ratio,
                inputs.source,
                SOURCES.contains(&layer).into(),
            )
        })?;
        Ok(ready)
    }

    #[cfg(feature = "parallel-residual")]
    pub(super) fn store_window(
        &mut self,
        recording: &crate::storage::cuda_graph::Recording,
        work: &Workspace,
        projections: &Projections,
        layer: usize,
        batch: usize,
    ) -> Result<()> {
        debug_assert!(layer > super::LAST_SOURCE);
        let inputs = self.prepare_history(Some(recording), work, projections, layer, batch)?;
        recording.resume(Self::append_local_keys(
            &self.keys,
            &self.key_gain,
            &self.compressed,
            recording,
            &inputs,
        )?);
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        recording: &crate::storage::cuda_graph::Recording,
        work: &mut Workspace,
        projections: &Projections,
        layer: usize,
        batch: usize,
        #[cfg(feature = "parallel-residual")] queries: Option<ShardedQueries<'_>>,
    ) -> Result<&DeviceBuffer> {
        measure!("attention");
        let root = format!("layers/{layer}/attn");
        let elements = batch * WIDTH;
        let count = batch.try_into()?;
        let inputs = self.prepare_history(Some(recording), work, projections, layer, batch)?;
        let rotations = inputs.rotations;
        let ratio = inputs.ratio;
        let source = usize::try_from(inputs.source).ok();
        #[cfg(feature = "parallel-residual")]
        let sharded = projections.prefill.residual.get().is_some();
        #[cfg(not(feature = "parallel-residual"))]
        let sharded = false;
        let local = sharded && self.parallel.execution == HistoryExecution::Replicated;
        let placement = self.parallel.history.devices;
        let (query_ready, latent, hidden) = if sharded {
            #[cfg(feature = "inference-profile")]
            recording.section("gpu_attention_prepare")?;
            (recording.last(), &*self.parallel.latent(), &work.input)
        } else {
            let (quantized_input, hidden) = quantize(work, elements)?;
            #[cfg(feature = "inference-profile")]
            recording.section("gpu_attention_prepare")?;
            let quantized = recording.last();
            projections.project_batch(
                recording,
                "wq_a",
                &format!("{root}/wq_a"),
                quantized_input,
                self.parallel.latent(),
                elements,
            )?;
            let latent = self.parallel.prepare_queries(
                recording,
                projections,
                self.query_gain.address.wrapping_add(layer * LATENT),
                count,
            )?;
            let query_ready = recording.last();
            recording.resume(quantized);
            projections.project_batch(
                recording,
                "wkv",
                &format!("{root}/wkv"),
                quantized_input,
                &mut self.keys,
                elements,
            )?;
            (query_ready, latent, &*hidden)
        };
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_attention_projections")?;
        // Cache writes only depend on the projected keys and compressed
        // values. Index scoring can run concurrently on separate buffers.
        #[cfg(feature = "parallel-residual")]
        let stored = if local {
            // On non-source layers the window only consumes Wkv. Keep the
            // query path independent, then join both before reading history.
            let ready = recording.last();
            if let Some(inputs) = &queries
                && !SOURCES.contains(&layer)
            {
                recording.join(&inputs.keys_ready)?;
            }
            let written = Self::append_local_keys(
                &self.keys,
                &self.key_gain,
                &self.compressed,
                recording,
                &inputs,
            )?;
            recording.resume(ready);
            Some(written)
        } else {
            None
        };
        if let Some(indexer) = &mut self.indexer
            && self.extent / ratio as usize > index::SELECTED_ROWS
            && index::LAYERS.contains(&layer)
        {
            // With row-sharded Q/KV both projections finish at the same
            // barrier. CUDA rejects duplicate edges into the join node.
            if query_ready != recording.last() {
                recording.join(&[query_ready, recording.last()])?;
            }
            indexer.query(
                recording,
                placement,
                &inputs,
                hidden,
                latent,
                #[cfg(feature = "parallel-residual")]
                queries.map(|q| q.owners),
            )?;
            #[cfg(feature = "inference-profile")]
            recording.section("gpu_attention_index_selection")?;
        }
        {
            measure!("cache_batch");
            #[cfg(feature = "parallel-residual")]
            if let Some(stored) = stored {
                self.parallel.local_history(
                    recording,
                    self.records.address,
                    self.indexer.as_ref().unwrap().selected.address,
                    layer,
                    ratio,
                    source,
                    count,
                )?;
                recording.join(&[stored, recording.last()])?;
            }
            if !local {
                check(unsafe {
                    let cache = match self.parallel.execution {
                        HistoryExecution::Replicated => {
                            crate::rwkernel::cache_replicated_attention_input
                        }
                        _ => cache_attention_input,
                    };
                    cache(
                        self.records.address,
                        self.keys.address,
                        self.key_gain.address.add(layer * HEAD),
                        rotations,
                        self.compressed.address,
                        self.addresses.address,
                        self.indexer
                            .as_ref()
                            .map_or(std::ptr::null(), |indexer| indexer.selected.address),
                        count,
                        layer as i32,
                        ratio,
                        source.map_or(0, |index| (LAYERS + index) as i32),
                        SOURCES.contains(&layer).into(),
                    )
                })?;
            }
        }
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_attention_cache_path")?;
        self.parallel.forward(
            recording,
            Inputs {
                #[cfg(feature = "parallel-residual")]
                packed_primary_latent: sharded
                    && self
                        .parallel
                        .packed_primary_latent(projections, layer, count),
                #[cfg(all(feature = "prefill-cublas", not(feature = "parallel-residual")))]
                packed_primary_latent: false,
                #[cfg(feature = "parallel-residual")]
                packed_heads: sharded
                    && self.parallel.execution == HistoryExecution::Replicated
                    && self.parallel.history.matrices(batch).1
                    && matches!(projections.plan.kernel(1024, 4096, 1, batch), (1.., 0)),
                query_ready,
                projections,
                layer,
                batch: count,
                rotations,
                records: self.records.address,
                history: self.addresses.address,
                routing: self.requests.address.wrapping_add(1 + 6 * batch),
                source,
                sink: self.sink.address.wrapping_add(layer * 64),
            },
        )?;
        Ok(&self.parallel.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotation_matches_position_511() {
        for (compressed, expected) in [
            (
                false,
                [
                    [0.86328125, 0.5078125],
                    [-0.96484375, 0.265625],
                    [0.3515625, 0.9375],
                ],
            ),
            (
                true,
                [
                    [-0.28320313, 0.9609375],
                    [0.90625, 0.41992188],
                    [0.99609375, 0.0859375],
                ],
            ),
        ] {
            let mut row = [0.; HEAD];
            for index in (0..HEAD).step_by(2) {
                row[index] = 1.;
            }
            rotate(&mut row, &rotations(511, compressed));
            assert_eq!(row[446], 1.);
            for (index, pair) in [15, 18, 21].into_iter().zip(expected) {
                assert_eq!(row[448 + 2 * index..450 + 2 * index], pair);
            }
        }
    }

    #[test]
    fn replay_attention_positions_across_request_boundaries() -> Result<()> {
        let batch = 1920;
        let mut requests = DeviceBuffer::mapped(1 + 6 * batch)?;
        let records = DeviceBuffer::new(2 * batch)?;
        let pairs = DeviceBuffer::new(batch)?;
        let graph = crate::storage::cuda_graph::Graph::define(|_| {
            check(unsafe {
                crate::rwkernel::expand_attention_windows(
                    requests.address,
                    records.address,
                    pairs.address,
                    batch as i32,
                )
            })
        })?;
        for length in [1920, 1, 127, 32, 65] {
            let count = batch.div_ceil(length);
            let descriptions = requests.host_mut(1 + 6 * count)?;
            descriptions[0] = count as u64;
            let mut positions = Vec::new();
            let mut addresses = Vec::new();
            for (index, span) in descriptions[1..]
                .as_chunks_mut::<6>()
                .0
                .iter_mut()
                .enumerate()
            {
                let first = 1_000_001 + index;
                let floor = ((first - index % 129) as u64) << 32;
                let start = index * length;
                let rows = length.min(batch - start);
                let capacity = rows / 2 + 1;
                let table = (1_u64 << 37) + index as u64;
                let base = table << 8;
                *span = [
                    table,
                    floor | first as u64,
                    start as u64,
                    rows as u64,
                    base,
                    capacity as u64,
                ];
                for position in first..first + rows {
                    positions.extend([table, floor | position as u64]);
                    let slot = (position & !1) % (2 * capacity);
                    addresses.push(base + (slot * PAIRED_WIDTH * size_of::<f32>()) as u64);
                }
            }
            graph.launch()?;
            assert_eq!(records.download(2 * batch)?, positions);
            assert_eq!(pairs.download(batch)?, addresses);
        }
        Ok(())
    }

    #[test]
    fn device_projection_preparation_matches_host() -> Result<()> {
        let batch = 7;
        let mut values = DeviceBuffer::new(batch * LATENT)?;
        let mut gain = DeviceBuffer::new(LATENT)?;
        let samples = |count| {
            (0..count)
                .map(|index| round((index as f32 * 0.017).sin()))
                .collect::<Vec<_>>()
        };
        for width in [HEAD, LATENT] {
            let mut input = samples(batch * width);
            input[..width].fill(0.);
            let weight = samples(width);
            values.upload(0, &input)?;
            gain.upload(0, &weight)?;
            check(unsafe {
                normalize_projection(values.address, gain.address, batch as i32, width as i32)
            })?;
            for row in input.chunks_exact_mut(width) {
                normalize(row, &weight);
            }
            assert_eq!(values.download(input.len())?, input);
        }
        Ok(())
    }

    #[test]
    fn unfinished_pair_survives_session_reopen() -> Result<()> {
        use crate::storage::session::{Layout, Restoration, Session};
        let directory = tempfile::tempdir()?;
        let layout = Layout {
            layers: 1,
            stride: HEAD,
            element: crate::storage::session::CacheElement::Float16E8M7,
            restoration: Restoration::Checkpoint {
                resident_rows: CONTEXT,
                paired_width: PAIRED_WIDTH,
            },
        };
        let mut store = Store::open(directory.path())?;
        let mut session = Session::start(&mut store, "pair", &[12], 4, layout, true)?;
        let mut records = DeviceBuffer::<u64>::mapped(6)?;
        let mut pairs = DeviceBuffer::<u64>::mapped(3)?;
        let mut inputs = DeviceBuffer::new(3 * WIDTH)?;
        let mut weights = DeviceBuffer::new(HEAD * WIDTH)?;
        let mut gates = DeviceBuffer::new(HEAD * WIDTH)?;
        let mut matrix = vec![0.; HEAD * WIDTH];
        for (index, row) in matrix.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            row[2 * (index % 2)] = 1.;
        }
        weights.upload(0, &matrix)?;
        for row in matrix.as_chunks_mut::<WIDTH>().0 {
            row.fill(0.);
            row[1] = 1.;
        }
        gates.upload(0, &matrix)?;
        let mut sample = vec![0.; 3 * WIDTH];
        sample[0] = 2.;
        sample[1] = 3f32.ln();
        sample[2] = 4.;
        sample[WIDTH] = 6.;
        sample[WIDTH + 2] = 8.;
        sample[2 * WIDTH] = 11.;
        inputs.upload(0, &sample)?;
        for index in 0..3 {
            records.host_mut(6)?[index * 2 + 1] = index as u64;
            pairs.host_mut(3)?[index] = session.pair_address(index);
        }
        check(unsafe {
            project_pair(
                inputs.address,
                weights.address,
                gates.address,
                pairs.address,
                records.address,
                3,
                0,
            )
        })?;
        let output = DeviceBuffer::new(HEAD * 3)?;
        let mut gain = DeviceBuffer::new(HEAD)?;
        gain.upload(0, &[1.; HEAD])?;
        let mut expected = [3., 5.].repeat(HEAD / 2);
        normalize(&mut expected, &[1.; HEAD]);
        check(unsafe {
            normalize_compressed_projection(
                pairs.address,
                records.address,
                gain.address,
                output.address,
                3,
                0,
            )
        })?;
        let result = output.download(HEAD * 3)?;
        assert_eq!(result[..HEAD], [0.; HEAD]);
        assert_eq!(result[HEAD..2 * HEAD], expected);
        session.history.pages[0].upload_bytes(0, &[0; HEAD * size_of::<half::bf16>()])?;
        session.begin_verification();
        session.advance_device(&[12, 13, 14]);
        session.accept(1);
        session.commit(&mut store)?;
        let next = Session::start(&mut store, "pair", &[12, 13], 4, layout, true)?;
        assert_eq!(next.position(), 1);
        pairs.host_mut(1)?[0] = next.pair_address(1);
        records.host_mut(2)?[1] = 1;
        inputs.upload(0, &sample[WIDTH..2 * WIDTH])?;
        check(unsafe {
            project_pair(
                inputs.address,
                weights.address,
                gates.address,
                pairs.address,
                records.address,
                1,
                0,
            )
        })?;
        check(unsafe {
            normalize_compressed_projection(
                pairs.address,
                records.address,
                gain.address,
                output.address,
                1,
                0,
            )
        })?;
        assert_eq!(output.download(HEAD)?, expected);
        Ok(())
    }
}
