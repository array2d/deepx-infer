use super::super::{
    Logits, Plan, TokenBlock, TransformerDecoder, Weights, Workspace, chat::Template, greedy_batch,
    select_greedy_tokens,
};
use super::{
    Engram,
    attention::{Attention, CONTEXT},
    dspark::DSpark,
    engram,
    experts::{Experts, LAYERS, WIDTH},
    mixing::Streams,
    parallel::HistoryExecution,
    projection::{Projections, SOURCES, VOCABULARY, decode},
    vocabulary::{ParallelVocabulary, VocabularyOutput},
};
use crate::inference::DeviceSampling;
use crate::storage::{
    Store,
    cuda_graph::{Graph, Recording},
    cuda_memory::{DeviceBuffer, check},
    session::{Layout, Restoration},
};
use anyhow::{Result, ensure};
#[cfg(test)]
use half::bf16 as Float16E8M7;
use half::slice::HalfBitsSliceExt;

pub(super) fn round(value: f32) -> f32 {
    let bits = value.to_bits();
    let nearest = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    let rounded = if value.is_nan() {
        bits | 0x0040_0000
    } else {
        nearest
    };
    f32::from_bits(rounded & 0xffff_0000)
}

#[cfg(test)]
fn inverse_norm(input: &[f32]) -> f32 {
    let mut lanes = [0f32; 128];
    for row in input.as_chunks::<128>().0 {
        for (sum, value) in lanes.iter_mut().zip(row) {
            *sum += value * value;
        }
    }
    for warp in lanes.as_chunks_mut::<32>().0 {
        for width in [16, 8, 4, 2, 1] {
            for index in 0..width {
                warp[index] += warp[index + width];
            }
        }
    }
    let total = (lanes[0] + lanes[32]) + (lanes[64] + lanes[96]);
    (total / input.len() as f32 + 1e-20).sqrt().recip()
}

#[cfg(test)]
pub(super) fn normalize(input: &mut [f32], weight: &[f32]) {
    assert_eq!(input.len(), weight.len());
    let scale = inverse_norm(input);
    for (value, gain) in input.iter_mut().zip(weight) {
        *value = round(*value * scale * gain);
    }
}

pub(super) fn vector(store: &mut Store, path: &str, length: usize) -> Result<Vec<f32>> {
    let data = store.weight_page(&format!("deepseek/{path}"), 0)?;
    ensure!(data.len() == length * 2, "invalid vector {path}");
    Ok(decode(data))
}

use crate::rwkernel::{set_attention_matrices, set_reduction_order};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ForwardStage {
    Prefill {
        layers: usize,
        extent: usize,
        capture: bool,
    },
    Decode {
        extent: usize,
        capture: bool,
        greedy: bool,
    },
    Output {
        sharded: bool,
        scored: usize,
        greedy: bool,
    },
}

impl ForwardStage {
    fn graph_key(
        self,
        batch: usize,
        execution: HistoryExecution,
    ) -> (usize, Self, HistoryExecution) {
        (
            batch,
            self,
            if matches!(self, Self::Output { .. }) {
                HistoryExecution::Heads
            } else {
                execution
            },
        )
    }

    fn sequence(
        batch: usize,
        scored: usize,
        extent: usize,
        capture: bool,
        greedy: bool,
        layers: usize,
        sharded: bool,
    ) -> impl Iterator<Item = Self> + Clone {
        let stage = if scored == batch {
            Self::Decode {
                extent,
                capture,
                greedy,
            }
        } else {
            Self::Prefill {
                extent,
                capture,
                layers,
            }
        };
        std::iter::once(stage).chain((0 < scored && scored < batch).then_some(Self::Output {
            scored,
            greedy,
            sharded,
        }))
    }
}

// For a strict partial replay, depth counts the final layer whose window
// keys are visible to a later chunk. No row in this chunk needs its output:
// otherwise the next layer would also have a live key. Keep all source
// layers and full-depth graphs (which may also feed the vocabulary) intact.
fn window_only_tail(layers: usize, sharded: bool, execution: HistoryExecution) -> bool {
    sharded
        && execution == HistoryExecution::Replicated
        && layers > super::LAST_SOURCE + 1
        && layers < LAYERS
        && super::mixing::fused_input(2 * (layers - 1))
}

struct ForwardGraph {
    executable: Graph,
    #[cfg(feature = "inference-profile")]
    timeline: crate::inference_profile::Timeline,
}

pub struct Decoder {
    reduction: super::ReductionOrder,
    graphs: std::collections::BTreeMap<(usize, ForwardStage, HistoryExecution), ForwardGraph>,
    draft: Option<DSpark>,
    workspace: [usize; 2],
    projections: Projections,
    vocabulary: Option<ParallelVocabulary>,
    attention: Attention,
    memory: Engram,
    engram_inputs: DeviceBuffer<u16>,
    sampling: Option<DeviceSampling>,
    tokens: DeviceBuffer<u32>,
    gates: Vec<DeviceBuffer>,
    streams: Streams,
    #[cfg(feature = "parallel-residual")]
    shards: super::mixing::Shards,
    experts: Experts,
}

impl Decoder {
    fn primary_vocabulary_rows(&self) -> usize {
        if self.vocabulary.is_some() {
            super::vocabulary::ROWS
        } else {
            VOCABULARY
        }
    }

    pub(in crate::nn::modules::transformer) fn with_context(
        store: &mut Store,
        context: usize,
        strategy: &super::super::strategy::Strategy,
    ) -> Result<Self> {
        ensure!(
            context <= super::index::CONTEXT_TOKENS,
            "DeepSeek context exceeds the indexed attention limit"
        );
        let indexed = context > CONTEXT;
        let memory = Engram::load(store)?;
        let experts = Experts::load(store, None, &strategy.devices, strategy.projection_minimum)?;
        let mut projections = Projections::load(store, experts.primary(), experts.plan.clone())?;
        if indexed {
            projections.open_indexer(store, experts.primary())?;
        }
        let vocabulary = super::parallel_vocabulary(store)?
            .then(|| ParallelVocabulary::new(&experts.devices(), projections.vocabulary_weight()))
            .transpose()?;
        let mut gates = Vec::new();
        for layer in engram::LAYERS {
            let root = format!("layers/{layer}/engram/gate");
            let query = memory.weights.values(store, &format!("{root}/query"))?;
            let key = memory.weights.values(store, &format!("{root}/key"))?;
            let mut gate = DeviceBuffer::new(4 * WIDTH)?;
            ensure!(
                query.len() == 4 * WIDTH && key.len() == query.len(),
                "engram gate shape"
            );
            gate.upload(
                0,
                &query
                    .iter()
                    .zip(key)
                    .map(|(left, right)| left * right)
                    .collect::<Vec<_>>(),
            )?;
            gates.push(gate);
        }
        let reduction = super::graph_setting(store, super::reduction_order, |plan, order| {
            plan.put_text(
                "/execution/graphs/reductions/float32/e8m23/order",
                order.name(),
            )?;
            Ok(order)
        })?;
        Ok(Self {
            reduction,
            draft: DSpark::open(store, experts.primary(), experts.plan.clone())?,
            graphs: std::collections::BTreeMap::new(),
            workspace: [0; 2],
            projections,
            vocabulary,
            attention: Attention::new(store, experts.devices(), context.max(CONTEXT))?,
            streams: Streams::load(store)?,
            #[cfg(feature = "parallel-residual")]
            shards: Default::default(),
            memory,
            engram_inputs: DeviceBuffer::mapped(6144 * engram::LAYERS.len())?,
            sampling: None,
            tokens: DeviceBuffer::mapped(1)?,
            gates,
            experts,
        })
    }

    fn packed_engram(&self, batch: usize) -> Result<bool> {
        Ok(cfg!(feature = "prefill-cublas")
            && batch >= 1024
            && crate::storage::cuda_memory::compute_capability(self.experts.primary())? == 80)
    }

    fn record_layers(
        &mut self,
        recording: &Recording,
        work: &mut Workspace,
        batch: usize,
        layers: usize,
        capture: bool,
        #[cfg(feature = "parallel-residual")] sharded: bool,
    ) -> Result<()> {
        #[cfg(feature = "prefill-cublas")]
        {
            self.streams.ordered_rms = matches!(self.reduction, super::ReductionOrder::Ordered)
                && crate::storage::cuda_memory::compute_capability(self.experts.primary())? == 80;
        }
        #[cfg(feature = "parallel-residual")]
        if sharded {
            self.shards.reserve(
                &self.experts.devices(),
                &self.projections,
                &self.streams,
                batch / 8,
            )?;
        }
        self.attention.expand_positions(batch)?;
        let elements = batch * 6144;
        for layer in 0..layers {
            if let Ok(index) = engram::LAYERS.binary_search(&layer) {
                measure!("engram");
                #[cfg(feature = "parallel-residual")]
                if sharded {
                    self.shards.inject(
                        recording,
                        batch / 8,
                        &self.projections,
                        index,
                        self.engram_inputs
                            .address
                            .wrapping_add(index * elements)
                            .cast(),
                        &self.gates[index],
                    )?;
                }
                #[cfg(not(feature = "parallel-residual"))]
                let sharded = false;
                if !sharded {
                    if self.packed_engram(batch)? {
                        #[cfg(feature = "prefill-cublas")]
                        {
                            let mut last = recording.last();
                            check(unsafe {
                                super::prefill::append_mapped_engram(
                                    recording.graph,
                                    &mut last,
                                    self.engram_inputs.address.add(index * elements).cast(),
                                    work.output.address.cast(),
                                    elements.try_into()?,
                                    elements.try_into()?,
                                    0,
                                )
                            })?;
                            recording.resume(last);
                        }
                    } else {
                        check(unsafe {
                            crate::rwkernel::quantize_engram(
                                self.engram_inputs.address.add(index * elements),
                                work.output.address,
                                elements.try_into()?,
                            )
                        })?;
                    }
                    self.projections.project_batch(
                        recording,
                        "engram",
                        &format!("layers/{layer}/engram/wkv"),
                        &work.output,
                        &mut work.input,
                        elements,
                    )?;
                    self.streams.inject(&work.input, &self.gates[index])?;
                }
                #[cfg(feature = "inference-profile")]
                recording.mark("gpu_engram")?;
            }
            if capture && layer >= DSpark::CAPTURE_START {
                self.draft.as_mut().unwrap().capture(
                    recording,
                    &self.streams.hidden,
                    &self.attention.rotations,
                    batch,
                    layer - DSpark::CAPTURE_START,
                )?;
            }
            for (branch, name) in ["attn", "ffn"].into_iter().enumerate() {
                let stage = layer * 2 + branch;
                #[cfg(feature = "parallel-residual")]
                if sharded {
                    if branch == 0
                        && layer + 1 == layers
                        && window_only_tail(layers, sharded, self.attention.parallel.execution)
                    {
                        self.shards.queries(
                            recording,
                            batch / 8,
                            &self.projections,
                            layer,
                            &self.attention,
                            true,
                        )?;
                        self.attention.store_window(
                            recording,
                            work,
                            &self.projections,
                            layer,
                            batch,
                        )?;
                        #[cfg(feature = "inference-profile")]
                        recording.mark("gpu_replay_window")?;
                        return Ok(());
                    }
                    let mixing =
                        self.shards
                            .prepare(recording, &self.streams, stage, &work.input)?;
                    let owners = self.shards.destinations(batch / 8, branch == 0);
                    if branch == 0 {
                        let keys_ready = self.shards.queries(
                            recording,
                            batch / 8,
                            &self.projections,
                            layer,
                            &self.attention,
                            false,
                        )?;
                        self.projections.prefill.residual.set(Some(owners));
                        let result = self.attention.forward(
                            recording,
                            work,
                            &self.projections,
                            layer,
                            batch,
                            Some(super::attention::ShardedQueries {
                                owners: &self.shards,
                                keys_ready,
                            }),
                        );
                        self.projections.prefill.residual.set(None);
                        result?;
                    } else {
                        self.experts.residual = Some(owners);
                        let result = self.experts.append(recording, layer, batch).map(|_| ());
                        self.experts.residual = None;
                        result?;
                    }
                    recording.join(&[mixing, recording.last()])?;
                    self.shards
                        .expand(recording, &self.streams, stage, layers, &work.input)?;
                    #[cfg(feature = "inference-profile")]
                    recording.mark(if branch == 0 {
                        "gpu_attention_block"
                    } else {
                        "gpu_feed_forward_block"
                    })?;
                    continue;
                }
                let collapsed = {
                    measure!("mix_input");
                    let input = if branch == 0 {
                        &mut work.input
                    } else {
                        &mut self.experts.input
                    };
                    self.streams.prepare_input(recording, input, stage)?
                };
                let normalized = recording.last();
                recording.resume(collapsed);
                self.streams.mix(
                    recording,
                    &self.projections,
                    stage,
                    &format!("layers/{layer}/hc_{name}_fn"),
                )?;
                let coefficients = recording.last();
                recording.resume(normalized);
                let (update, next) = if branch == 0 {
                    let output = self.attention.forward(
                        recording,
                        work,
                        &self.projections,
                        layer,
                        batch,
                        #[cfg(feature = "parallel-residual")]
                        None,
                    )?;
                    (output, Some(&mut self.experts.input))
                } else {
                    measure!("experts");
                    let output = self.experts.append(recording, layer, batch)?;
                    (
                        output,
                        super::mixing::fused_input(stage + 1).then_some(&mut work.input),
                    )
                };
                recording.join(&[coefficients, recording.last()])?;
                self.streams.expand(update, next)?;
                #[cfg(feature = "inference-profile")]
                recording.mark(if branch == 0 {
                    "gpu_attention_block"
                } else {
                    "gpu_feed_forward_block"
                })?;
            }
        }
        if layers == super::LAST_SOURCE {
            self.streams
                .prepare_input(recording, &mut work.input, 2 * layers)?;
            self.attention
                .store_replay_source(recording, work, &self.projections, batch)?;
            #[cfg(feature = "inference-profile")]
            recording.mark("gpu_replay_source")?;
        }
        Ok(())
    }

    fn record_output(
        &mut self,
        recording: &Recording,
        work: &mut Workspace,
        scored: usize,
        greedy: bool,
        sharded: bool,
    ) -> Result<()> {
        measure!("head");
        #[cfg(feature = "parallel-residual")]
        if sharded {
            self.shards
                .prepare_output(recording, &self.streams, &work.input)?;
        }
        if !sharded {
            self.streams
                .prepare_input(recording, &mut work.input, 2 * LAYERS)?;
        }
        if let Some(vocabulary) = &self.vocabulary {
            return vocabulary.project(
                recording,
                self.projections.vocabulary_weight(),
                &work.input,
                &mut work.output,
                scored,
                if greedy {
                    VocabularyOutput::Greedy(&mut self.tokens)
                } else {
                    VocabularyOutput::Sampling
                },
            );
        }
        let output = &mut work.output;
        self.projections
            .project("head", &work.input, output, scored * WIDTH)?;
        if greedy {
            check(unsafe {
                select_greedy_tokens(
                    output.address,
                    self.tokens.address,
                    scored.try_into()?,
                    VOCABULARY as i32,
                )
            })?;
        }
        Ok(())
    }
}

// Local index scoring assigns one contiguous shard to each GPU. Reorder
// only descriptors of unscored blocks, leaving tokens and KV in place.
// If any rank would cross a shard boundary, preserve the original order.
#[cfg(feature = "parallel-residual")]
fn group_private_keys<T>(blocks: &mut [T], placement: impl Fn(&T) -> Option<(usize, usize)>) {
    let mut sizes = [0; 8];
    for block in blocks.iter() {
        let Some((owner, rows)) = placement(block) else {
            return;
        };
        sizes[owner] += rows;
    }
    if sizes == [1024; 8] || sizes == [2048; 8] {
        blocks.sort_unstable_by_key(|block| placement(block).unwrap().0);
    }
}

impl TransformerDecoder for Decoder {
    fn prefill_boundary(&self, tokens: usize) -> usize {
        self.attention.parallel.history.replay_start(Some(tokens))
    }

    fn plan(&self) -> Plan {
        Plan {
            context: self.attention.context,
            reversible_cache: true,
            vocabulary: VOCABULARY,
            stops: vec![1],
            layout: if self.attention.indexer.is_some() {
                Layout::indexed_on(self.attention.parallel.history.devices)
            } else {
                Layout {
                    layers: LAYERS + SOURCES.len(),
                    restoration: Restoration::Checkpoint {
                        resident_rows: CONTEXT,
                        paired_width: super::attention::PAIRED_WIDTH,
                    },
                    ..Layout::DEEPSEEK_INDEXED
                }
            },
            template: Template::DeepSeekV41,
            maximum: self.primary_vocabulary_rows().max(5 * WIDTH),
        }
    }

    fn propose(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        requests: &mut [super::super::DraftRequest<'_>],
    ) -> Result<()> {
        self.draft.as_mut().unwrap().propose(
            store,
            weights,
            &self.projections,
            self.vocabulary.as_ref(),
            &self.attention.rotations,
            requests,
        )
    }

    fn forward<'a>(
        &'a mut self,
        store: &mut Store,
        weights: &Weights,
        work: &'a mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Logits<'a>> {
        let batch: usize = blocks.iter().map(|block| block.tokens.len()).sum();
        // Invalidate executable graphs before growing any expert or
        // attention storage. Their kernel nodes hold raw allocation addresses.
        if batch * WIDTH > self.experts.input.size {
            crate::storage::cuda_memory::synchronize()?;
            self.graphs.clear();
        }
        self.experts.reserve(batch)?;
        #[cfg(feature = "parallel-residual")]
        if matches!(batch, 8192 | 16384)
            && blocks.len() >= 8
            && std::env::var("DEEPX_INFER_STAGE_INDEX").as_deref() != Ok("1")
            && std::env::var("DEEPX_INFER_LOCAL_INDEX").as_deref() == Ok("1")
        {
            group_private_keys(blocks, |block| {
                block.transient_prompt?;
                if block.score_from != block.tokens.len()
                    || block.configuration.speculative_tokens != 0
                {
                    return None;
                }
                Some((block.session.private_index_rank()?, block.tokens.len()))
            });
        }
        let scored = self.streams.begin(store, weights, blocks)?;
        let greedy = scored > 0 && greedy_batch(blocks);
        let capture = self.draft.is_some() && blocks.iter().any(DSpark::captures);
        #[cfg(feature = "parallel-residual")]
        let sharded = matches!(batch, 4096 | 8192 | 16384)
            && !capture
            && scored != batch
            && matches!(self.reduction, super::ReductionOrder::Ordered)
            && self.experts.can_shard(batch)
            && {
                let (min, narrow) = self.projections.plan.kernel(WIDTH / 8, 8192, 1, batch);
                min > 0
                    && narrow == 0
                    && matches!(self.projections.plan.kernel(4096, 1280, 1, batch), (1.., 0))
            };
        #[cfg(not(feature = "parallel-residual"))]
        let sharded = false;
        let primary_rows = if sharded {
            crate::inference::configuration::ACTIVE_LIMIT
        } else {
            batch
        };
        if primary_rows * 4 * WIDTH > self.streams.hidden.size {
            crate::storage::cuda_memory::synchronize()?;
            self.graphs.clear();
            self.streams.reserve_primary(primary_rows)?;
        }
        let (resized, layers) = self.attention.prepare(blocks, sharded)?;
        if resized {
            self.graphs.clear();
        }
        // Sharded Engram projections use each rank's own buffer. The root
        // only needs the collapsed rows and the vocabulary workspace.
        let extent = batch * WIDTH * if sharded { 1 } else { 5 };
        if scored > self.tokens.size {
            self.graphs
                .retain(|(_, stage, _), _| matches!(stage, ForwardStage::Prefill { .. }));
            self.tokens = DeviceBuffer::mapped(scored)?;
            if let Some(vocabulary) = &mut self.vocabulary {
                vocabulary.reserve(scored)?;
            }
        }
        let rows = if greedy {
            self.primary_vocabulary_rows()
        } else {
            if scored != 0 && self.sampling.is_none() {
                self.sampling = Some(DeviceSampling::new(VOCABULARY)?);
            }
            VOCABULARY
        };
        work.reserve(extent, extent.max(scored * rows))?;
        let elements = batch * 6144;
        let length = elements * engram::LAYERS.len();
        if self.engram_inputs.size < length {
            self.graphs.clear();
            self.engram_inputs = DeviceBuffer::mapped(length)?;
        }
        {
            let _packed = self.packed_engram(batch)?;
            measure!(
                "engram_input",
                if _packed {
                    length + length / 32
                } else {
                    length * size_of::<u16>()
                }
            );
            let inputs = self.engram_inputs.host_mut(length)?;
            let mut rows = Vec::with_capacity(batch);
            for block in blocks.iter() {
                let mut history = engram::History::new(&self.memory.mapping);
                for distance in (1..=3).rev() {
                    history.advance(&self.memory.mapping, block.session.previous(distance, 2))?;
                }
                for &token in block.tokens {
                    rows.push(history.advance(&self.memory.mapping, token)?);
                }
            }
            for (index, embedding) in self.memory.embeddings.iter().enumerate() {
                #[cfg(feature = "prefill-cublas")]
                if _packed {
                    let bytes: &mut [u8] = bytemuck::cast_slice_mut(
                        &mut inputs[index * elements..(index + 1) * elements],
                    );
                    embedding.gather_codes(
                        store,
                        rows.iter().flat_map(|token| token[index].iter().copied()),
                        &mut bytes[..elements + elements / 32],
                    )?;
                    continue;
                }
                embedding.gather_into(
                    store,
                    rows.iter().flat_map(|token| token[index].iter().copied()),
                    inputs[index * elements..(index + 1) * elements].reinterpret_cast_mut(),
                )?;
            }
        }
        let workspace = [work.input.address as usize, work.output.address as usize];
        if self.workspace != workspace {
            self.graphs.clear();
            self.workspace = workspace;
        }

        if capture
            && self
                .draft
                .as_mut()
                .unwrap()
                .history
                .prepare(blocks, batch)?
        {
            self.graphs.clear();
        }
        let stages = ForwardStage::sequence(
            batch,
            scored,
            self.attention.extent,
            capture,
            greedy,
            layers,
            sharded,
        );
        let execution = self.attention.parallel.execution;
        let keys = stages.map(|stage| stage.graph_key(batch, execution));
        for key @ (_, stage, _) in keys.clone() {
            if self.graphs.contains_key(&key) {
                continue;
            }
            // Variable-length generations can create dozens of distinct
            // decode graphs as the active set shrinks. Under pressure,
            // retire stale shapes on a cache miss before instantiation.
            if matches!(stage, ForwardStage::Decode { .. })
                && self
                    .graphs
                    .keys()
                    .any(|(_, s, _)| matches!(s, ForwardStage::Decode { .. }))
                && crate::storage::cuda_memory::available_bytes()? < 1024 * 1024 * 1024
            {
                crate::storage::cuda_memory::synchronize()?;
                self.graphs
                    .retain(|(_, s, _), _| !matches!(s, ForwardStage::Decode { .. }));
            }
            measure!("graph_definition");
            #[cfg(feature = "inference-profile")]
            let mut timeline = None;
            let executable = Graph::define(|recording| {
                #[cfg(feature = "inference-profile")]
                recording.start_profile()?;
                unsafe {
                    set_reduction_order(
                        matches!(self.reduction, super::ReductionOrder::Ordered).into(),
                    )
                };
                if !matches!(stage, ForwardStage::Output { .. }) {
                    measure!("layer_definition");
                    let (index, history) = self.attention.parallel.history.matrices(batch);
                    check(unsafe { set_attention_matrices(index.into(), history.into()) })?;
                    self.experts.decoding = scored == batch;
                    self.record_layers(
                        recording,
                        work,
                        batch,
                        layers,
                        capture,
                        #[cfg(feature = "parallel-residual")]
                        sharded,
                    )?;
                }
                if !matches!(stage, ForwardStage::Prefill { .. }) {
                    self.record_output(recording, work, scored, greedy, sharded)?;
                    #[cfg(feature = "inference-profile")]
                    recording.mark("gpu_output_head")?;
                }
                #[cfg(feature = "inference-profile")]
                {
                    timeline = recording.timeline.take();
                }
                Ok(())
            })?;
            self.graphs.insert(
                key,
                ForwardGraph {
                    executable,
                    #[cfg(feature = "inference-profile")]
                    timeline: timeline.unwrap(),
                },
            );
        }
        {
            measure!("graph_execution");
            for key in keys.clone() {
                self.graphs[&key].executable.launch()?;
            }
            let scheduled = layers - usize::from(window_only_tail(layers, sharded, execution));
            self.experts.verify_schedule(0..scheduled, batch)?;
            self.experts.observe(store, scored, batch)?;
        }
        #[cfg(feature = "inference-profile")]
        for key in keys {
            self.graphs[&key].timeline.collect()?;
        }
        for block in blocks {
            block.session.advance_device(block.tokens);
        }
        if scored == 0 {
            return Ok(Logits::Owned(Vec::new()));
        }
        if greedy {
            measure!("logits_output", scored * size_of::<u32>());
            return Ok(Logits::Selected(self.tokens.host_mut(scored)?));
        }
        Ok(Logits::Device(
            self.sampling.as_mut().unwrap(),
            &mut work.output,
            scored,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "parallel-residual")]
    #[test]
    fn index_groups_require_complete_unscored_shards() {
        for total in [8192, 16384] {
            for count in [8, 16, 32, 64] {
                let mut ids: Vec<_> = (0..count).rev().collect();
                let original = ids.clone();
                let placement = |i: &usize| Some((i % 8, total / count));
                group_private_keys(&mut ids[..count - 1], placement);
                assert_eq!(ids, original);
                group_private_keys(&mut ids, |i| if *i == 0 { None } else { placement(i) });
                assert_eq!(ids, original);
                group_private_keys(&mut ids, placement);
                for (rank, group) in ids.chunks_exact(count / 8).enumerate() {
                    assert!(group.iter().all(|i| i % 8 == rank));
                }
                ids.sort_unstable();
                assert!(ids.into_iter().eq(0..count));
            }
        }
    }

    #[test]
    fn window_only_tail_requires_partial_replicated_prefill() {
        use HistoryExecution::{Heads, Primary, Replicated, Rows};
        for depth in super::super::LAST_SOURCE..=LAYERS {
            assert!(!window_only_tail(depth, false, Replicated));
            for execution in [Heads, Primary, Rows] {
                assert!(!window_only_tail(depth, true, execution));
            }
            assert_eq!(
                window_only_tail(depth, true, Replicated),
                depth > super::super::LAST_SOURCE + 1 && depth < LAYERS
            );
        }
    }

    #[test]
    fn score_graph_distinguishes_residual_owners() {
        let output = |sharded| {
            ForwardStage::sequence(8192, 64, 512, false, false, LAYERS, sharded)
                .nth(1)
                .unwrap()
                .graph_key(8192, HistoryExecution::Replicated)
        };
        assert_ne!(output(true), output(false));
    }

    #[test]
    fn mixed_prefill_reuses_layers_across_score_counts() {
        let stages =
            |scored, greedy| ForwardStage::sequence(256, scored, 512, false, greedy, LAYERS, false);
        let layers = stages(0, false).next().unwrap();
        assert!(matches!(layers, ForwardStage::Prefill { .. }));
        let graph_count = |stage: ForwardStage| {
            use HistoryExecution::{Heads, Primary, Replicated, Rows};
            std::collections::BTreeSet::from(
                [Heads, Primary, Replicated, Rows].map(|mode| stage.graph_key(256, mode)),
            )
            .len()
        };
        assert_eq!(graph_count(layers), 4);
        assert_eq!(graph_count(stages(256, false).next().unwrap()), 4);
        assert_eq!(graph_count(stages(2, false).nth(1).unwrap()), 1);
        assert_eq!(stages(0, false).count(), 1);
        let prefix =
            ForwardStage::sequence(256, 0, 512, false, false, super::super::LAST_SOURCE, false);
        assert!(prefix.clone().next() != Some(layers));
        assert_eq!(prefix.count(), 1);
        for greedy in [false, true] {
            for scored in [1, 2, 3, 4, 7, 32] {
                assert!(stages(scored, greedy).eq([
                    layers,
                    ForwardStage::Output {
                        scored,
                        greedy,
                        sharded: false
                    }
                ]));
            }
            assert!(stages(256, greedy).eq([ForwardStage::Decode {
                extent: 512,
                capture: false,
                greedy
            }]));
        }
        assert!(
            ForwardStage::sequence(256, 0, 1024, false, false, LAYERS, false).next()
                != Some(layers)
        );
        assert!(
            ForwardStage::sequence(256, 0, 512, true, false, LAYERS, false).next() != Some(layers)
        );
    }

    #[test]
    fn greedy_graph_preserves_score_order_and_rejects_nonfinite_rows() -> Result<()> {
        let batch = 32;
        let mut scores = vec![-1.0f32; batch * VOCABULARY];
        let mut input = DeviceBuffer::new(scores.len())?;
        let mut tokens = DeviceBuffer::mapped(batch)?;
        let graph = Graph::define(|_| {
            check(unsafe {
                select_greedy_tokens(
                    input.address,
                    tokens.address,
                    batch as i32,
                    VOCABULARY as i32,
                )
            })
        })?;
        for turn in 0..3 {
            for (index, row) in scores
                .as_chunks_mut::<VOCABULARY>()
                .0
                .iter_mut()
                .enumerate()
            {
                row.fill(-1.0);
                let column = (index * 13171 + turn * 257) % VOCABULARY;
                row[column] = 0.0;
                row[VOCABULARY - 1] = 0.0;
                match index {
                    0 => row.fill(-1.0),
                    1 => row.fill(-0.0),
                    2 => row[0] = -0.0,
                    3 => row[column] = f32::NAN,
                    4 => row[0] = f32::NEG_INFINITY,
                    5 => row[VOCABULARY - 1] = f32::INFINITY,
                    6 => row[VOCABULARY - 1] = f32::MAX,
                    7 => row[VOCABULARY - 1] = f32::from_bits(1),
                    _ => row[0] = -0.0,
                }
            }
            input.upload(0, &scores)?;
            graph.launch()?;
            for (row, &selected) in scores
                .as_chunks::<VOCABULARY>()
                .0
                .iter()
                .zip(tokens.host_mut(batch)?.iter())
            {
                let expected = if row.iter().all(|score| score.is_finite()) {
                    (0..VOCABULARY)
                        .min_by(|&left, &right| {
                            row[right].total_cmp(&row[left]).then(left.cmp(&right))
                        })
                        .unwrap()
                } else {
                    VOCABULARY
                };
                assert_eq!(selected as usize, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn rounding_matches_float16_e8m7_at_every_boundary() {
        for upper in 0..=u16::MAX {
            for lower in [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                let value = f32::from_bits((u32::from(upper) << 16) | lower);
                assert_eq!(
                    round(value).to_bits(),
                    Float16E8M7::from_f32(value).to_f32().to_bits()
                );
            }
        }
    }
}
