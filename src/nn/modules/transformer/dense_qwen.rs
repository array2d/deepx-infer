mod dflash2;
use super::{
    DraftRequest, Logits, Plan, TokenBlock, TransformerDecoder, chat::Template, greedy_batch,
};
use crate::{
    inference::DeviceSampling,
    nn::{
        Linear, RMSNorm, Workspace,
        modules::{
            activation::{Activation, attention_kernel},
            normalization::Residual,
        },
    },
    storage::{
        Store,
        cuda_graph::{Graph, Stream},
        cuda_memory::{DeviceBuffer, check},
        session::{Layout, Restoration},
    },
    weight::{Source, Weights},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Attention {
    Bias,
    HeadNormalization,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    draft: Option<dflash2::Parameters>,
    attention: Attention,
    hidden_size: usize,
    intermediate_size: usize,
    hidden_layers: usize,
    attention_heads: usize,
    key_value_heads: usize,
    vocabulary_size: usize,
    normalization_epsilon: f32,
    rotation_frequencies: Vec<f64>,
    rotation_scale: f32,
    tie_word_embeddings: bool,
    pub(crate) maximum_positions: usize,
    end_token: u32,
    beginning_token: u32,
    template: Template,
    pub(crate) system_prompt: String,
    pub(crate) assistant_prefix: String,
}

impl Parameters {
    pub(super) fn load(
        self,
        store: &mut Store,
        weights: &Weights,
    ) -> Result<Box<dyn TransformerDecoder>> {
        Ok(match self.attention {
            Attention::Bias => Box::new(DenseQwen::<f32>::load(store, weights, self)?),
            Attention::HeadNormalization => {
                Box::new(DenseQwen::<half::f16>::load(store, weights, self)?)
            }
        })
    }

    fn rotate(&self, position: usize, rotations: &mut Vec<f32>) {
        for frequency in &self.rotation_frequencies {
            let (sine, cosine) = (position as f64 * frequency).sin_cos();
            rotations.extend([
                sine as f32 * self.rotation_scale,
                cosine as f32 * self.rotation_scale,
            ]);
        }
    }

    fn head_width(&self) -> usize {
        self.rotation_frequencies.len() * 2
    }

    fn query_width(&self) -> usize {
        self.attention_heads * self.head_width()
    }

    fn cache_width(&self) -> usize {
        self.key_value_heads * self.head_width()
    }

    pub fn validate(&self, source: &Source<'_>) -> Result<()> {
        ensure!(
            self.attention_heads > 0
                && self.key_value_heads > 0
                && self.hidden_layers > 0
                && self.hidden_size > 0
                && self.intermediate_size > 0
                && self.vocabulary_size > 0,
            "empty model dimension"
        );
        ensure!(
            self.attention_heads.is_multiple_of(self.key_value_heads),
            "invalid grouped attention dimensions"
        );
        ensure!(
            self.rotation_frequencies.iter().all(|value| *value > 0.0)
                && self.rotation_scale > 0.0
                && self.normalization_epsilon > 0.0,
            "invalid normalization or rotation parameters"
        );

        if let Some(draft) = &self.draft {
            draft.validate(source, self)?;
        }
        attention_kernel::<f32>(self.head_width())?;
        let hidden = self.hidden_size;
        source.require("model.embed_tokens.weight", hidden, self.vocabulary_size)?;
        if !self.tie_word_embeddings {
            source.require("lm_head.weight", hidden, self.vocabulary_size)?;
        }
        source.require("model.norm.weight", hidden, 1)?;
        for index in 0..self.hidden_layers {
            self.validate_layer(source, &format!("model.layers.{index}"))?;
        }
        Ok(())
    }

    fn validate_layer(&self, source: &Source<'_>, prefix: &str) -> Result<()> {
        let hidden = self.hidden_size;
        let intermediate = self.intermediate_size;
        let cache = self.cache_width();
        for normalization in ["input_layernorm", "post_attention_layernorm"] {
            source.require(&format!("{prefix}.{normalization}.weight"), hidden, 1)?;
        }
        for (projection, rows) in [("q", self.query_width()), ("k", cache), ("v", cache)] {
            source.require(
                &format!("{prefix}.self_attn.{projection}_proj.weight"),
                hidden,
                rows,
            )?;
            match (self.attention, projection) {
                (Attention::Bias, _) => source.require(
                    &format!("{prefix}.self_attn.{projection}_proj.bias"),
                    rows,
                    1,
                )?,
                (Attention::HeadNormalization, "v") => (),
                (Attention::HeadNormalization, _) => source.require(
                    &format!("{prefix}.self_attn.{projection}_norm.weight"),
                    self.head_width(),
                    1,
                )?,
            }
        }
        source.require(
            &format!("{prefix}.self_attn.o_proj.weight"),
            self.query_width(),
            hidden,
        )?;
        for projection in ["gate", "up"] {
            source.require(
                &format!("{prefix}.mlp.{projection}_proj.weight"),
                hidden,
                intermediate,
            )?;
        }
        source.require(
            &format!("{prefix}.mlp.down_proj.weight"),
            intermediate,
            hidden,
        )?;

        Ok(())
    }
}

fn matrix(matrices: &mut BTreeMap<String, Linear>, name: &str) -> Result<Linear> {
    let key = format!("{name}.weight");
    matrices
        .remove(&key)
        .with_context(|| format!("missing projection {key}"))
}

impl<T: Activation> TransformerDecoder for DenseQwen<T> {
    fn plan(&self) -> Plan {
        let parameters = &self.parameters;
        Plan {
            context: parameters.maximum_positions,
            reversible_cache: true,
            vocabulary: parameters.vocabulary_size,
            stops: vec![parameters.end_token, parameters.beginning_token],
            layout: Layout {
                layers: parameters.hidden_layers,
                stride: parameters.cache_width() * 2 * size_of::<T>() / size_of::<f32>(),
                restoration: Restoration::CommonPrefix,
            },
            template: parameters.template,
            maximum: parameters
                .vocabulary_size
                .max(parameters.hidden_size)
                .max(parameters.query_width())
                .max(parameters.intermediate_size),
        }
    }

    fn propose(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        requests: &mut [DraftRequest<'_>],
    ) -> Result<()> {
        let draft = self.draft.as_mut().unwrap();
        for request in requests {
            *request.proposed =
                draft.propose(store, weights, &self.parameters, &self.output, request)?;
        }
        Ok(())
    }

    fn forward<'a>(
        &'a mut self,
        _: &mut Store,
        _: &Weights,
        _: &'a mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Logits<'a>> {
        let parameters = &self.parameters;
        let batch = blocks.iter().map(|block| block.tokens.len()).sum::<usize>();
        let resize = batch > self.buffers.capacity;
        if resize {
            self.graphs.clear();
            self.buffers = Buffers::new(parameters, batch)?;
        }
        let buffers = &mut self.buffers;
        buffers.state.batch = batch;
        let greedy = greedy_batch(blocks);
        let mut inputs = Vec::with_capacity(batch);
        let mut rotations = Vec::with_capacity(batch * parameters.head_width());
        let mut records = Vec::with_capacity(batch * 3);
        let tiled = T::HALF != 0
            && parameters.head_width() == 128
            && blocks.iter().any(|block| block.tokens.len() >= 8);
        let mut spans = Vec::new();
        let mut scores = 0;
        for block in blocks.iter_mut() {
            block
                .session
                .history
                .grow(block.session.position() + block.tokens.len())?;
            if tiled {
                let mut start = records.len() / 3;
                for tile in block.tokens.chunks(16) {
                    spans.push([start as i32, tile.len() as i32]);
                    start += tile.len();
                }
            }
            for (index, &token) in block.tokens.iter().enumerate() {
                let source = match block.session.prediction {
                    Some((step, row)) if !resize && step == self.step && index == 0 => -1 - row,
                    _ => token.try_into()?,
                };
                inputs.push(source);
                let position = block.session.position() + index;
                let destination = if index >= block.score_from {
                    scores += 1;
                    (scores - 1) as u64
                } else {
                    u64::MAX
                };
                records.extend([block.session.history.table(), position as u64, destination]);
                parameters.rotate(position, &mut rotations);
            }
            block.session.prediction = (greedy
                && block.tokens.len() == block.score_from + 1
                && block.configuration.speculative_tokens == 0)
                .then(|| (self.step + 1, (scores - 1) as i32));
        }
        self.step += 1;
        buffers.inputs.upload(0, &inputs)?;
        buffers.state.records.upload(0, &records)?;
        buffers.rotations.upload(0, &rotations)?;
        if tiled {
            buffers.spans.upload(0, &spans)?;
        }
        let tiles = spans.len();
        let shape = (batch, tiles, scores, greedy);
        if let std::collections::btree_map::Entry::Vacant(entry) = self.graphs.entry(shape) {
            entry.insert(Graph::capture(|stream| {
                self.embedding.gather(
                    &buffers.inputs,
                    &buffers.selected,
                    &mut buffers.state.hidden,
                    batch,
                    stream,
                )?;
                for (index, layer) in self.layers.iter().enumerate() {
                    layer.forward(buffers, parameters, index, tiles, stream)?;
                }
                self.normalization
                    .forward(&mut buffers.state, true, true, stream)?;
                if scores != 0 {
                    self.output.forward_device(
                        &buffers.state.normalized,
                        &mut buffers.logits,
                        scores,
                        stream,
                    )?;
                    if greedy {
                        check(unsafe {
                            select_greedy_stream(
                                buffers.logits.address,
                                buffers.selected.address,
                                buffers.tokens.address,
                                scores.try_into()?,
                                parameters.vocabulary_size.try_into()?,
                                stream,
                            )
                        })?;
                    }
                }
                Ok(())
            })?);
        }
        self.graphs[&shape].launch()?;
        if let Some(draft) = &mut self.draft
            && blocks
                .iter()
                .any(|block| block.configuration.speculative_tokens > 0)
        {
            draft.update(buffers, blocks, parameters)?;
        }
        for block in blocks {
            block.session.advance_device(block.tokens);
        }
        if scores == 0 {
            return Ok(Logits::Owned(Vec::new()));
        }
        if greedy {
            return Ok(Logits::Greedy(buffers.tokens.host_mut(scores)?));
        }
        if self.sampling.is_none() {
            self.sampling = Some(DeviceSampling::new(parameters.vocabulary_size)?);
        }
        Ok(Logits::Device(
            self.sampling.as_mut().unwrap(),
            &mut buffers.logits,
            scores,
        ))
    }
}

unsafe extern "C" {
    fn select_greedy_stream(
        logits: *const f32,
        selected: *mut u32,
        tokens: *mut u32,
        scored: i32,
        vocabulary: i32,
        stream: Stream,
    ) -> i32;
    fn flash_attention(
        query: *const u16,
        records: *const u64,
        result: *mut u16,
        spans: *const [i32; 2],
        batch: i32,
        groups: i32,
        heads: i32,
        layer: i32,
        tiles: i32,
        stream: Stream,
    ) -> i32;
    fn prepare_heads(
        query: *mut std::ffi::c_void,
        key: *const std::ffi::c_void,
        value: *const std::ffi::c_void,
        weight: *const f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
        heads: i32,
        groups: i32,
        width: i32,
        layer: i32,
        coefficients: i32,
        epsilon: f32,
        bias: i32,
        half_precision: i32,
        stream: Stream,
    ) -> i32;
    fn silu_multiply(
        gate: *mut std::ffi::c_void,
        up: *const std::ffi::c_void,
        columns: i32,
        half_precision: i32,
        stream: Stream,
    ) -> i32;
}

struct Buffers<T = f32> {
    capacity: usize,
    inputs: DeviceBuffer<i32>,
    selected: DeviceBuffer<u32>,
    logits: DeviceBuffer,
    tokens: DeviceBuffer<u32>,
    spans: DeviceBuffer<[i32; 2]>,
    features: Option<DeviceBuffer>,
    state: Residual<T>,
    rotations: DeviceBuffer,
    query: DeviceBuffer<T>,
    key: DeviceBuffer<T>,
    value: DeviceBuffer<T>,
    attended: DeviceBuffer<T>,
    gate: DeviceBuffer<T>,
    up: DeviceBuffer<T>,
}

impl<T> Buffers<T> {
    fn new(parameters: &Parameters, capacity: usize) -> Result<Self> {
        let allocate = |columns| DeviceBuffer::<T>::new(columns * capacity);
        Ok(Self {
            capacity,
            inputs: DeviceBuffer::new(capacity)?,
            selected: DeviceBuffer::new(capacity)?,
            logits: DeviceBuffer::new(capacity * parameters.vocabulary_size)?,
            tokens: DeviceBuffer::mapped(capacity)?,
            spans: DeviceBuffer::new(capacity)?,
            features: parameters
                .draft
                .as_ref()
                .map(|draft| {
                    DeviceBuffer::new(capacity * draft.layers.len() * parameters.hidden_size)
                })
                .transpose()?,
            state: Residual {
                hidden: DeviceBuffer::new(capacity * parameters.hidden_size)?,
                update: DeviceBuffer::new(capacity * parameters.hidden_size)?,
                normalized: allocate(parameters.hidden_size)?,
                records: DeviceBuffer::new(3 * capacity)?,
                batch: capacity,
            },
            rotations: DeviceBuffer::new(capacity * parameters.head_width())?,
            query: allocate(parameters.query_width())?,
            key: allocate(parameters.cache_width())?,
            value: allocate(parameters.cache_width())?,
            attended: allocate(parameters.query_width())?,
            gate: allocate(parameters.intermediate_size)?,
            up: allocate(parameters.intermediate_size)?,
        })
    }
}

struct TransformerDecoderLayer {
    input_normalization: RMSNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    coefficients: DeviceBuffer,
    output: Linear,
    feed_forward_normalization: RMSNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl TransformerDecoderLayer {
    fn load(
        store: &mut Store,
        weights: &Weights,
        matrices: &mut BTreeMap<String, Linear>,
        prefix: &str,
        parameters: &Parameters,
    ) -> Result<Self> {
        let attention = format!("{prefix}.self_attn");
        let names: &[&str] = match parameters.attention {
            Attention::Bias => &["q_proj.bias", "k_proj.bias", "v_proj.bias"],
            Attention::HeadNormalization => &["q_norm.weight", "k_norm.weight"],
        };
        let mut values = Vec::new();
        for name in names {
            values.extend(weights.values(store, &format!("{attention}.{name}"))?);
        }
        let mut coefficients = DeviceBuffer::new(values.len())?;
        coefficients.upload(0, &values)?;
        let mut normalization = |name: &str| {
            RMSNorm::new(
                &weights.values(store, &format!("{prefix}.{name}.weight"))?,
                parameters.normalization_epsilon,
            )
        };
        Ok(Self {
            input_normalization: normalization("input_layernorm")?,
            query: matrix(matrices, &format!("{attention}.q_proj"))?,
            key: matrix(matrices, &format!("{attention}.k_proj"))?,
            value: matrix(matrices, &format!("{attention}.v_proj"))?,
            coefficients,
            output: matrix(matrices, &format!("{attention}.o_proj"))?,
            feed_forward_normalization: normalization("post_attention_layernorm")?,
            gate: matrix(matrices, &format!("{prefix}.mlp.gate_proj"))?,
            up: matrix(matrices, &format!("{prefix}.mlp.up_proj"))?,
            down: matrix(matrices, &format!("{prefix}.mlp.down_proj"))?,
        })
    }

    fn forward<T: Activation>(
        &self,
        buffers: &mut Buffers<T>,
        parameters: &Parameters,
        index: usize,
        tiles: usize,
        stream: Stream,
    ) -> Result<()> {
        let state = &mut buffers.state;
        let batch = state.batch;
        self.input_normalization
            .forward(state, index != 0, false, stream)?;
        if let Some(draft) = &parameters.draft
            && let Some(slot) = draft.layers.iter().position(|&layer| layer == index)
        {
            buffers.features.as_mut().unwrap().capture_columns(
                &state.hidden,
                parameters.hidden_size,
                batch,
                slot,
                draft.layers.len(),
                stream,
            )?;
        }
        self.query
            .forward_device(&state.normalized, &mut buffers.query, batch, stream)?;
        self.key
            .forward_device(&state.normalized, &mut buffers.key, batch, stream)?;
        self.value
            .forward_device(&state.normalized, &mut buffers.value, batch, stream)?;
        let heads = parameters.attention_heads.try_into()?;
        let groups = parameters.key_value_heads.try_into()?;
        let width = parameters.head_width();
        let layer = index.try_into()?;
        check(unsafe {
            prepare_heads(
                buffers.query.address.cast(),
                buffers.key.address.cast(),
                buffers.value.address.cast(),
                self.coefficients.address,
                buffers.rotations.address,
                state.records.address,
                batch.try_into()?,
                heads,
                groups,
                width.try_into()?,
                layer,
                self.coefficients.size.try_into()?,
                parameters.normalization_epsilon,
                matches!(parameters.attention, Attention::Bias).into(),
                T::HALF,
                stream,
            )
        })?;
        check(unsafe {
            if tiles != 0 {
                flash_attention(
                    buffers.query.address.cast(),
                    state.records.address,
                    buffers.attended.address.cast(),
                    buffers.spans.address,
                    batch.try_into()?,
                    groups,
                    heads,
                    layer,
                    tiles.try_into()?,
                    stream,
                )
            } else {
                attention_kernel::<T>(width)?(
                    buffers.query.address.cast(),
                    state.records.address,
                    buffers.attended.address.cast(),
                    heads,
                    groups,
                    layer,
                    batch.try_into()?,
                    stream,
                )
            }
        })?;
        self.output
            .forward_device(&buffers.attended, &mut state.update, batch, stream)?;
        self.feed_forward_normalization
            .forward(state, true, false, stream)?;
        self.gate
            .forward_device(&state.normalized, &mut buffers.gate, batch, stream)?;
        self.up
            .forward_device(&state.normalized, &mut buffers.up, batch, stream)?;
        check(unsafe {
            silu_multiply(
                buffers.gate.address.cast(),
                buffers.up.address.cast(),
                (batch * parameters.intermediate_size).try_into()?,
                T::HALF,
                stream,
            )
        })?;
        self.down
            .forward_device(&buffers.gate, &mut state.update, batch, stream)
    }
}

struct DenseQwen<T> {
    step: u64,
    draft: Option<dflash2::Draft>,
    sampling: Option<DeviceSampling>,
    graphs: BTreeMap<(usize, usize, usize, bool), Graph>,
    buffers: Buffers<T>,
    embedding: Linear,
    parameters: Parameters,
    layers: Vec<TransformerDecoderLayer>,
    normalization: RMSNorm,
    output: Linear,
}

impl<T> DenseQwen<T> {
    pub(super) fn load(
        store: &mut Store,
        weights: &Weights,
        parameters: Parameters,
    ) -> Result<Self> {
        let mut matrices = weights.projection_matrices(store)?;
        let layers = (0..parameters.hidden_layers)
            .map(|index| {
                TransformerDecoderLayer::load(
                    store,
                    weights,
                    &mut matrices,
                    &format!("model.layers.{index}"),
                    &parameters,
                )
            })
            .collect::<Result<_>>()?;
        let normalization = RMSNorm::new(
            &weights.values(store, "model.norm.weight")?,
            parameters.normalization_epsilon,
        )?;
        let embedding = matrix(&mut matrices, "model.embed_tokens")?;
        let output = if parameters.tie_word_embeddings {
            embedding.clone()
        } else {
            matrix(&mut matrices, "lm_head")?
        };
        Ok(Self {
            step: 0,
            sampling: None,
            draft: parameters
                .draft
                .as_ref()
                .map(|_| dflash2::Draft::load(store, weights, &mut matrices, &parameters))
                .transpose()?,
            graphs: BTreeMap::new(),
            buffers: Buffers::new(&parameters, 1)?,
            parameters,
            embedding,
            layers,
            normalization,
            output,
        })
    }
}
