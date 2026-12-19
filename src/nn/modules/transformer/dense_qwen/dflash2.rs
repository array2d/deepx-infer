use super::{
    Attention, BTreeMap, Buffers, DeviceBuffer, Linear, Parameters as Target, RMSNorm, Source,
    Store, TokenBlock, TransformerDecoderLayer, Weights, check, matrix, prepare_heads,
    silu_multiply,
};
use crate::{
    nn::modules::{
        activation::DeviceHistory,
        transformer::{DraftHistory, DraftRequest},
    },
    storage::{DeviceMapping, session::PAGE_ROWS},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::ptr::null_mut;

const BLOCK: usize = 8;
const WINDOW: usize = 2048;
const ROWS: usize = WINDOW + PAGE_ROWS;
const HIDDEN: usize = 4096;
const RANK: usize = 256;
const VOCABULARY: usize = 151936;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Parameters {
    pub(super) layers: [usize; 5],
    mask: u32,
}

impl Parameters {
    pub(super) fn validate(&self, source: &Source<'_>, target: &Target) -> Result<()> {
        ensure!(
            target.hidden_layers == 36
                && target.hidden_size == HIDDEN
                && target.intermediate_size == 12288
                && target.attention_heads == 32
                && target.key_value_heads == 8
                && target.head_width() == 128
                && target.vocabulary_size == VOCABULARY
                && matches!(target.attention, Attention::HeadNormalization)
                && self.layers == [2, 10, 18, 26, 34]
                && self.mask == 151669,
            "expected Qwen3-8B DFlash2"
        );
        source.require("draft.fc.weight", self.layers.len() * HIDDEN, HIDDEN)?;
        source.require("draft.hidden_norm.weight", HIDDEN, 1)?;
        source.require("draft.norm.weight", HIDDEN, 1)?;
        source.require(
            "draft.candidate_selector.hidden_projection.weight",
            HIDDEN,
            RANK,
        )?;
        for role in ["predecessor", "successor"] {
            source.require(
                &format!("draft.candidate_selector.{role}_codebook"),
                RANK,
                VOCABULARY,
            )?;
        }
        for index in 0..self.layers.len() {
            let prefix = format!("draft.layers.{index}");
            target.validate_layer(source, &prefix)?;
            for name in ["attention_conv", "mlp_conv"] {
                source.require(&format!("{prefix}.{name}.base_kernel"), HIDDEN, 4)?;
                source.require(
                    &format!("{prefix}.{name}.kernel_projection.weight"),
                    HIDDEN,
                    1024,
                )?;
            }
        }
        Ok(())
    }
}

fn draft_history(start: usize, layers: usize, target_pages: usize) -> Result<DraftHistory> {
    let pages = (0..(target_pages + 1).min(ROWS / PAGE_ROWS))
        .map(|_| DeviceMapping::allocate(layers * PAGE_ROWS * 2048))
        .collect::<Result<_>>()?;
    Ok(DraftHistory {
        pages: DeviceHistory::new(pages, layers, 2048)?,
        ready_at: start,
    })
}

fn record(history: &DraftHistory, position: usize) -> [u64; 3] {
    [history.pages.table(), (position % ROWS) as u64, 0]
}

unsafe extern "C" {
    fn draft_convolution(
        source: *const f32,
        projection: *const f32,
        weight: *const f32,
        result: *mut f32,
        side: i32,
    ) -> i32;
    fn attend_draft(query: *const f32, records: *const u64, output: *mut f32, layer: i32) -> i32;
}

struct Convolution {
    kernel: DeviceBuffer,
    projection: Linear,
}

impl Convolution {
    fn apply(
        &self,
        source: &DeviceBuffer,
        delta: &DeviceBuffer,
        output: &mut DeviceBuffer,
        side: i32,
    ) -> Result<()> {
        check(unsafe {
            draft_convolution(
                source.address,
                delta.address,
                self.kernel.address,
                output.address,
                side,
            )
        })
    }

    fn prepare(
        &self,
        buffers: &Buffers,
        delta: &mut DeviceBuffer,
        input: &mut DeviceBuffer,
    ) -> Result<()> {
        self.projection
            .forward_device(&buffers.state.normalized, delta, BLOCK, null_mut())?;
        self.apply(&buffers.state.normalized, delta, input, 0)
    }
}

struct Layer {
    decoder: TransformerDecoderLayer,
    attention: Convolution,
    feed_forward: Convolution,
}

impl Layer {
    fn cache(
        &self,
        buffers: &mut Buffers,
        noise: Option<&DeviceBuffer>,
        index: usize,
    ) -> Result<()> {
        let (source, heads) = match noise {
            Some(input) => (input, 32),
            None => (&buffers.attended, 0),
        };
        let batch = buffers.state.batch;
        self.decoder
            .key
            .forward_device(source, &mut buffers.key, batch, null_mut())?;
        self.decoder
            .value
            .forward_device(source, &mut buffers.value, batch, null_mut())?;
        check(unsafe {
            prepare_heads(
                buffers.query.address.cast(),
                buffers.key.address.cast(),
                buffers.value.address.cast(),
                self.decoder.coefficients.address,
                buffers.rotations.address,
                buffers.state.records.address,
                batch.try_into()?,
                heads,
                8,
                128,
                index.try_into()?,
                256,
                1e-6,
                0,
                0,
                null_mut(),
            )
        })
    }

    fn forward(
        &self,
        index: usize,
        buffers: &mut Buffers,
        records: &DeviceBuffer<u64>,
        delta: &mut DeviceBuffer,
        scratch: &mut DeviceBuffer,
    ) -> Result<()> {
        let decoder = &self.decoder;
        decoder
            .input_normalization
            .forward(&mut buffers.state, index != 0, false, null_mut())?;
        self.attention.prepare(buffers, delta, scratch)?;
        decoder
            .query
            .forward_device(scratch, &mut buffers.query, BLOCK, null_mut())?;
        self.cache(buffers, Some(scratch), index)?;
        check(unsafe {
            attend_draft(
                buffers.query.address.cast(),
                records.address,
                buffers.attended.address,
                index.try_into()?,
            )
        })?;
        decoder
            .output
            .forward_device(&buffers.attended, scratch, BLOCK, null_mut())?;
        self.attention
            .apply(scratch, delta, &mut buffers.state.update, 1)?;
        decoder
            .feed_forward_normalization
            .forward(&mut buffers.state, true, false, null_mut())?;
        self.feed_forward.prepare(buffers, delta, scratch)?;
        decoder
            .gate
            .forward_device(scratch, &mut buffers.gate, BLOCK, null_mut())?;
        decoder
            .up
            .forward_device(scratch, &mut buffers.up, BLOCK, null_mut())?;
        check(unsafe {
            silu_multiply(
                buffers.gate.address.cast(),
                buffers.up.address.cast(),
                (BLOCK * 12288) as i32,
                0,
                null_mut(),
            )
        })?;
        decoder
            .down
            .forward_device(&buffers.gate, scratch, BLOCK, null_mut())?;
        self.feed_forward
            .apply(scratch, delta, &mut buffers.state.update, 1)
    }
}

pub(super) struct Draft {
    projection: Linear,
    hidden_normalization: RMSNorm,
    layers: Vec<Layer>,
    normalization: RMSNorm,
    selector: Linear,
    mask: Vec<f32>,
    buffers: Buffers,
    records: DeviceBuffer<u64>,
    delta: DeviceBuffer,
    scratch: DeviceBuffer,
    logits: DeviceBuffer,
    projected: DeviceBuffer,
}

impl Draft {
    pub(super) fn load(
        store: &mut Store,
        weights: &Weights,
        matrices: &mut BTreeMap<String, Linear>,
        target: &Target,
    ) -> Result<Self> {
        let parameters = target.draft.as_ref().unwrap();
        let mut layers = Vec::new();
        for index in 0..parameters.layers.len() {
            let prefix = format!("draft.layers.{index}");
            let decoder = TransformerDecoderLayer::load(store, weights, matrices, &prefix, target)?;
            let mut convolution = |name: &str| -> Result<Convolution> {
                let values = weights.values(store, &format!("{prefix}.{name}.base_kernel"))?;
                let mut kernel = DeviceBuffer::new(values.len())?;
                kernel.upload(0, &values)?;
                Ok(Convolution {
                    kernel,
                    projection: matrix(matrices, &format!("{prefix}.{name}.kernel_projection"))?,
                })
            };
            layers.push(Layer {
                decoder,
                attention: convolution("attention_conv")?,
                feed_forward: convolution("mlp_conv")?,
            });
        }
        let mut normalization =
            |name: &str| RMSNorm::new(&weights.values(store, name)?, target.normalization_epsilon);
        Ok(Self {
            projection: matrix(matrices, "draft.fc")?,
            hidden_normalization: normalization("draft.hidden_norm.weight")?,
            layers,
            normalization: normalization("draft.norm.weight")?,
            selector: matrix(matrices, "draft.candidate_selector.hidden_projection")?,
            mask: weights.read(
                store,
                "model.embed_tokens.weight",
                parameters.mask as usize,
                1,
            )?,
            buffers: Buffers::new(target, BLOCK)?,
            records: DeviceBuffer::new(3 * BLOCK)?,
            delta: DeviceBuffer::new(BLOCK * 1024)?,
            scratch: DeviceBuffer::new(BLOCK * HIDDEN)?,
            logits: DeviceBuffer::new(BLOCK * VOCABULARY)?,
            projected: DeviceBuffer::new(BLOCK * RANK)?,
        })
    }

    pub(super) fn update<T>(
        &mut self,
        target: &mut Buffers<T>,
        blocks: &mut [TokenBlock<'_>],
        parameters: &Target,
    ) -> Result<()> {
        let batch = target.state.batch;
        if batch > self.buffers.capacity {
            self.buffers = Buffers::new(parameters, batch)?;
        }
        let buffers = &mut self.buffers;
        buffers.state.batch = batch;
        let mut records = Vec::with_capacity(batch * 3);
        for block in blocks {
            let position = block.session.position();
            if block.draft_history.is_none() {
                *block.draft_history = Some(draft_history(
                    position,
                    self.layers.len(),
                    block.session.history.pages.len(),
                )?);
            }
            let history = block.draft_history.as_ref().unwrap();
            for offset in 0..block.tokens.len() {
                records.extend(record(history, position + offset));
            }
        }
        buffers.state.records.upload(0, &records)?;
        self.projection.forward_device(
            target.features.as_ref().unwrap(),
            &mut buffers.state.hidden,
            batch,
            null_mut(),
        )?;
        std::mem::swap(&mut buffers.state.normalized, &mut buffers.attended);
        let result =
            self.hidden_normalization
                .forward(&mut buffers.state, false, false, null_mut());
        std::mem::swap(&mut buffers.state.normalized, &mut buffers.attended);
        result?;
        std::mem::swap(&mut buffers.rotations, &mut target.rotations);
        let cached = self
            .layers
            .iter()
            .enumerate()
            .try_for_each(|(index, layer)| layer.cache(buffers, None, index));
        std::mem::swap(&mut buffers.rotations, &mut target.rotations);
        cached?;
        Ok(())
    }

    pub(super) fn propose(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        target: &Target,
        output: &Linear,
        request: &mut DraftRequest<'_>,
    ) -> Result<usize> {
        let history = request.history;
        let position = request.position;
        let anchor = request.anchor as usize;
        let proposal = &mut *request.candidates;
        let mut embeddings = weights.read(store, "model.embed_tokens.weight", anchor, 1)?;
        let mut rotations = Vec::with_capacity(BLOCK * 128);
        let mut records = Vec::with_capacity(BLOCK * 3);
        for offset in 0..BLOCK {
            if offset > 0 {
                embeddings.extend_from_slice(&self.mask);
            }
            target.rotate(position + offset, &mut rotations);
            records.extend(record(history, position + offset));
        }
        let buffers = &mut self.buffers;
        buffers.state.batch = BLOCK;
        buffers.state.hidden.upload(0, &embeddings)?;
        buffers.state.records.upload(0, &records)?;
        buffers.rotations.upload(0, &rotations)?;
        let first = history.ready_at.max(position.saturating_sub(WINDOW));
        self.records.upload(
            0,
            &[
                history.pages.table(),
                (position + BLOCK - 1) as u64,
                first as u64,
            ]
            .repeat(BLOCK),
        )?;
        for (index, layer) in self.layers.iter().enumerate() {
            layer.forward(
                index,
                buffers,
                &self.records,
                &mut self.delta,
                &mut self.scratch,
            )?;
        }
        self.normalization
            .forward(&mut buffers.state, true, false, null_mut())?;
        self.selector.forward_device(
            &buffers.state.normalized,
            &mut self.projected,
            BLOCK,
            null_mut(),
        )?;
        output.forward_device(
            &buffers.state.normalized,
            &mut self.logits,
            BLOCK,
            null_mut(),
        )?;
        let limit = proposal.len().min(BLOCK - 1);
        let logits = self.logits.download((limit + 1) * VOCABULARY)?;
        let projected = self.projected.download((limit + 1) * RANK)?;
        let mut previous = anchor;
        let mut candidates: Vec<_> = (0..VOCABULARY).collect();
        for ((scores, projection), token) in logits
            .as_chunks::<VOCABULARY>()
            .0
            .iter()
            .zip(projected.as_chunks::<RANK>().0)
            .skip(1)
            .zip(proposal)
        {
            candidates.select_nth_unstable_by(16, |&left, &right| {
                scores[right]
                    .total_cmp(&scores[left])
                    .then(left.cmp(&right))
            });
            let mut context = weights.read(
                store,
                "draft.candidate_selector.predecessor_codebook",
                previous,
                1,
            )?;
            for (value, factor) in context.iter_mut().zip(projection) {
                *value *= factor;
            }
            let mut best = f32::NEG_INFINITY;
            for &candidate in &candidates[..16] {
                let successor = weights.read(
                    store,
                    "draft.candidate_selector.successor_codebook",
                    candidate,
                    1,
                )?;
                let score = scores[candidate]
                    + context
                        .iter()
                        .zip(successor)
                        .map(|(left, right)| left * right)
                        .sum::<f32>();
                if score > best || (score == best && candidate < previous) {
                    best = score;
                    previous = candidate;
                }
            }
            *token = previous as u32;
        }
        Ok(limit)
    }
}
