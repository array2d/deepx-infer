mod history;
mod loader;
pub use loader::publish;

use super::super::{DraftRequest, TokenBlock};
use super::{
    attention::{HEAD, LATENT, normalize_projection, rotate_heads, rotations},
    computation::{ExpertWorkspace, quantize_vector},
    experts::{INTERMEDIATE, WIDTH},
    mixing::Streams,
    projection::{Projections, VOCABULARY},
    text::select_greedy_tokens,
};
use crate::{
    nn::linear::float8::Plan,
    storage::{
        Store,
        cuda_graph::{Graph, Recording},
        cuda_memory::{DeviceBuffer, check},
    },
    weight::Weights,
};
use anyhow::{Result, ensure};
use history::History;
use loader::Parameters;
const LAYERS: usize = 3;
const RANK: usize = 256;
const EXPERTS: usize = 128;
const BLOCK: usize = 5;
const WINDOW: usize = 128;
const NOISE: u32 = 128799;

unsafe extern "C" {
    fn draft_history(records: *const u64, history: *mut u64, keys: *const f32, layer: i32) -> i32;
    fn attend_shared(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        batch: i32,
    ) -> i32;
    fn dispatch_draft(
        inputs: *const f32,
        logits: *const f32,
        bias: *const f32,
        experts: *const f32,
        routes: *mut f32,
        records: *mut u64,
        indices: *mut i32,
        routed: *mut u16,
        shared: *mut f32,
    ) -> i32;
    fn markov_bias(
        embedding: *const f32,
        head: *const f32,
        logits: *mut f32,
        previous: *const u32,
    ) -> i32;
    fn draft_confidence(
        embedding: *const f32,
        hidden: *const f32,
        previous: *const u32,
        weight: *const f32,
        result: *mut f32,
    ) -> i32;
}

fn normalize(values: &DeviceBuffer, gain: *const f32, batch: usize, width: usize) -> Result<()> {
    check(unsafe {
        normalize_projection(values.address, gain, batch.try_into()?, width.try_into()?)
    })
}

fn quantize(values: &DeviceBuffer, elements: usize) -> Result<()> {
    check(unsafe { quantize_vector(values.address, values.address, elements.try_into()?) })
}

pub(super) struct DSpark {
    graph: Option<Graph>,
    parameters: Parameters,
    pub(super) history: History,
    cache: DeviceBuffer<u64>,
    streams: Streams<()>,
    positions: DeviceBuffer<u64>,
    angles: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
    input: DeviceBuffer,
    keys: DeviceBuffer,
    first: DeviceBuffer,
    second: DeviceBuffer,
    routes: DeviceBuffer,
    experts: ExpertWorkspace,
    logits: DeviceBuffer,
    tokens: DeviceBuffer<u32>,
    confidence: DeviceBuffer,
}

impl DSpark {
    pub(super) fn open(store: &mut Store, device: i32, plan: Plan) -> Result<Option<Self>> {
        let Some(parameters) = Parameters::open(store, device, plan)? else {
            return Ok(None);
        };
        let mut positions = DeviceBuffer::mapped(BLOCK * 2)?;
        for (index, pair) in positions
            .host_mut(BLOCK * 2)?
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            pair[1] = index as u64;
        }
        Ok(Some(Self {
            graph: None,
            parameters,
            cache: DeviceBuffer::mapped(2)?,
            history: History::new(1)?,
            streams: Streams::new(BLOCK, (), ())?,
            positions,
            angles: DeviceBuffer::mapped(BLOCK * 64)?,
            addresses: DeviceBuffer::new(BLOCK * 641)?,
            input: DeviceBuffer::new(BLOCK * WIDTH)?,
            keys: DeviceBuffer::new(BLOCK * HEAD)?,
            first: DeviceBuffer::new(BLOCK * 64 * HEAD)?,
            second: DeviceBuffer::new(BLOCK * 64 * HEAD)?,
            routes: DeviceBuffer::new(BLOCK * 3 * 2)?,
            experts: ExpertWorkspace::new(device, BLOCK)?,
            logits: DeviceBuffer::new(BLOCK * VOCABULARY)?,
            tokens: DeviceBuffer::mapped(BLOCK + 1)?,
            confidence: DeviceBuffer::mapped(BLOCK)?,
        }))
    }

    fn rotate(&self, values: &DeviceBuffer, heads: i32, direction: f32) -> Result<()> {
        check(unsafe {
            rotate_heads(
                values.address,
                self.angles.address,
                self.positions.address,
                BLOCK as i32,
                heads,
                direction,
                0,
            )
        })
    }

    fn attention(&mut self, layer: usize) -> Result<()> {
        let parameters = &self.parameters;
        let root = format!("mtp.{layer}.attn");
        quantize(&self.input, BLOCK * WIDTH)?;
        parameters.project(
            &format!("{root}.wkv.weight"),
            &self.input,
            &mut self.keys,
            BLOCK,
        )?;
        normalize(
            &self.keys,
            parameters.address(&format!("{root}.kv_norm.weight")),
            BLOCK,
            HEAD,
        )?;
        self.rotate(&self.keys, 1, 1.)?;
        quantize(&self.keys, BLOCK * HEAD)?;
        check(unsafe {
            draft_history(
                self.cache.address,
                self.addresses.address,
                self.keys.address,
                layer as i32,
            )
        })?;
        parameters.project(
            &format!("{root}.wq_a.weight"),
            &self.input,
            &mut self.first,
            BLOCK,
        )?;
        normalize(
            &self.first,
            parameters.address(&format!("{root}.q_norm.weight")),
            BLOCK,
            LATENT,
        )?;
        quantize(&self.first, BLOCK * LATENT)?;
        parameters.project(
            &format!("{root}.wq_b.weight"),
            &self.first,
            &mut self.second,
            BLOCK,
        )?;
        self.rotate(&self.second, 64, 1.)?;
        check(unsafe {
            attend_shared(
                self.second.address,
                self.addresses.address,
                parameters.address(&format!("{root}.attn_sink")),
                self.first.address,
                BLOCK as i32,
            )
        })?;
        self.rotate(&self.first, 64, -1.)?;
        quantize(&self.first, BLOCK * 64 * HEAD)?;
        parameters.project(
            &format!("{root}.wo_a.weight"),
            &self.first,
            &mut self.second,
            BLOCK,
        )?;
        quantize(&self.second, BLOCK * 8192)?;
        parameters.project(
            &format!("{root}.wo_b.weight"),
            &self.second,
            &mut self.input,
            BLOCK,
        )?;
        Ok(())
    }

    fn experts(&mut self, layer: usize) -> Result<()> {
        let parameters = &self.parameters;
        let root = format!("mtp.{layer}.ffn");
        parameters.project(
            &format!("{root}.gate.weight"),
            &self.input,
            &mut self.first,
            BLOCK,
        )?;
        let experts = &mut self.experts;
        check(unsafe {
            dispatch_draft(
                self.input.address,
                self.first.address,
                parameters.address(&format!("{root}.gate.bias")),
                parameters.address(&format!("{root}.experts.0.w1.weight")),
                self.routes.address,
                experts.records.address,
                experts.indices.address,
                experts.input.address,
                experts.sum.address,
            )
        })?;
        experts.shared(
            &parameters.mapping,
            parameters.offset(&format!("{root}.shared_experts.w1.weight")),
            BLOCK,
            &parameters.plan,
        )?;
        experts.reduce(BLOCK, true, BLOCK * 3)?;
        Ok(())
    }

    fn record(
        &mut self,
        recording: &Recording,
        head: impl FnOnce(&DeviceBuffer, &mut DeviceBuffer) -> Result<()>,
    ) -> Result<()> {
        for layer in 0..LAYERS {
            for (index, branch) in ["attn", "ffn"].into_iter().enumerate() {
                let parameters = &self.parameters;
                let root = format!("mtp.{layer}");
                self.streams
                    .combine(&mut self.input, layer == 0 && index == 0, false)?;
                let fork = recording.last();
                self.streams.update(
                    recording,
                    parameters.address(&format!("{root}.hc_{branch}_scale")),
                    |hidden, output| {
                        parameters.project(&format!("{root}.hc_{branch}_fn"), hidden, output, BLOCK)
                    },
                )?;
                let coefficients = recording.last();
                recording.resume(fork);
                normalize(
                    &self.input,
                    parameters.address(&format!("{root}.{branch}_norm.weight")),
                    BLOCK,
                    WIDTH,
                )?;
                let output = if index == 0 {
                    self.attention(layer)?;
                    &self.input
                } else {
                    self.experts(layer)?;
                    &self.experts.sum
                };
                recording.join(&[coefficients, recording.last()])?;
                self.streams.expand(output)?;
            }
        }
        self.streams.combine(&mut self.input, false, false)?;
        normalize(
            &self.input,
            self.parameters.address("mtp.2.norm.weight"),
            BLOCK,
            WIDTH,
        )?;
        head(&self.input, &mut self.logits)?;
        self.streams.combine(&mut self.input, false, false)?;
        let embedding = self.parameters.address("mtp.2.markov_head.embed.weight");
        let markov = self.parameters.address("mtp.2.markov_head.head.weight");
        for position in 0..BLOCK {
            let logits = self.logits.address.wrapping_add(position * VOCABULARY);
            let previous = self.tokens.address.wrapping_add(position);
            check(unsafe { markov_bias(embedding, markov, logits, previous) })?;
            check(unsafe { select_greedy_tokens(logits, previous.add(1), 1) })?;
        }
        check(unsafe {
            draft_confidence(
                embedding,
                self.input.address,
                self.tokens.address,
                self.parameters.address("mtp.2.confidence_head.proj.weight"),
                self.confidence.address,
            )
        })
    }

    pub(super) fn propose(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        projections: &Projections,
        request: DraftRequest<'_>,
    ) -> Result<usize> {
        if request.history.start > request.position.saturating_sub(WINDOW) {
            return Ok(0);
        }
        let initialize = self.graph.is_none();
        let embedding = self.streams.embedding.host_mut(BLOCK * WIDTH)?;
        let rows = embedding.as_chunks_mut::<WIDTH>().0;
        weights.embedding_into(
            store,
            "deepseek/embed/weight",
            request.anchor as usize,
            &mut rows[0],
        )?;
        if initialize {
            weights.embedding_into(store, "deepseek/embed/weight", NOISE as usize, &mut rows[1])?;
            for position in 2..BLOCK {
                rows[position] = rows[1];
            }
            self.graph = Some(Graph::define(|recording| {
                self.record(recording, |input, output| {
                    projections.project("head", input, output, BLOCK * WIDTH)?;
                    Ok(())
                })
            })?);
        }
        self.run(request)
    }

    fn run(&mut self, request: DraftRequest<'_>) -> Result<usize> {
        self.tokens.host_mut(1)?[0] = request.anchor;
        self.cache.host_mut(2)?.copy_from_slice(&[
            request.history.pages.pages[0].address() as u64,
            request.position as u64,
        ]);
        for (offset, row) in self
            .angles
            .host_mut(BLOCK * 64)?
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .enumerate()
        {
            *row = rotations(request.position + offset, false);
        }
        self.graph.as_ref().unwrap().launch()?;
        let count = request.candidates.len().min(BLOCK);
        let tokens = &self.tokens.host_mut(BLOCK + 1)?[1..];
        ensure!(
            tokens.iter().all(|&token| (token as usize) < VOCABULARY),
            "invalid DSpark prediction"
        );
        request.candidates[..count].copy_from_slice(&tokens[..count]);
        request.conditional_acceptance[..count].copy_from_slice(self.confidence.host_mut(count)?);
        Ok(count)
    }
}
