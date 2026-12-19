mod history;
mod loader;
pub use loader::publish;

use super::super::{DraftRequest, TokenBlock, select_greedy_tokens};
use super::{
    attention::{HEAD, LATENT, normalize_projection, rotate_heads, rotations},
    computation::{ExpertWorkspace, quantize_vector},
    experts::{INTERMEDIATE, WIDTH},
    mixing::Streams,
    projection::{Projections, VOCABULARY},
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
use std::collections::BTreeMap;

const LAYERS: usize = 3;
const RANK: usize = 256;
const EXPERTS: usize = 128;
const BLOCK: usize = 5;
const WINDOW: usize = 128;
const NOISE: u32 = 128799;

unsafe extern "C" {
    fn begin_draft(
        anchors: *const f32,
        noise: *const f32,
        metadata: *const u64,
        tokens: *mut u32,
        hidden: *mut f32,
        inputs: *mut f32,
        requests: i32,
    ) -> i32;
    fn draft_history(
        records: *const u64,
        history: *mut u64,
        keys: *const f32,
        layer: i32,
        requests: i32,
    ) -> i32;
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
        batch: i32,
    ) -> i32;
    fn markov_bias(
        embedding: *const f32,
        head: *const f32,
        logits: *mut f32,
        previous: *const u32,
        requests: i32,
    ) -> i32;
    fn draft_confidence(
        embedding: *const f32,
        hidden: *const f32,
        previous: *const u32,
        weight: *const f32,
        result: *mut u32,
        requests: i32,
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
    batch: Option<Batch>,
    parameters: Parameters,
    pub(super) history: History,
    device: i32,
}

struct Batch {
    graphs: BTreeMap<usize, Graph>,
    capacity: usize,
    noise: DeviceBuffer,
    metadata: DeviceBuffer<u64>,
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
    results: DeviceBuffer<u32>,
}

impl DSpark {
    pub(super) fn open(store: &mut Store, device: i32, plan: Plan) -> Result<Option<Self>> {
        let Some(parameters) = Parameters::open(store, device, plan)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            batch: None,
            parameters,
            history: History::new(1)?,
            device,
        }))
    }

    pub(super) fn propose(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        projections: &Projections,
        requests: &mut [DraftRequest<'_>],
    ) -> Result<()> {
        if self
            .batch
            .as_ref()
            .is_none_or(|batch| batch.capacity < requests.len())
        {
            let mut noise = [0.; WIDTH];
            weights.embedding_into(store, "deepseek/embed/weight", NOISE as usize, &mut noise)?;
            self.batch = Some(Batch::new(
                self.device,
                requests.len().next_power_of_two(),
                &noise,
            )?);
        }
        let batch = self.batch.as_mut().unwrap();
        let anchors = batch.streams.embedding.host_mut(requests.len() * WIDTH)?;
        for (request, row) in requests.iter().zip(anchors.as_chunks_mut::<WIDTH>().0) {
            weights.embedding_into(store, "deepseek/embed/weight", request.anchor as usize, row)?;
        }
        batch.run(&self.parameters, requests, |input, output, elements| {
            projections.project("head", input, output, elements)?;
            Ok(())
        })
    }
}

impl Batch {
    fn new(device: i32, capacity: usize, embedding: &[f32; WIDTH]) -> Result<Self> {
        let rows = BLOCK * capacity;
        let mut positions = DeviceBuffer::new(rows * 2)?;
        let indices: Vec<_> = (0..rows as u64).flat_map(|index| [0, index]).collect();
        positions.upload(0, &indices)?;
        let mut noise = DeviceBuffer::new(WIDTH)?;
        noise.upload(0, embedding)?;
        Ok(Self {
            graphs: BTreeMap::new(),
            capacity,
            noise,
            metadata: DeviceBuffer::mapped(capacity * 3)?,
            streams: Streams::new(rows, (), ())?,
            positions,
            angles: DeviceBuffer::mapped(rows * 64)?,
            addresses: DeviceBuffer::new(rows * 641)?,
            input: DeviceBuffer::new(rows * WIDTH)?,
            keys: DeviceBuffer::new(rows * HEAD)?,
            first: DeviceBuffer::new(rows * 64 * HEAD)?,
            second: DeviceBuffer::new(rows * 64 * HEAD)?,
            routes: DeviceBuffer::new(rows * 3 * 2)?,
            experts: ExpertWorkspace::new(device, rows)?,
            logits: DeviceBuffer::new(rows * VOCABULARY)?,
            tokens: DeviceBuffer::new(rows + capacity)?,
            results: DeviceBuffer::mapped(rows * 2)?,
        })
    }

    fn rotate(&self, values: &DeviceBuffer, heads: i32, direction: f32) -> Result<()> {
        check(unsafe {
            rotate_heads(
                values.address,
                self.angles.address,
                self.positions.address,
                self.streams.batch as i32,
                heads,
                direction,
                0,
            )
        })
    }

    fn attention(&mut self, parameters: &Parameters, layer: usize) -> Result<()> {
        let rows = self.streams.batch;
        let root = format!("mtp.{layer}.attn");
        quantize(&self.input, rows * WIDTH)?;
        parameters.project(
            &format!("{root}.wkv.weight"),
            &self.input,
            &mut self.keys,
            rows,
        )?;
        normalize(
            &self.keys,
            parameters.address(&format!("{root}.kv_norm.weight")),
            rows,
            HEAD,
        )?;
        self.rotate(&self.keys, 1, 1.)?;
        quantize(&self.keys, rows * HEAD)?;
        check(unsafe {
            draft_history(
                self.metadata.address,
                self.addresses.address,
                self.keys.address,
                layer as i32,
                (rows / BLOCK) as i32,
            )
        })?;
        parameters.project(
            &format!("{root}.wq_a.weight"),
            &self.input,
            &mut self.first,
            rows,
        )?;
        normalize(
            &self.first,
            parameters.address(&format!("{root}.q_norm.weight")),
            rows,
            LATENT,
        )?;
        quantize(&self.first, rows * LATENT)?;
        parameters.project(
            &format!("{root}.wq_b.weight"),
            &self.first,
            &mut self.second,
            rows,
        )?;
        self.rotate(&self.second, 64, 1.)?;
        check(unsafe {
            attend_shared(
                self.second.address,
                self.addresses.address,
                parameters.address(&format!("{root}.attn_sink")),
                self.first.address,
                rows as i32,
            )
        })?;
        self.rotate(&self.first, 64, -1.)?;
        quantize(&self.first, rows * 64 * HEAD)?;
        parameters.project(
            &format!("{root}.wo_a.weight"),
            &self.first,
            &mut self.second,
            rows,
        )?;
        quantize(&self.second, rows * 8192)?;
        parameters.project(
            &format!("{root}.wo_b.weight"),
            &self.second,
            &mut self.input,
            rows,
        )?;
        Ok(())
    }

    fn experts(&mut self, parameters: &Parameters, layer: usize) -> Result<()> {
        let rows = self.streams.batch;
        let root = format!("mtp.{layer}.ffn");
        parameters.project(
            &format!("{root}.gate.weight"),
            &self.input,
            &mut self.first,
            rows,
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
                rows as i32,
            )
        })?;
        experts.shared(
            &parameters.mapping,
            parameters.offset(&format!("{root}.shared_experts.w1.weight")),
            rows,
            &parameters.plan,
        )?;
        experts.reduce(rows, true, rows * 3)?;
        Ok(())
    }

    fn record(
        &mut self,
        parameters: &Parameters,
        recording: &Recording,
        head: impl FnOnce(&DeviceBuffer, &mut DeviceBuffer, usize) -> Result<()>,
    ) -> Result<()> {
        let rows = self.streams.batch;
        let requests = rows / BLOCK;
        check(unsafe {
            begin_draft(
                self.streams.embedding.address,
                self.noise.address,
                self.metadata.address,
                self.tokens.address,
                self.streams.hidden.address,
                self.input.address,
                requests as i32,
            )
        })?;
        for layer in 0..LAYERS {
            for (index, branch) in ["attn", "ffn"].into_iter().enumerate() {
                let root = format!("mtp.{layer}");
                let fork = recording.last();
                self.streams.update(
                    recording,
                    parameters.address(&format!("{root}.hc_{branch}_scale")),
                    |hidden, output| {
                        parameters.project(&format!("{root}.hc_{branch}_fn"), hidden, output, rows)
                    },
                )?;
                let coefficients = recording.last();
                recording.resume(fork);
                normalize(
                    &self.input,
                    parameters.address(&format!("{root}.{branch}_norm.weight")),
                    rows,
                    WIDTH,
                )?;
                let output = if index == 0 {
                    self.attention(parameters, layer)?;
                    &self.input
                } else {
                    self.experts(parameters, layer)?;
                    &self.experts.sum
                };
                recording.join(&[coefficients, recording.last()])?;
                self.streams.expand(output)?;
                self.streams.combine(&mut self.input, false, false)?;
            }
        }
        normalize(
            &self.input,
            parameters.address("mtp.2.norm.weight"),
            rows,
            WIDTH,
        )?;
        head(&self.input, &mut self.logits, rows * WIDTH)?;
        self.streams.combine(&mut self.input, false, false)?;
        let embedding = parameters.address("mtp.2.markov_head.embed.weight");
        let markov = parameters.address("mtp.2.markov_head.head.weight");
        for position in 0..BLOCK {
            let logits = self
                .logits
                .address
                .wrapping_add(position * requests * VOCABULARY);
            let previous = self.tokens.address.wrapping_add(position * requests);
            check(unsafe { markov_bias(embedding, markov, logits, previous, requests as i32) })?;
            check(unsafe {
                select_greedy_tokens(
                    logits,
                    previous.add(requests),
                    requests as i32,
                    VOCABULARY as i32,
                )
            })?;
        }
        check(unsafe {
            draft_confidence(
                embedding,
                self.input.address,
                self.tokens.address,
                parameters.address("mtp.2.confidence_head.proj.weight"),
                self.results.address,
                requests as i32,
            )
        })
    }

    fn run(
        &mut self,
        parameters: &Parameters,
        requests: &mut [DraftRequest<'_>],
        head: impl FnOnce(&DeviceBuffer, &mut DeviceBuffer, usize) -> Result<()>,
    ) -> Result<()> {
        let count = requests.len();
        let rows = count * BLOCK;
        let metadata = self.metadata.host_mut(count * 3)?.as_chunks_mut::<3>().0;
        let angles = self.angles.host_mut(rows * 64)?.as_chunks_mut::<64>().0;
        for (index, request) in requests.iter().enumerate() {
            metadata[index] = [
                request.history.pages.pages[0].address() as u64,
                request.position as u64,
                request.anchor as u64,
            ];
            for position in 0..BLOCK {
                angles[position * count + index] = rotations(request.position + position, false);
            }
        }
        if !self.graphs.contains_key(&count) {
            self.streams.batch = rows;
            let graph = Graph::define(|recording| self.record(parameters, recording, head))?;
            self.graphs.insert(count, graph);
        }
        measure!("dspark_graph", rows * 2 * size_of::<u32>());
        self.graphs[&count].launch()?;
        let results = self
            .results
            .host_mut(rows * 2)?
            .as_chunks::<{ BLOCK * 2 }>()
            .0;
        for (request, row) in requests.iter_mut().zip(results) {
            *request.proposed = request.candidates.len().min(BLOCK);
            for (index, &[token, confidence]) in row
                .as_chunks::<2>()
                .0
                .iter()
                .take(*request.proposed)
                .enumerate()
            {
                ensure!((token as usize) < VOCABULARY, "invalid DSpark prediction");
                request.candidates[index] = token;
                request.conditional_acceptance[index] = f32::from_bits(confidence);
            }
        }
        Ok(())
    }
}
