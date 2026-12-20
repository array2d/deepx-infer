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
    vocabulary::{ParallelVocabulary, VocabularyOutput},
};
use crate::{
    nn::linear::float8::Plan,
    storage::{
        DeviceMapping, Store,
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

use crate::rwkernel::{
    attend_shared, begin_draft, dispatch_draft, draft_prefix_confidence, markov_bias,
    pack_draft_history, quantize_attention_output,
};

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
    graphs: BTreeMap<(usize, usize), Graph>,
    capacity: usize,
    noise: DeviceBuffer,
    metadata: DeviceBuffer<u64>,
    streams: Streams<()>,
    positions: DeviceBuffer<u64>,
    angles: DeviceBuffer,
    addresses: DeviceBuffer<u64>,
    input: DeviceBuffer,
    keys: DeviceBuffer<u16>,
    first: DeviceBuffer,
    second: DeviceBuffer,
    routes: DeviceBuffer,
    experts: ExpertWorkspace,
    vocabulary_inputs: Vec<DeviceMapping>,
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
        vocabulary: Option<&ParallelVocabulary>,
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
                vocabulary,
            )?);
        }
        let batch = self.batch.as_mut().unwrap();
        let anchors = batch.streams.embedding.host_mut(requests.len() * WIDTH)?;
        for (request, row) in requests.iter().zip(anchors.as_chunks_mut::<WIDTH>().0) {
            weights.embedding_into(store, "deepseek/embed/weight", request.anchor as usize, row)?;
        }
        batch.run(
            &self.parameters,
            requests,
            |recording, batch, predictions| match vocabulary {
                Some(head) => head.project(
                    recording,
                    projections.vocabulary_weight(),
                    &batch.input,
                    &mut batch.logits,
                    predictions,
                    VocabularyOutput::Draft(&batch.vocabulary_inputs),
                ),
                None => {
                    projections.project(
                        "head",
                        &batch.input,
                        &mut batch.logits,
                        predictions * WIDTH,
                    )?;
                    Ok(())
                }
            },
        )
    }
}

impl Batch {
    fn new(
        device: i32,
        capacity: usize,
        embedding: &[f32; WIDTH],
        vocabulary: Option<&ParallelVocabulary>,
    ) -> Result<Self> {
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
            vocabulary_inputs: match vocabulary {
                Some(head) => head.draft_inputs(rows)?,
                None => Vec::new(),
            },
            logits: DeviceBuffer::new(rows * VOCABULARY)?,
            tokens: DeviceBuffer::new(rows + capacity)?,
            results: DeviceBuffer::mapped(rows * 2)?,
        })
    }

    fn rotate(&self, values: &DeviceBuffer, heads: i32, rows: usize) -> Result<()> {
        check(unsafe {
            rotate_heads(
                values.address,
                self.angles.address,
                self.positions.address,
                rows.try_into()?,
                heads,
                1.,
                0,
            )
        })
    }

    fn attention(&mut self, parameters: &Parameters, layer: usize, requests: usize) -> Result<()> {
        let context_rows = requests * BLOCK;
        let root = format!("mtp.{layer}.attn");
        quantize(&self.input, context_rows * WIDTH)?;
        parameters.project(
            &format!("{root}.wkv.weight"),
            &self.input,
            &mut self.first,
            context_rows,
        )?;
        normalize(
            &self.first,
            parameters.address(&format!("{root}.kv_norm.weight")),
            context_rows,
            HEAD,
        )?;
        self.rotate(&self.first, 1, context_rows)?;
        check(unsafe {
            pack_draft_history(
                self.metadata.address,
                self.addresses.address,
                self.first.address,
                self.keys.address,
                layer as i32,
                requests.try_into()?,
            )
        })?;
        let rows = self.streams.batch;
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
        self.rotate(&self.second, 64, rows)?;
        check(unsafe {
            attend_shared(
                self.second.address,
                self.addresses.address,
                parameters.address(&format!("{root}.attn_sink")),
                self.first.address,
                rows as i32,
            )
        })?;
        check(unsafe {
            quantize_attention_output(
                self.first.address,
                self.angles.address,
                self.positions.address,
                self.second.address,
                rows.try_into()?,
                64,
            )
        })?;
        parameters.project(
            &format!("{root}.wo_a.weight"),
            &self.second,
            &mut self.first,
            rows,
        )?;
        quantize(&self.first, rows * 8192)?;
        parameters.project(
            &format!("{root}.wo_b.weight"),
            &self.first,
            &mut self.second,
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
        (requests, width): (usize, usize),
        head: impl FnOnce(&Recording, &mut Self, usize) -> Result<()>,
    ) -> Result<()> {
        let context_rows = requests * BLOCK;
        let predictions = width * requests;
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
            let root = format!("mtp.{layer}");
            let final_layer = layer + 1 == LAYERS;
            let rows = if final_layer {
                predictions
            } else {
                context_rows
            };
            self.streams.batch = rows;
            for branch in ["attn", "ffn"] {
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
                    if branch == "attn" { context_rows } else { rows },
                    WIDTH,
                )?;
                let output = if branch == "attn" {
                    self.attention(parameters, layer, requests)?;
                    &self.second
                } else {
                    self.experts(parameters, layer)?;
                    &self.experts.sum
                };
                recording.join(&[coefficients, recording.last()])?;
                if final_layer && branch == "ffn" {
                    self.streams.draft_head_inputs(
                        output,
                        parameters.address("mtp.2.norm.weight"),
                        &mut self.first,
                        &mut self.input,
                    )?;
                } else {
                    self.streams.expand(output, Some(&mut self.input))?;
                }
            }
        }
        head(recording, self, predictions)?;
        let embedding = parameters.address("mtp.2.markov_head.embed.weight");
        let markov = parameters.address("mtp.2.markov_head.head.weight");
        for position in 0..width {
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
            draft_prefix_confidence(
                embedding,
                self.first.address,
                self.tokens.address,
                parameters.address("mtp.2.confidence_head.proj.weight"),
                self.results.address,
                requests as i32,
                width as i32,
            )
        })
    }

    fn run(
        &mut self,
        parameters: &Parameters,
        requests: &mut [DraftRequest<'_>],
        head: impl FnOnce(&Recording, &mut Self, usize) -> Result<()>,
    ) -> Result<()> {
        let count = requests.len();
        let width = requests
            .iter()
            .map(|request| request.candidates.len())
            .max()
            .unwrap_or(0)
            .min(BLOCK);
        ensure!(width > 0, "empty DSpark proposal");
        let shape = (count, width);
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
        if !self.graphs.contains_key(&shape) {
            let graph = Graph::define(|recording| self.record(parameters, recording, shape, head))?;
            self.graphs.insert(shape, graph);
        }
        measure!("dspark_graph", count * width * 2 * size_of::<u32>());
        self.graphs[&shape].launch()?;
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
