use super::super::{Plan, TokenBlock, TransformerDecoder, Weights, Workspace, chat::Template};
use super::{
    Engram,
    attention::Attention,
    engram,
    experts::{Experts, LAYERS, WIDTH},
    projection::{Projections, SOURCES, VOCABULARY, decode},
};
use crate::{
    nn::functional::sigmoid,
    storage::{
        Store,
        session::{Layout, Restoration},
    },
};
use anyhow::{Result, ensure};
use half::bf16 as Float16E8M7;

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

fn inverse_norm(input: &[f32]) -> f32 {
    (input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32 + 1e-20)
        .sqrt()
        .recip()
}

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

struct Mix {
    next: [f32; 4],
    output: [f32; 4],
    residual: [[f32; 4]; 4],
}

const EPSILON: f32 = 1e-6;

impl Mix {
    fn new(values: &[f32], scale: &[f32], base: &[f32]) -> Self {
        let next =
            std::array::from_fn(|index| sigmoid(values[index] * scale[0] + base[index]) + EPSILON);
        let output = std::array::from_fn(|index| {
            2.0 * sigmoid(values[4 + index] * scale[1] + base[4 + index])
        });
        let mut residual: [[f32; 4]; 4] = std::array::from_fn(|row| {
            let mut logits: [f32; 4] = std::array::from_fn(|column| {
                let index = 8 + row * 4 + column;
                values[index] * scale[2] + base[index]
            });
            let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            logits = logits.map(|value| (value - maximum).exp());
            let sum = logits.iter().sum::<f32>();
            logits.map(|value| value / sum + EPSILON)
        });
        for iteration in 0..20 {
            if iteration > 0 {
                for row in &mut residual {
                    let sum = row.iter().sum::<f32>() + EPSILON;
                    *row = row.map(|value| value / sum);
                }
            }
            for column in 0..4 {
                let sum = residual.iter().map(|row| row[column]).sum::<f32>() + EPSILON;
                for row in &mut residual {
                    row[column] /= sum;
                }
            }
        }
        Self {
            next,
            output,
            residual,
        }
    }

    fn expand(&self, residual: &mut [f32; 4 * WIDTH], output: &[f32; WIDTH]) {
        for (index, value) in output.iter().enumerate() {
            let previous: [f32; 4] = std::array::from_fn(|copy| residual[copy * WIDTH + index]);
            for copy in 0..4 {
                let mixed = (0..4)
                    .map(|source| self.residual[source][copy] * previous[source])
                    .sum::<f32>();
                residual[copy * WIDTH + index] = round(self.output[copy] * value + mixed);
            }
        }
    }
}

fn collapse(hidden: &[f32; 4 * WIDTH], coefficients: [f32; 4], output: &mut [f32; WIDTH]) {
    for (index, value) in output.iter_mut().enumerate() {
        *value = round(
            (0..4)
                .map(|copy| hidden[copy * WIDTH + index] * coefficients[copy])
                .sum(),
        );
    }
}

fn inject(hidden: &mut [f32], projection: &[f32], weights: &[f32]) {
    let (keys, value) = projection.split_at(4 * WIDTH);
    for ((stream, key), weight) in hidden
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .zip(keys.as_chunks::<WIDTH>().0)
        .zip(weights.as_chunks::<WIDTH>().0)
    {
        let scale = inverse_norm(stream) * inverse_norm(key);
        let dot = (0..WIDTH)
            .map(|index| stream[index] * weight[index] * key[index])
            .sum::<f32>()
            * scale
            * (WIDTH as f32).sqrt().recip();
        let gate = sigmoid(dot.abs().max(EPSILON).sqrt().copysign(dot));
        for (item, delta) in stream.iter_mut().zip(value) {
            *item = round(*item + gate * delta);
        }
    }
}

pub struct Decoder {
    projections: Projections,
    attention: Attention,
    memory: Engram,
    gates: Vec<Vec<f32>>,
    experts: Experts,
}

impl Decoder {
    pub fn load(store: &mut Store) -> Result<Self> {
        let memory = Engram::load(store)?;
        let mut gates = Vec::new();
        for layer in engram::LAYERS {
            let root = format!("layers/{layer}/engram/gate");
            let query = memory.weights.values(store, &format!("{root}/query"))?;
            let key = memory.weights.values(store, &format!("{root}/key"))?;
            gates.push(
                query
                    .iter()
                    .zip(key)
                    .map(|(left, right)| left * right)
                    .collect(),
            );
        }
        let experts = Experts::load(store, None)?;
        let projections = Projections::load(store, experts.primary())?;
        Ok(Self {
            projections,
            attention: Attention::new(store)?,
            memory,
            gates,
            experts,
        })
    }
}

impl TransformerDecoder for Decoder {
    fn plan(&self) -> Plan {
        Plan {
            context: 512,
            speculative: true,
            vocabulary: VOCABULARY,
            stops: vec![1],
            layout: Layout {
                layers: LAYERS + SOURCES.len(),
                stride: 512,
                restoration: Restoration::Checkpoint { resident_rows: 512 },
            },
            template: Template::DeepSeekV41,
            maximum: VOCABULARY,
        }
    }

    fn forward(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Vec<f32>> {
        let mut hidden = Vec::new();
        let mut rows = Vec::new();
        for block in blocks.iter() {
            let mut history = engram::History::new(&self.memory.mapping);
            for distance in (1..=3).rev() {
                history.advance(&self.memory.mapping, block.session.previous(distance, 2))?;
            }
            for &token in &block.tokens {
                let embedding = weights.read(store, "deepseek/embed/weight", token as usize, 1)?;
                hidden.extend(embedding.repeat(4));
                rows.push(history.advance(&self.memory.mapping, token)?);
            }
        }
        self.attention.prepare(blocks)?;
        let mut inputs = vec![0.; rows.len() * WIDTH];
        let mut coefficients = Vec::with_capacity(rows.len());
        let mut previous = vec![[1., 0., 0., 0.]; rows.len()];
        for layer in 0..LAYERS {
            if let Ok(index) = engram::LAYERS.binary_search(&layer) {
                measure!("engram");
                let mut embeddings = Vec::with_capacity(rows.len() * 6144);
                for positions in &rows {
                    embeddings.extend(
                        self.memory
                            .lookup(store, layer, &positions[index])?
                            .into_iter()
                            .map(Float16E8M7::to_f32),
                    );
                }
                let projection = self.projections.forward(
                    work,
                    &format!("layers/{layer}/engram/wkv"),
                    &embeddings,
                )?;
                for (stream, values) in hidden
                    .as_chunks_mut::<{ 4 * WIDTH }>()
                    .0
                    .iter_mut()
                    .zip(projection.as_chunks::<{ 5 * WIDTH }>().0)
                {
                    inject(stream, values, &self.gates[index]);
                }
            }
            for name in ["attn", "ffn"] {
                let root = format!("layers/{layer}/hc_{name}");
                let mut mixes = self
                    .projections
                    .forward(work, &format!("{root}_fn"), &hidden)?;
                let scale: [f32; 3] = bytemuck::pod_read_unaligned(
                    store.weight_page(&format!("deepseek/{root}_scale"), 0)?,
                );
                let base: [f32; 24] = bytemuck::pod_read_unaligned(
                    store.weight_page(&format!("deepseek/{root}_base"), 0)?,
                );
                let gain = vector(store, &format!("layers/{layer}/{name}_norm/weight"), WIDTH)?;
                coefficients.clear();
                for (((stream, values), before), input) in hidden
                    .as_chunks::<{ 4 * WIDTH }>()
                    .0
                    .iter()
                    .zip(mixes.as_chunks_mut::<24>().0)
                    .zip(&mut previous)
                    .zip(inputs.as_chunks_mut::<WIDTH>().0)
                {
                    measure!("mix_input");
                    let normalization = inverse_norm(stream);
                    for value in &mut *values {
                        *value *= normalization;
                    }
                    let mix = Mix::new(values, &scale, &base);
                    collapse(stream, *before, input);
                    normalize(input, &gain);
                    *before = mix.next;
                    coefficients.push(mix);
                }
                let outputs = if name == "attn" {
                    self.attention.forward(
                        store,
                        work,
                        blocks,
                        &self.projections,
                        layer,
                        &inputs,
                    )?
                } else {
                    measure!("experts");
                    let routes = self.experts.select(layer, &inputs)?;
                    self.experts.forward(layer, &routes)?
                };
                for ((stream, output), mix) in hidden
                    .as_chunks_mut::<{ 4 * WIDTH }>()
                    .0
                    .iter_mut()
                    .zip(outputs.as_chunks::<WIDTH>().0)
                    .zip(&coefficients)
                {
                    measure!("mix_output");
                    mix.expand(stream, output);
                }
            }
        }
        let mut selected = inputs.as_chunks_mut::<WIDTH>().0.iter_mut();
        let gain = vector(store, "norm/weight", WIDTH)?;
        let mut streams = hidden.as_chunks::<{ 4 * WIDTH }>().0.iter().zip(previous);
        for block in blocks {
            block.session.advance_device(&block.tokens);
            for index in 0..block.tokens.len() {
                let (stream, before) = streams.next().unwrap();
                if index >= block.score_from {
                    let output = selected.next().unwrap();
                    collapse(stream, before, output);
                    normalize(output, &gain);
                }
            }
        }
        let count = rows.len() - selected.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        measure!("head");
        self.projections
            .forward(work, "head", &inputs[..count * WIDTH])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn stream_mixing_matches_four_channel_reference() {
        let values: Vec<_> = (0..24).map(|index| (index as f32).sin()).collect();
        let base: Vec<_> = (0..24).map(|index| (index as f32).cos()).collect();
        let mix = Mix::new(&values, &[0.4, 0.2, 1.5], &base);
        let mut hidden = [0.; 4 * WIDTH];
        for (copy, value) in [1., -2., 3., -4.].into_iter().enumerate() {
            hidden[copy * WIDTH] = value;
        }
        let mut collapsed = [0.; WIDTH];
        collapse(&hidden, [1., 0., 0., 0.], &mut collapsed);
        assert_eq!(collapsed[0], 1.);
        for (value, expected) in mix
            .next
            .iter()
            .zip([0.7310596, 0.7061785, 0.48689705, 0.28220716])
        {
            assert!((value - expected).abs() < 1e-6);
        }
        mix.expand(&mut hidden, &[0.5; WIDTH]);
        assert_eq!(
            [0, 1, 2, 3].map(|copy| hidden[copy * WIDTH]),
            [-0.9375, -1.3125, -0.21582031, 2.71875]
        );
    }

    #[test]
    fn opposite_engram_keys_gate_each_copy() {
        let mut hidden = vec![1.; 4 * WIDTH];
        let mut projection = vec![1.; 5 * WIDTH];
        projection[WIDTH..2 * WIDTH].fill(-1.);
        inject(&mut hidden, &projection, &vec![1.; 4 * WIDTH]);
        assert_eq!(
            [0, 1, 2, 3].map(|copy| hidden[copy * WIDTH]),
            [2., 1., 2., 2.]
        );
    }
}
