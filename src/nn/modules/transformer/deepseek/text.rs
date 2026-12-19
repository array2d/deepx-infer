use super::super::{Plan, TokenBlock, TransformerDecoder, Weights, Workspace, chat::Template};
use super::{
    Engram,
    attention::Attention,
    engram,
    experts::{Experts, LAYERS, WIDTH},
    mixing::Streams,
    projection::{Projections, SOURCES, VOCABULARY, decode},
};
use crate::storage::{
    Store,
    cuda_memory::DeviceBuffer,
    session::{Layout, Restoration},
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

pub struct Decoder {
    projections: Projections,
    attention: Attention,
    memory: Engram,
    gates: Vec<DeviceBuffer>,
    streams: Streams,
    experts: Experts,
}

impl Decoder {
    pub fn load(store: &mut Store) -> Result<Self> {
        let memory = Engram::load(store)?;
        let experts = Experts::load(store, None)?;
        let projections = Projections::load(store, experts.primary())?;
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
        Ok(Self {
            projections,
            attention: Attention::new(store)?,
            streams: Streams::load(store)?,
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
        let mut selected = Vec::new();
        for block in blocks.iter() {
            let mut history = engram::History::new(&self.memory.mapping);
            for distance in (1..=3).rev() {
                history.advance(&self.memory.mapping, block.session.previous(distance, 2))?;
            }
            for (index, &token) in block.tokens.iter().enumerate() {
                if index >= block.score_from {
                    selected.push(rows.len().try_into()?);
                }
                let embedding = weights.read(store, "deepseek/embed/weight", token as usize, 1)?;
                hidden.extend(embedding.repeat(4));
                rows.push(history.advance(&self.memory.mapping, token)?);
            }
        }
        self.attention.prepare(blocks)?;
        let batch = rows.len();
        let extent = (batch * 64 * 512).max(selected.len() * VOCABULARY);
        work.reserve(extent, extent)?;
        self.streams.begin(&hidden, &selected)?;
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
                work.input.upload(0, &embeddings)?;
                self.projections.forward_device(
                    work,
                    &format!("layers/{layer}/engram/wkv"),
                    embeddings.len(),
                )?;
                self.streams.inject(&work.input, &self.gates[index])?;
            }
            for (branch, name) in ["attn", "ffn"].into_iter().enumerate() {
                let stage = layer * 2 + branch;
                {
                    measure!("mix_input");
                    self.streams.collapse(&mut work.input, stage)?;
                    self.streams.mix(
                        &self.projections,
                        stage,
                        &format!("layers/{layer}/hc_{name}_fn"),
                    )?;
                }
                let output = if branch == 0 {
                    self.attention
                        .forward(store, work, blocks, &self.projections, layer, batch)?;
                    &work.input
                } else {
                    measure!("experts");
                    let routes = self.experts.select_device(layer, &work.input, batch)?;
                    self.experts.forward_device(layer, &work.input, &routes)?
                };
                self.streams.expand(output)?;
            }
        }
        for block in blocks {
            block.session.advance_device(&block.tokens);
        }
        if selected.is_empty() {
            return Ok(Vec::new());
        }
        measure!("head");
        self.streams.collapse(&mut work.input, 2 * LAYERS)?;
        let length = self
            .projections
            .forward_device(work, "head", selected.len() * WIDTH)?;
        work.input.download(length)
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
}
