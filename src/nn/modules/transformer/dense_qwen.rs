use super::{Plan, TokenBlock, TransformerDecoder, chat::Template};
use crate::{
    nn::{
        Embedding, Linear, RMSNorm, Workspace,
        functional::{add, gated, rotate_frequencies},
        modules::activation::attention_kernel,
    },
    storage::{
        Store,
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

        attention_kernel(self.head_width())?;
        let hidden = self.hidden_size;
        let intermediate = self.intermediate_size;
        let cache = self.cache_width();
        source.require("model.embed_tokens.weight", hidden, self.vocabulary_size)?;
        if !self.tie_word_embeddings {
            source.require("lm_head.weight", hidden, self.vocabulary_size)?;
        }
        source.require("model.norm.weight", hidden, 1)?;
        for index in 0..self.hidden_layers {
            let prefix = format!("model.layers.{index}");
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
        }

        Ok(())
    }
}

fn matrix(matrices: &mut BTreeMap<String, Linear>, name: &str) -> Result<Linear> {
    let key = format!("{name}.weight");
    matrices
        .remove(&key)
        .with_context(|| format!("missing projection {key}"))
}

enum Transform {
    Bias(Vec<f32>),
    Normalize(RMSNorm),
    Identity,
}

struct Projection {
    weight: Linear,
    transform: Transform,
}

impl Projection {
    fn forward(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let mut output = self.weight.forward(input, work)?;
        match &self.transform {
            Transform::Bias(bias) => {
                for row in output.chunks_exact_mut(bias.len()) {
                    add(row, bias);
                }
            }
            Transform::Normalize(normalization) => {
                for head in output.chunks_exact_mut(normalization.weight.len()) {
                    head.copy_from_slice(&normalization.forward(head));
                }
            }
            Transform::Identity => (),
        }
        Ok(output)
    }
}

struct TransformerDecoderLayer {
    input_normalization: RMSNorm,
    query: Projection,
    key: Projection,
    value: Projection,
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
        index: usize,
        parameters: &Parameters,
    ) -> Result<Self> {
        let prefix = format!("model.layers.{index}");

        let mut projection = |name: &str| -> Result<Projection> {
            let path = format!("{prefix}.self_attn.{name}_proj");
            Ok(Projection {
                weight: matrix(matrices, &path)?,
                transform: match (parameters.attention, name) {
                    (Attention::Bias, _) => {
                        Transform::Bias(weights.values(store, &format!("{path}.bias"))?)
                    }
                    (Attention::HeadNormalization, "v") => Transform::Identity,
                    (Attention::HeadNormalization, _) => Transform::Normalize(RMSNorm {
                        weight: weights
                            .values(store, &format!("{prefix}.self_attn.{name}_norm.weight"))?,
                        epsilon: parameters.normalization_epsilon,
                    }),
                },
            })
        };
        Ok(Self {
            query: projection("q")?,
            key: projection("k")?,
            value: projection("v")?,
            input_normalization: RMSNorm {
                weight: weights.values(store, &format!("{prefix}.input_layernorm.weight"))?,
                epsilon: parameters.normalization_epsilon,
            },
            output: matrix(matrices, &format!("{prefix}.self_attn.o_proj"))?,
            feed_forward_normalization: RMSNorm {
                weight: weights
                    .values(store, &format!("{prefix}.post_attention_layernorm.weight"))?,
                epsilon: parameters.normalization_epsilon,
            },
            gate: matrix(matrices, &format!("{prefix}.mlp.gate_proj"))?,
            up: matrix(matrices, &format!("{prefix}.mlp.up_proj"))?,
            down: matrix(matrices, &format!("{prefix}.mlp.down_proj"))?,
        })
    }

    fn forward(
        &self,
        store: &mut Store,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
        index: usize,
        parameters: &Parameters,
        hidden: &mut [f32],
    ) -> Result<()> {
        let input = self.input_normalization.forward_batch(hidden);
        let mut queries = self.query.forward(&input, work)?;
        let keys = self.key.forward(&input, work)?;
        let values = self.value.forward(&input, work)?;
        let attention = crate::nn::MultiheadAttention::new(parameters.head_width())?;
        let mut queries_by_token = queries.chunks_exact_mut(parameters.query_width());
        let mut keys_by_token = keys.chunks_exact(parameters.cache_width());
        let mut values_by_token = values.chunks_exact(parameters.cache_width());
        for block in blocks {
            for offset in 0..block.tokens.len() {
                let position = block.session.position() + offset;
                let query = queries_by_token.next().unwrap();
                let mut row = keys_by_token.next().unwrap().to_vec();
                for vector in [&mut *query, &mut row[..]] {
                    rotate_frequencies(
                        vector,
                        parameters.head_width(),
                        position,
                        parameters.rotation_frequencies.iter().copied(),
                        parameters.rotation_scale,
                    );
                }
                row.extend_from_slice(values_by_token.next().unwrap());
                block.session.append_at(store, index, position, &row)?;
                let output = attention.forward(
                    work,
                    query,
                    &block.session.history,
                    index,
                    position + 1,
                    parameters.key_value_heads,
                )?;
                query.copy_from_slice(&output);
            }
        }
        add(hidden, &self.output.forward(&queries, work)?);
        let input = self.feed_forward_normalization.forward_batch(hidden);
        let middle = gated(
            &self.gate.forward(&input, work)?,
            &self.up.forward(&input, work)?,
        );
        add(hidden, &self.down.forward(&middle, work)?);
        Ok(())
    }
}

pub(super) struct DenseQwen {
    embedding: Embedding,
    parameters: Parameters,
    layers: Vec<TransformerDecoderLayer>,
    normalization: RMSNorm,
    output: Linear,
}

impl DenseQwen {
    pub(super) fn load(
        store: &mut Store,
        weights: &Weights,
        parameters: Parameters,
    ) -> Result<Self> {
        let mut matrices = weights.projection_matrices(store, parameters.tie_word_embeddings)?;
        let layers = (0..parameters.hidden_layers)
            .map(|index| {
                TransformerDecoderLayer::load(store, weights, &mut matrices, index, &parameters)
            })
            .collect::<Result<_>>()?;
        let normalization = RMSNorm {
            weight: weights.values(store, "model.norm.weight")?,
            epsilon: parameters.normalization_epsilon,
        };
        let name = if parameters.tie_word_embeddings {
            "model.embed_tokens"
        } else {
            "lm_head"
        };
        let output = matrix(&mut matrices, name)?;
        Ok(Self {
            parameters,
            embedding: Embedding("model.embed_tokens.weight"),
            layers,
            normalization,
            output,
        })
    }
}

impl TransformerDecoder for DenseQwen {
    fn plan(&self) -> Plan {
        let parameters = &self.parameters;
        Plan {
            context: parameters.maximum_positions,
            speculative: true,
            vocabulary: parameters.vocabulary_size,
            stops: vec![parameters.end_token, parameters.beginning_token],
            layout: Layout {
                layers: parameters.hidden_layers,
                stride: parameters.cache_width() * 2,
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

    fn forward(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Vec<f32>> {
        let width = self.parameters.hidden_size;
        let mut hidden = Vec::new();
        for token in blocks.iter().flat_map(|block| &block.tokens) {
            hidden.extend(self.embedding.forward(store, weights, *token as usize)?);
        }
        for (index, layer) in self.layers.iter().enumerate() {
            layer.forward(store, work, blocks, index, &self.parameters, &mut hidden)?;
        }
        let mut selected = Vec::new();
        let mut rows = hidden.chunks_exact(width);
        for block in blocks {
            for (index, &token) in block.tokens.iter().enumerate() {
                let row = rows.next().unwrap();
                block.session.advance(token);
                if index >= block.score_from {
                    selected.extend(self.normalization.forward(row));
                }
            }
        }
        if selected.is_empty() {
            return Ok(selected);
        }
        self.output.forward(&selected, work)
    }
}
