use super::{Decoder, Execution, Plan, chat::Template};
use crate::{
    computation::{
        Matrix, Workspace,
        activation::{add, gated, normalize, rotate},
        attention_kernel,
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

#[derive(Serialize, Deserialize)]
pub struct Parameters {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    #[serde(rename = "num_hidden_layers")]
    hidden_layers: usize,
    #[serde(rename = "num_attention_heads")]
    attention_heads: usize,
    #[serde(rename = "num_key_value_heads")]
    key_value_heads: usize,
    #[serde(rename = "vocab_size")]
    vocabulary_size: usize,
    #[serde(rename = "rms_norm_eps")]
    normalization_epsilon: f32,
    #[serde(rename = "rope_theta")]
    rotation_base: f32,
    tie_word_embeddings: bool,
    #[serde(rename = "max_position_embeddings")]
    pub(crate) maximum_positions: usize,
    #[serde(rename = "eos_token_id")]
    end_token: u32,
    #[serde(rename = "bos_token_id")]
    beginning_token: u32,
    #[serde(rename = "hidden_act")]
    activation: String,
    use_sliding_window: bool,
}

impl Parameters {
    fn head_width(&self) -> usize {
        self.hidden_size / self.attention_heads
    }

    fn cache_width(&self) -> usize {
        self.key_value_heads * self.head_width()
    }

    pub fn validate(&self, source: &Source<'_>) -> Result<()> {
        ensure!(
            self.model_type == "qwen2" && self.activation == "silu" && !self.use_sliding_window,
            "expected Qwen2 with dense attention and SiLU"
        );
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
            self.hidden_size.is_multiple_of(self.attention_heads)
                && self.attention_heads.is_multiple_of(self.key_value_heads),
            "invalid grouped attention dimensions"
        );
        ensure!(
            self.rotation_base > 0.0 && self.normalization_epsilon > 0.0,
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
            for (projection, rows) in [("q", hidden), ("k", cache), ("v", cache)] {
                source.require(
                    &format!("{prefix}.self_attn.{projection}_proj.weight"),
                    hidden,
                    rows,
                )?;
                source.require(
                    &format!("{prefix}.self_attn.{projection}_proj.bias"),
                    rows,
                    1,
                )?;
            }
            source.require(&format!("{prefix}.self_attn.o_proj.weight"), hidden, hidden)?;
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

fn matrix(matrices: &mut BTreeMap<String, Matrix>, name: &str) -> Result<Matrix> {
    let key = format!("{name}.weight");
    matrices
        .remove(&key)
        .with_context(|| format!("missing projection {key}"))
}

struct Projection {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Projection {
    fn apply(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let mut output = self.weight.apply(input, work)?;
        add(&mut output, &self.bias);
        Ok(output)
    }
}

struct Layer {
    input_normalization: Vec<f32>,
    query: Projection,
    key: Projection,
    value: Projection,
    output: Matrix,
    feed_forward_normalization: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Layer {
    fn load(
        store: &mut Store,
        weights: &Weights,
        matrices: &mut BTreeMap<String, Matrix>,
        index: usize,
    ) -> Result<Self> {
        let prefix = format!("model.layers.{index}");

        let mut projection = |name: &str| -> Result<Projection> {
            let path = format!("{prefix}.self_attn.{name}_proj");
            Ok(Projection {
                weight: matrix(matrices, &path)?,
                bias: weights.values(store, &format!("{path}.bias"))?,
            })
        };
        Ok(Self {
            query: projection("q")?,
            key: projection("k")?,
            value: projection("v")?,
            input_normalization: weights
                .values(store, &format!("{prefix}.input_layernorm.weight"))?,
            output: matrix(matrices, &format!("{prefix}.self_attn.o_proj"))?,
            feed_forward_normalization: weights
                .values(store, &format!("{prefix}.post_attention_layernorm.weight"))?,
            gate: matrix(matrices, &format!("{prefix}.mlp.gate_proj"))?,
            up: matrix(matrices, &format!("{prefix}.mlp.up_proj"))?,
            down: matrix(matrices, &format!("{prefix}.mlp.down_proj"))?,
        })
    }
}

pub(super) struct Qwen2 {
    parameters: Parameters,
    layers: Vec<Layer>,
    normalization: Vec<f32>,
    output: Matrix,
}

impl Qwen2 {
    pub(super) fn load(
        store: &mut Store,
        weights: &Weights,
        parameters: Parameters,
    ) -> Result<Self> {
        let mut matrices = weights.projection_matrices(store, parameters.tie_word_embeddings)?;
        let layers = (0..parameters.hidden_layers)
            .map(|index| Layer::load(store, weights, &mut matrices, index))
            .collect::<Result<_>>()?;
        let normalization = weights.values(store, "model.norm.weight")?;
        let name = if parameters.tie_word_embeddings {
            "model.embed_tokens"
        } else {
            "lm_head"
        };
        let output = matrix(&mut matrices, name)?;
        Ok(Self {
            parameters,
            layers,
            normalization,
            output,
        })
    }
}

impl Decoder for Qwen2 {
    fn plan(&self) -> Plan {
        let parameters = &self.parameters;
        Plan {
            context: parameters.maximum_positions,
            vocabulary: parameters.vocabulary_size,
            stops: [parameters.end_token, parameters.beginning_token],
            layout: Layout {
                layers: parameters.hidden_layers,
                stride: parameters.cache_width() * 2,
                restoration: Restoration::CommonPrefix,
            },
            template: Template::Qwen2,
            maximum: parameters
                .vocabulary_size
                .max(parameters.hidden_size)
                .max(parameters.intermediate_size),
            head_width: parameters.head_width(),
        }
    }

    fn logits(&self, execution: &mut Execution<'_>, hidden: &[f32]) -> Result<Vec<f32>> {
        let normalized = normalize(
            hidden,
            &self.normalization,
            self.parameters.normalization_epsilon,
        );
        self.output.apply(&normalized, execution.work)
    }

    fn forward(&self, execution: &mut Execution<'_>, token: u32) -> Result<Vec<f32>> {
        let Execution {
            store,
            work,
            session,
            weights,
            ..
        } = execution;
        let parameters = &self.parameters;
        let width = parameters.head_width();
        let mut hidden = weights.read(store, "model.embed_tokens.weight", token as usize, 1)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let input = normalize(
                &hidden,
                &layer.input_normalization,
                parameters.normalization_epsilon,
            );
            let mut query = layer.query.apply(&input, work)?;
            let mut row = layer.key.apply(&input, work)?;
            for values in [&mut query, &mut row] {
                rotate(
                    values,
                    width,
                    width,
                    session.position(),
                    parameters.rotation_base,
                );
            }
            row.extend(layer.value.apply(&input, work)?);
            session.append(store, index, &row)?;
            let attention = work.attention(
                &query,
                &session.history,
                index,
                session.position() + 1,
                parameters.key_value_heads,
            )?;
            add(&mut hidden, &layer.output.apply(&attention, work)?);
            let input = normalize(
                &hidden,
                &layer.feed_forward_normalization,
                parameters.normalization_epsilon,
            );
            let middle = gated(
                &layer.gate.apply(&input, work)?,
                &layer.up.apply(&input, work)?,
            );
            add(&mut hidden, &layer.down.apply(&middle, work)?);
        }
        Ok(hidden)
    }
}
