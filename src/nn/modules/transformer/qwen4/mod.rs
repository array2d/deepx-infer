mod parameters;
mod recurrent;
mod sparse_attention;
use super::{
    Execution, Logits, Plan, Store, TokenBlock, TransformerDecoder, Weights, Workspace,
    chat::Template,
};
use crate::{
    nn::functional::{add, gated, rms_norm, rotate, sigmoid},
    storage::session::{Layout, Restoration},
};
use anyhow::{Result, ensure};
pub use parameters::Parameters;
use recurrent::convolution;

const EXPERT_COUNT: usize = 256;
const VOCABULARY: usize = 248320;
const HIDDEN: usize = 2048;
const EPSILON: f32 = 1e-6;

fn groups(input: &[f32], weight: &[f32], width: usize) -> Vec<f32> {
    input
        .chunks_exact(width)
        .zip(weight.chunks_exact(width).cycle())
        .flat_map(|(values, scale)| rms_norm(values, scale, EPSILON))
        .collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

impl TransformerDecoder for Parameters {
    fn plan(&self) -> Plan {
        Plan {
            context: 1_048_576,
            reversible_cache: false,
            vocabulary: VOCABULARY,
            stops: vec![248044, 248046],
            layout: Layout {
                layers: 10,
                stride: 1024,
                element: crate::storage::session::CacheElement::Float32E8M23,
                restoration: Restoration::Checkpoint {
                    paired_width: 0,
                    resident_rows: sparse_attention::WINDOW,
                },
            },
            template: Template::Qwen4,
            maximum: 16384,
        }
    }

    fn forward(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Logits<'_>> {
        let mut logits = Vec::new();
        for block in blocks {
            let mut execution = Execution {
                store,
                weights,
                work,
                configuration: block.configuration,
                session: block.session,
            };
            for (index, &token) in block.tokens.iter().enumerate() {
                let hidden = execution.forward(self, token)?;
                execution.session.advance(token);
                if index >= block.score_from {
                    let (output, _) = execution.mix("output_hc", &hidden, "down")?;
                    logits.extend(execution.project("output", &output)?);
                }
            }
        }
        Ok(Logits::Owned(logits))
    }
}

impl Execution<'_> {
    fn project_rows(
        &mut self,
        name: &str,
        input: &[f32],
        expert: Option<usize>,
    ) -> Result<Vec<f32>> {
        let name = format!("{name}.weight");
        let (columns, total) = self.weights.shape(&name)?;
        ensure!(columns == input.len(), "projection width {name}");
        let (offset, rows) = match expert {
            Some(index) => (index * (total / EXPERT_COUNT), total / EXPERT_COUNT),
            None => (0, total),
        };
        let mut output = Vec::with_capacity(rows);
        for first in (0..rows).step_by(self.configuration.projection_rows) {
            let matrix = self.weights.projection_block(
                self.store,
                &name,
                offset + first,
                (rows - first).min(self.configuration.projection_rows),
                self.configuration.retained_blocks,
            )?;
            output.extend(matrix.forward(input, self.work)?);
        }
        Ok(output)
    }

    fn project(&mut self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        self.project_rows(name, input, None)
    }

    fn values(&mut self, name: &str) -> Result<Vec<f32>> {
        self.weights.values(self.store, name)
    }

    fn mix(&mut self, prefix: &str, hidden: &[f32], suffix: &str) -> Result<(Vec<f32>, Vec<f32>)> {
        let normalized = groups(
            hidden,
            &self.values(&format!("{prefix}_norm.weight"))?,
            HIDDEN,
        );
        let down = self.project(&format!("{prefix}_{suffix}"), &normalized)?;
        let middle: Vec<_> = down[..256]
            .iter()
            .map(|value| value / 4.0 * sigmoid(value / 4.0))
            .collect();
        let up = self.project(&format!("{prefix}_up"), &middle)?;
        let mut output = vec![0.0; HIDDEN];
        for (index, (&value, &gate)) in normalized.iter().zip(&up).enumerate() {
            output[index % HIDDEN] += value * sigmoid(gate) * 0.25;
        }
        Ok((
            output,
            down[256..]
                .iter()
                .map(|value| 2.0 * sigmoid(value / 4.0))
                .collect(),
        ))
    }

    fn embed_history(
        &mut self,
        parameters: &Parameters,
        hidden: &mut [f32],
        token: u32,
    ) -> Result<()> {
        let Parameters {
            multipliers,
            sizes,
            offsets,
            end,
            ..
        } = parameters;
        let end = *end;
        let previous = self.session.previous(1, end);
        let earlier = if previous == end {
            end
        } else {
            self.session.previous(2, end)
        };
        let pair = (token as i64).wrapping_mul(multipliers[0])
            ^ (previous as i64).wrapping_mul(multipliers[1]);
        let triple = pair ^ (earlier as i64).wrapping_mul(multipliers[2]);
        let mut embedding = Vec::with_capacity(HIDDEN);
        for head in 0..16 {
            let hash = if head < 8 { pair } else { triple };
            let row = hash.rem_euclid(sizes[head]) + offsets[head];
            embedding.extend(crate::nn::Embedding("per_layer_token_embd.weight").forward(
                self.store,
                self.weights,
                row.try_into()?,
            )?);
        }
        let key = groups(
            &self.project("blk.1.ple_key", &embedding)?,
            &self.values("blk.1.ple_norm_key.weight")?,
            HIDDEN,
        );
        let query = groups(hidden, &self.values("blk.1.ple_norm_query.weight")?, HIDDEN);
        let value = self.project("blk.1.ple_value", &embedding)?;
        let mut gated_values = Vec::with_capacity(hidden.len());
        for (key, query) in key
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .zip(query.as_chunks::<HIDDEN>().0.iter())
        {
            let score = dot(key, query) / (HIDDEN as f32).sqrt();
            let gain = sigmoid(score.signum() * score.abs().max(EPSILON).sqrt());
            gated_values.extend(value.iter().map(|entry| gain * entry));
        }
        let normalized = groups(
            &gated_values,
            &self.values("blk.1.ple_norm_conv.weight")?,
            HIDDEN,
        );
        let weight = self.values("blk.1.ple_conv1d.weight")?;
        let history = self.session.state(self.store, "embedding", 9 * 8192)?;
        add(hidden, &gated_values);
        add(hidden, &convolution(&normalized, history, &weight, 3));
        Ok(())
    }

    fn attention(&mut self, prefix: &str, input: &[f32], layer: usize) -> Result<Vec<f32>> {
        let combined = self.project(&format!("{prefix}.attn_q"), input)?;
        let queries: Vec<_> = combined
            .as_chunks::<512>()
            .0
            .iter()
            .flat_map(|head| head[..256].iter().copied())
            .collect();
        let mut query = groups(
            &queries,
            &self.values(&format!("{prefix}.attn_q_norm.weight"))?,
            256,
        );
        let mut row = groups(
            &self.project(&format!("{prefix}.attn_k"), input)?,
            &self.values(&format!("{prefix}.attn_k_norm.weight"))?,
            256,
        );
        for values in [&mut query, &mut row] {
            rotate(values, 256, 64, self.session.position(), 1e7);
        }
        row.extend(self.project(&format!("{prefix}.attn_v"), input)?);
        self.session.append(self.store, layer, &row)?;
        let length = self.index(prefix, input, layer)?;
        let mut result = crate::nn::MultiheadAttention::new(256)?.forward(
            self.work,
            &query,
            &self.session.history,
            layer,
            length,
            2,
        )?;
        for (output, head) in result
            .as_chunks_mut::<256>()
            .0
            .iter_mut()
            .zip(combined.as_chunks::<512>().0.iter())
        {
            for (value, &gate) in output.iter_mut().zip(&head[256..]) {
                *value *= sigmoid(gate);
            }
        }
        self.project(&format!("{prefix}.attn_output"), &result)
    }

    fn expert(&mut self, prefix: &str, input: &[f32], index: Option<usize>) -> Result<Vec<f32>> {
        let suffix = if index.is_some() { "exps" } else { "shexp" };
        let mut apply = |name: &str, values: &[f32]| {
            self.project_rows(&format!("{prefix}.ffn_{name}_{suffix}"), values, index)
        };
        let hidden = gated(&apply("gate", input)?, &apply("up", input)?);
        apply("down", &hidden)
    }

    fn experts(&mut self, prefix: &str, input: &[f32]) -> Result<Vec<f32>> {
        let scores = self.project(&format!("{prefix}.ffn_gate_inp"), input)?;
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&left, &right| scores[right].total_cmp(&scores[left]));
        let weights: Vec<_> = order[..8]
            .iter()
            .map(|&index| (scores[index] - scores[order[0]]).exp())
            .collect();
        let total = weights.iter().sum::<f32>();
        let gain = sigmoid(dot(
            input,
            &self.values(&format!("{prefix}.ffn_gate_inp_shexp.weight"))?,
        ));
        let mut output = self.expert(prefix, input, None)?;
        for value in &mut output {
            *value *= gain;
        }
        for (index, weight) in order.into_iter().zip(weights) {
            let result = self.expert(prefix, input, Some(index))?;
            for (value, contribution) in output.iter_mut().zip(result) {
                *value += weight / total * contribution;
            }
        }
        Ok(output)
    }

    fn forward(&mut self, parameters: &Parameters, token: u32) -> Result<Vec<f32>> {
        let mut hidden = crate::nn::Embedding("token_embd.weight")
            .forward(self.store, self.weights, token as usize)?
            .repeat(4);
        let mut attention_layer = 0;
        for (layer, &recurrent) in parameters.recurrent.iter().enumerate() {
            let prefix = format!("blk.{layer}");
            if layer == 1 {
                self.embed_history(parameters, &mut hidden, token)?;
            }
            let (input, inject) = self.mix(&format!("{prefix}.hc_attn"), &hidden, "down_inject")?;
            let result = if recurrent {
                self.recurrent(&prefix, &input)?
            } else {
                let output = self.attention(&prefix, &input, attention_layer)?;
                attention_layer += 1;
                output
            };
            residual(&mut hidden, &inject, &result);
            let (input, inject) = self.mix(&format!("{prefix}.hc_ffn"), &hidden, "down_inject")?;
            residual(&mut hidden, &inject, &self.experts(&prefix, &input)?);
        }
        Ok(hidden)
    }
}

fn residual(hidden: &mut [f32], inject: &[f32], result: &[f32]) {
    for (stream, gain) in hidden.as_chunks_mut::<HIDDEN>().0.iter_mut().zip(inject) {
        for (value, update) in stream.iter_mut().zip(result) {
            *value += gain * update;
        }
    }
}
