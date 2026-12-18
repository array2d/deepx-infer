use crate::{
    cache::{BLOCK, Session, TOP},
    gguf::Archive,
    kernels::Workspace,
    model::{add, gated, normalize, rotate, sigmoid},
    shared_memory::Store,
};
use anyhow::Result;

const HIDDEN: usize = 2048;
const EPSILON: f32 = 1e-6;

fn groups(input: &[f32], weight: &[f32], width: usize) -> Vec<f32> {
    input
        .chunks_exact(width)
        .zip(weight.chunks_exact(width).cycle())
        .flat_map(|(values, scale)| normalize(values, scale, EPSILON))
        .collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn convolution(input: &[f32], history: &mut [f32], weight: &[f32], dilation: usize) -> Vec<f32> {
    let width = input.len();
    let mut result = Vec::with_capacity(width);
    for (channel, &value) in input.iter().enumerate() {
        let mut sum = value * weight[channel * 4 + 3];
        for tap in 0..3 {
            sum += history[tap * dilation * width + channel] * weight[channel * 4 + tap];
        }
        result.push(sum * sigmoid(sum));
    }
    history.rotate_left(width);
    history[width * (3 * dilation - 1)..].copy_from_slice(input);
    result
}

pub struct Step<'a> {
    pub archive: &'a Archive,
    pub store: &'a mut Store,
    pub work: &'a mut Workspace,
    pub session: &'a mut Session,
}

impl Step<'_> {
    fn project(&mut self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        self.archive
            .project(self.store, self.work, name, input, None)
    }

    fn values(&mut self, name: &str) -> Result<Vec<f32>> {
        self.archive.values(self.store, name)
    }

    fn mix(&mut self, prefix: &str, hidden: &[f32], inject: bool) -> Result<(Vec<f32>, Vec<f32>)> {
        let normalized = groups(
            hidden,
            &self.values(&format!("{prefix}_norm.weight"))?,
            HIDDEN,
        );
        let suffix = if inject { "down_inject" } else { "down" };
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

    fn embed_history(&mut self, hidden: &mut [f32], token: u32) -> Result<()> {
        let metadata = &self.archive.metadata;
        let multipliers = &metadata["ple.layer_multipliers"];
        let sizes = &metadata["ple.head_vocab_sizes"];
        let offsets = &metadata["ple.head_offsets"];
        let end = metadata["ple.eos_token_id"][0] as u32;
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
            embedding.extend(self.archive.read(
                self.store,
                "per_layer_token_embd.weight",
                row.try_into()?,
                1,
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
        for (key, query) in key.chunks_exact(HIDDEN).zip(query.chunks_exact(HIDDEN)) {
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

    fn recurrent(&mut self, prefix: &str, input: &[f32]) -> Result<Vec<f32>> {
        let projected = self.project(&format!("{prefix}.attn_qkv_gate"), input)?;
        let rates = self.project(&format!("{prefix}.ssm_beta_alpha"), input)?;
        let weight = self.values(&format!("{prefix}.ssm_conv1d.weight"))?;
        let history = self
            .session
            .state(self.store, &format!("{prefix}/convolution"), 3 * 8192)?;
        let channels = convolution(&projected[..8192], history, &weight, 1);
        let decay = self.values(&format!("{prefix}.ssm_a"))?;
        let bias = self.values(&format!("{prefix}.ssm_dt.bias"))?;
        let scale = self.values(&format!("{prefix}.ssm_norm.weight"))?;
        let state = self
            .session
            .state(self.store, &format!("{prefix}/matrix"), 32 * 128 * 128)?;
        let mut output = Vec::with_capacity(4096);
        for (head, matrix) in state.chunks_exact_mut(128 * 128).enumerate() {
            let start = head % 16 * 128;
            let query = &channels[start..start + 128];
            let key = &channels[2048 + start..2048 + start + 128];
            let value = &channels[4096 + head * 128..4096 + (head + 1) * 128];
            let time = rates[head + 32] + bias[head];
            let factor = (decay[head] * (time.max(0.0) + (-time.abs()).exp().ln_1p())).exp();
            let result = delta(matrix, query, key, value, factor, sigmoid(rates[head]));
            let gate = &projected[8192 + head * 128..];
            output.extend(
                normalize(&result, &scale, EPSILON)
                    .iter()
                    .zip(gate)
                    .map(|(value, &gate)| value * sigmoid(gate)),
            );
        }
        self.project(&format!("{prefix}.ssm_out"), &output)
    }

    fn index(&mut self, prefix: &str, input: &[f32], layer: usize) -> Result<usize> {
        let length = self.session.position + 1;
        let key = self.project(&format!("{prefix}.indexer.k_proj"), input)?;
        let sum = self
            .session
            .state(self.store, &format!("{prefix}/index"), 128)?;
        add(sum, &key);
        if length.is_multiple_of(BLOCK) {
            let mean: Vec<_> = sum.iter().map(|value| value / BLOCK as f32).collect();
            sum.fill(0.0);
            let mut key = normalize(
                &mean,
                &self.values(&format!("{prefix}.indexer.k_norm.weight"))?,
                EPSILON,
            );
            rotate(&mut key, 128, 64, length - BLOCK, 1e7);
            self.session.block_key(self.store, layer, &key)?;
        }
        if length / BLOCK <= TOP {
            return Ok(length);
        }
        let mut query = groups(
            &self.project(&format!("{prefix}.indexer.q_proj"), input)?,
            &self.values(&format!("{prefix}.indexer.q_norm.weight"))?,
            128,
        );
        rotate(&mut query, 128, 64, length - 1, 1e7);
        self.session.select(self.store, layer, &query)
    }

    fn attention(&mut self, prefix: &str, input: &[f32], layer: usize) -> Result<Vec<f32>> {
        let combined = self.project(&format!("{prefix}.attn_q"), input)?;
        let queries: Vec<_> = combined
            .chunks_exact(512)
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
            rotate(values, 256, 64, self.session.position, 1e7);
        }
        row.extend(self.project(&format!("{prefix}.attn_v"), input)?);
        self.session.append(self.store, layer, &row)?;
        let length = self.index(prefix, input, layer)?;
        let mut result =
            self.work
                .attention(&query, &self.session.history[layer], length, 2, 256)?;
        for (output, head) in result.chunks_exact_mut(256).zip(combined.chunks_exact(512)) {
            for (value, &gate) in output.iter_mut().zip(&head[256..]) {
                *value *= sigmoid(gate);
            }
        }
        self.project(&format!("{prefix}.attn_output"), &result)
    }

    fn expert(&mut self, prefix: &str, input: &[f32], index: Option<usize>) -> Result<Vec<f32>> {
        let suffix = if index.is_some() { "exps" } else { "shexp" };
        let mut apply = |name: &str, values: &[f32]| {
            self.archive.project(
                self.store,
                self.work,
                &format!("{prefix}.ffn_{name}_{suffix}"),
                values,
                index,
            )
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

    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let mut hidden = self
            .archive
            .read(self.store, "token_embd.weight", token as usize, 1)?
            .repeat(4);
        let mut attention_layer = 0;
        for layer in 0..40 {
            let prefix = format!("blk.{layer}");
            if layer == 1 {
                self.embed_history(&mut hidden, token)?;
            }
            let (input, inject) = self.mix(&format!("{prefix}.hc_attn"), &hidden, true)?;
            let result = if self.archive.metadata["attention.recurrent_layers"][layer] != 0 {
                self.recurrent(&prefix, &input)?
            } else {
                let output = self.attention(&prefix, &input, attention_layer)?;
                attention_layer += 1;
                output
            };
            residual(&mut hidden, &inject, &result);
            let (input, inject) = self.mix(&format!("{prefix}.hc_ffn"), &hidden, true)?;
            residual(&mut hidden, &inject, &self.experts(&prefix, &input)?);
        }
        Ok(hidden)
    }

    pub fn logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        let (output, _) = self.mix("output_hc", hidden, false)?;
        self.project("output", &output)
    }
}

fn residual(hidden: &mut [f32], inject: &[f32], result: &[f32]) {
    for (stream, gain) in hidden.chunks_exact_mut(HIDDEN).zip(inject) {
        for (value, update) in stream.iter_mut().zip(result) {
            *value += gain * update;
        }
    }
}

fn delta(
    matrix: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    decay: f32,
    beta: f32,
) -> Vec<f32> {
    let width = value.len();
    let query_scale = ((dot(query, query) + EPSILON) * width as f32)
        .sqrt()
        .recip();
    let key_scale = (dot(key, key) + EPSILON).sqrt().recip();
    let mut error = value.to_vec();
    for (row, component) in matrix.chunks_exact_mut(width).zip(key) {
        for (difference, entry) in error.iter_mut().zip(row) {
            *entry *= decay;
            *difference -= *entry * component * key_scale;
        }
    }
    let mut result = vec![0.0; width];
    for (index, row) in matrix.chunks_exact_mut(width).enumerate() {
        for column in 0..width {
            row[column] += key[index] * key_scale * beta * error[column];
            result[column] += query[index] * query_scale * row[column];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrent_prediction_error() {
        let mut state = [1.0, 2.0, 3.0, 4.0];
        let output = delta(&mut state, &[1.0, 0.0], &[1.0, 0.0], &[2.5, 3.0], 0.5, 0.25);
        for (actual, expected) in state.iter().zip([1.0, 1.5, 1.5, 2.0]) {
            assert!((actual - expected).abs() < 1e-5);
        }
        assert!((output[1] - 1.5 / 2.0_f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn dilated_history_uses_three_token_spacing() {
        let mut history = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let output = convolution(&[10.0], &mut history, &[1.0, 2.0, 3.0, 4.0], 3);
        assert_eq!(output, [70.0]);
        assert_eq!(history, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
    }
}
