use super::{EPSILON, Execution, dot};
use crate::computation::activation::{normalize, sigmoid};
use anyhow::Result;
pub(super) fn convolution(
    input: &[f32],
    history: &mut [f32],
    weight: &[f32],
    dilation: usize,
) -> Vec<f32> {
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

impl Execution<'_> {
    pub(super) fn recurrent(&mut self, prefix: &str, input: &[f32]) -> Result<Vec<f32>> {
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
        for (head, matrix) in state.as_chunks_mut::<16384>().0.iter_mut().enumerate() {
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
