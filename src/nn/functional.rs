pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    assert_eq!(input.len(), weight.len());
    let scale = (input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32
        + epsilon)
        .sqrt()
        .recip();
    input
        .iter()
        .zip(weight)
        .map(|(value, gain)| value * scale * gain)
        .collect()
}

pub fn rotate(values: &mut [f32], width: usize, rotary: usize, position: usize, theta: f32) {
    let frequencies =
        (0..rotary / 2).map(|index| (theta as f64).powf(-((index * 2) as f64) / rotary as f64));
    rotate_frequencies(values, width, position, frequencies, 1.0);
}

pub fn rotate_frequencies(
    values: &mut [f32],
    width: usize,
    position: usize,
    frequencies: impl ExactSizeIterator<Item = f64>,
    scale: f32,
) {
    let half = frequencies.len();
    for (index, frequency) in frequencies.enumerate() {
        let (sine, cosine) = (position as f64 * frequency).sin_cos();
        let (sine, cosine) = (sine as f32 * scale, cosine as f32 * scale);
        for head in values.chunks_exact_mut(width) {
            let left = head[index];
            let right = head[index + half];
            head[index] = left * cosine - right * sine;
            head[index + half] = right * cosine + left * sine;
        }
    }
}

pub fn add(destination: &mut [f32], other: &[f32]) {
    assert_eq!(destination.len(), other.len());
    for (value, delta) in destination.iter_mut().zip(other) {
        *value += delta;
    }
}

pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

pub fn gated(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&value, factor)| silu(value) * factor)
        .collect()
}
