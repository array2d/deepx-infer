pub fn normalize(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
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
    for index in 0..rotary / 2 {
        let angle = position as f64 / (theta as f64).powf((index * 2) as f64 / rotary as f64);
        let (sine, cosine) = angle.sin_cos();
        for head in values.chunks_exact_mut(width) {
            let left = head[index];
            let right = head[index + rotary / 2];
            head[index] = left * cosine as f32 - right * sine as f32;
            head[index + rotary / 2] = right * cosine as f32 + left * sine as f32;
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

pub fn gated(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&value, factor)| value * sigmoid(value) * factor)
        .collect()
}
