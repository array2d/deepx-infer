use crate::nn::functional::rms_norm;

pub struct RMSNorm {
    pub weight: Vec<f32>,
    pub epsilon: f32,
}

impl RMSNorm {
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        rms_norm(input, &self.weight, self.epsilon)
    }
}
