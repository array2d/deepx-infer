use crate::{storage::Store, weight::Weights};
use anyhow::Result;

pub struct Embedding(pub &'static str);

impl Embedding {
    pub fn forward(&self, store: &mut Store, weights: &Weights, index: usize) -> Result<Vec<f32>> {
        weights.read(store, self.0, index, 1)
    }
}
