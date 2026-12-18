pub mod deepseek;
pub mod dense_qwen;
pub mod qwen4;

use crate::{
    inference::chat,
    nn::Workspace,
    storage::{
        Store,
        session::{Layout, Session},
    },
    weight::Weights,
};
use anyhow::Result;

#[derive(serde::Serialize, serde::Deserialize)]
pub enum Architecture {
    DeepSeekV41,
    DenseQwen(dense_qwen::Parameters),
    Qwen4(Box<qwen4::Parameters>),
}

pub struct Plan {
    pub context: usize,
    pub vocabulary: usize,
    pub stops: Vec<u32>,
    pub layout: Layout,
    pub template: chat::Template,
    pub maximum: usize,
}

pub struct Execution<'a> {
    pub weights: &'a Weights,
    pub store: &'a mut Store,
    pub work: &'a mut Workspace,
    pub session: &'a mut Session,
    pub configuration: &'a crate::inference::configuration::Configuration,
}

pub trait TransformerDecoder {
    fn plan(&self) -> Plan;
    fn forward(&mut self, execution: &mut Execution<'_>, token: u32) -> Result<Vec<f32>>;
    fn logits(&self, execution: &mut Execution<'_>, hidden: &[f32]) -> Result<Vec<f32>>;
}

impl Architecture {
    pub fn load(self, store: &mut Store, weights: &Weights) -> Result<Box<dyn TransformerDecoder>> {
        Ok(match self {
            Self::DeepSeekV41 => Box::new(deepseek::text::Decoder::load(store)?),
            Self::DenseQwen(parameters) => {
                Box::new(dense_qwen::DenseQwen::load(store, weights, parameters)?)
            }
            Self::Qwen4(parameters) => parameters,
        })
    }
}
