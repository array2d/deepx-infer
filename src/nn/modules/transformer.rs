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
    pub speculative: bool,
}

pub struct Execution<'a> {
    pub weights: &'a Weights,
    pub store: &'a mut Store,
    pub work: &'a mut Workspace,
    pub session: &'a mut Session,
    pub configuration: &'a crate::inference::configuration::Configuration,
}

pub struct TokenBlock<'a> {
    pub session: &'a mut Session,
    pub configuration: &'a crate::inference::configuration::Configuration,
    pub tokens: Vec<u32>,
    pub score_from: usize,
    pub(crate) draft_limit: usize,
    pub(crate) draft_history: &'a mut Option<dense_qwen::dflash2::History>,
}

impl TokenBlock<'_> {
    fn positions(&self) -> std::ops::Range<usize> {
        let start = self.session.position();
        start..start + self.tokens.len()
    }
}

pub enum Logits<'a> {
    Owned(Vec<f32>),
    Mapped(&'a mut [f32]),
    Greedy(&'a [u32]),
}

pub trait TransformerDecoder {
    fn plan(&self) -> Plan;
    fn forward(
        &mut self,
        store: &mut Store,
        weights: &Weights,
        work: &mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Logits<'_>>;
}

impl Architecture {
    pub fn load(
        self,
        store: &mut Store,
        weights: &Weights,
        context: usize,
    ) -> Result<Box<dyn TransformerDecoder>> {
        if !matches!(self, Self::DeepSeekV41) {
            super::linear::float8::detect_current(store)?;
        }
        Ok(match self {
            Self::DeepSeekV41 => Box::new(deepseek::text::Decoder::with_context(store, context)?),
            Self::DenseQwen(parameters) => {
                Box::new(dense_qwen::DenseQwen::load(store, weights, parameters)?)
            }
            Self::Qwen4(parameters) => parameters,
        })
    }
}
