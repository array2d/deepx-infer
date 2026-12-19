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
    pub reversible_cache: bool,
}

pub struct Execution<'a> {
    pub weights: &'a Weights,
    pub store: &'a mut Store,
    pub work: &'a mut Workspace,
    pub session: &'a mut Session,
    pub configuration: &'a crate::inference::configuration::Configuration,
}

pub struct DraftHistory {
    pub(crate) pages: super::activation::DeviceHistory,
    pub(crate) ready_at: usize,
}

pub struct DraftRequest<'a> {
    pub history: &'a DraftHistory,
    pub anchor: u32,
    pub position: usize,
    pub candidates: &'a mut [u32],
    pub proposed: &'a mut usize,
    pub conditional_acceptance: &'a mut [f32],
}

pub struct TokenBlock<'a> {
    pub session: &'a mut Session,
    pub configuration: &'a crate::inference::configuration::Configuration,
    pub tokens: &'a [u32],
    pub score_from: usize,
    pub(crate) remaining_prompt: usize,
    pub(crate) draft_history: &'a mut Option<DraftHistory>,
}

impl TokenBlock<'_> {
    fn positions(&self) -> std::ops::Range<usize> {
        let start = self.session.position();
        start..start + self.tokens.len()
    }
}

unsafe extern "C" {
    pub(crate) fn select_greedy_tokens(
        logits: *const f32,
        tokens: *mut u32,
        scored: i32,
        vocabulary: i32,
    ) -> i32;
}

pub(crate) fn greedy_batch(blocks: &[TokenBlock<'_>]) -> bool {
    blocks
        .iter()
        .filter(|block| block.score_from < block.tokens.len())
        .all(|block| block.configuration.greedy())
}

pub enum Logits<'a> {
    Owned(Vec<f32>),
    Device(
        &'a mut crate::inference::DeviceSampling,
        &'a mut crate::storage::cuda_memory::DeviceBuffer,
        usize,
    ),
    Mapped(&'a mut [f32]),
    Greedy(&'a [u32]),
}

pub trait TransformerDecoder {
    fn plan(&self) -> Plan;

    fn propose(&mut self, _: &mut Store, _: &Weights, _: &mut [DraftRequest<'_>]) -> Result<()> {
        anyhow::bail!("draft history requires a proposal model")
    }

    fn forward<'a>(
        &'a mut self,
        store: &mut Store,
        weights: &Weights,
        work: &'a mut Workspace,
        blocks: &mut [TokenBlock<'_>],
    ) -> Result<Logits<'a>>;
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
            Self::DenseQwen(parameters) => parameters.load(store, weights)?,
            Self::Qwen4(parameters) => parameters,
        })
    }
}
