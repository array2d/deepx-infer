pub mod chat;
pub mod configuration;
mod sampling;
use crate::{
    catalog::Catalog,
    inference::chat::Message,
    nn::{
        MultiheadAttention, TransformerDecoder, Workspace,
        modules::transformer::{Execution, Plan},
    },
    storage::{
        Store,
        session::{CacheActivity, Session},
    },
    weight::Weights,
};
use anyhow::{Context, Result, ensure};
use configuration::{Configuration, InferenceStore};
use sampling::Sampler;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Engine {
    decoder: Box<dyn TransformerDecoder>,
    plan: Plan,
    tokenizer: Tokenizer,
    weights: Weights,
    store: InferenceStore,
    work: Workspace,
    attention: MultiheadAttention,
}

pub struct Prompt {
    started: Instant,
    session: Session,
    input: Vec<u32>,
    configuration: Configuration,
}

impl Engine {
    pub fn load(mut store: Store) -> Result<Self> {
        let (
            Catalog {
                architecture,
                weights,
            },
            tokenizer,
        ) = Catalog::load(&mut store)?;
        let decoder = architecture.load(&mut store, &weights)?;
        let plan = decoder.plan();
        let work = Workspace::new(plan.maximum)?;
        let attention = MultiheadAttention::new(plan.head_width)?;
        Ok(Self {
            decoder,
            plan,
            work,
            attention,
            tokenizer,
            weights,
            store: InferenceStore::open(store)?,
        })
    }

    pub fn configuration(&mut self) -> Result<Configuration> {
        self.store.load()
    }

    pub fn chat(
        &mut self,
        name: &str,
        messages: &[Message],
        configuration: Configuration,
    ) -> Result<Prompt> {
        let prompt = self.plan.template.render(messages, &configuration)?;
        self.prepare(name, &prompt, configuration)
    }

    pub fn prepare(
        &mut self,
        name: &str,
        prompt: &str,
        configuration: Configuration,
    ) -> Result<Prompt> {
        configuration.validate()?;
        let count = configuration.maximum_new_tokens;
        let started = Instant::now();
        let encoded = self
            .tokenizer
            .encode(prompt, false)
            .map_err(anyhow::Error::from_boxed)?;
        let input = encoded.get_ids();
        let capacity = input.len().checked_add(count).context("context overflow")?;
        ensure!(
            !input.is_empty()
                && capacity <= self.plan.context.min(configuration.maximum_context_tokens)
                && input
                    .iter()
                    .all(|&token| (token as usize) < self.plan.vocabulary),
            "invalid prompt or context length"
        );

        let session = Session::start(
            self.store.storage(),
            name,
            input,
            capacity,
            self.plan.layout,
            configuration.reuse_prompt,
        )?;
        Ok(Prompt {
            started,
            session,
            input: input.to_vec(),
            configuration,
        })
    }

    pub fn generate(
        &mut self,
        prompt: Prompt,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Generation> {
        let Prompt {
            started,
            mut session,
            input,
            configuration,
        } = prompt;
        let count = configuration.maximum_new_tokens;
        let mut sampler = Sampler::new(&configuration, &input);
        let cached = session.position();
        let mut execution = Execution {
            store: self.store.storage(),
            weights: &self.weights,
            work: &mut self.work,
            attention: &self.attention,
            session: &mut session,
            configuration: &configuration,
        };
        for &token in &input[cached..input.len() - 1] {
            self.decoder.forward(&mut execution, token)?;
            execution.session.advance(token);
        }
        let mut token = input[input.len() - 1];
        let mut tokens = Vec::new();
        let mut stream = self.tokenizer.decode_stream(true);
        let mut text = String::new();
        let mut stopped = false;
        let mut first_sample = None;
        for _ in 0..count {
            let hidden = self.decoder.forward(&mut execution, token)?;
            execution.session.advance(token);
            let mut logits = self.decoder.logits(&mut execution, &hidden)?;
            token = sampler.draw(&mut logits)?;
            first_sample.get_or_insert_with(Instant::now);
            tokens.push(token);
            if self.plan.stops.contains(&token) {
                stopped = true;
                break;
            }
            if let Some(piece) = stream.step(token).map_err(anyhow::Error::from_boxed)? {
                emit(&piece)?;
                text.push_str(&piece);
            }
        }
        let first_sample = first_sample.unwrap();
        let first_token_seconds = first_sample.duration_since(started).as_secs_f64();
        let decode_tokens_per_second = (tokens.len() > 1)
            .then(|| (tokens.len() - 1) as f64 / first_sample.elapsed().as_secs_f64());
        let key_value_cache = session.commit(self.store.storage())?;
        Ok(Generation {
            tokens,
            text,
            prompt_tokens: input.len(),
            cached,
            stopped,
            decode_tokens_per_second,
            first_token_seconds,
            key_value_cache,
        })
    }
}

#[derive(serde::Serialize)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub cached: usize,
    pub stopped: bool,
    pub key_value_cache: CacheActivity,
    pub first_token_seconds: f64,
    pub decode_tokens_per_second: Option<f64>,
}

impl Generation {
    pub fn finish_reason(&self) -> &'static str {
        if self.stopped { "stop" } else { "length" }
    }
}
