pub mod sampling;
use crate::{
    catalog::Catalog,
    computation::Workspace,
    model::{Decoder, Execution, Plan, chat::Message},
    storage::{Store, session::Session},
    weight::Weights,
};
use anyhow::{Context, Result, ensure};
use sampling::Sampler;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Engine {
    decoder: Box<dyn Decoder>,
    plan: Plan,
    tokenizer: Tokenizer,
    weights: Weights,
    store: Store,
    work: Workspace,
}

pub struct Prompt {
    session: Session,
    input: Vec<u32>,
    count: usize,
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
        let work = Workspace::new(plan.maximum, plan.head_width)?;
        Ok(Self {
            decoder,
            plan,
            work,
            tokenizer,
            weights,
            store,
        })
    }

    pub fn chat(&mut self, name: &str, messages: &[Message], count: usize) -> Result<Prompt> {
        self.prepare(name, &self.plan.template.render(messages)?, count)
    }

    pub fn prepare(&mut self, name: &str, prompt: &str, count: usize) -> Result<Prompt> {
        let encoded = self
            .tokenizer
            .encode(prompt, false)
            .map_err(anyhow::Error::from_boxed)?;
        let input = encoded.get_ids();
        let capacity = input.len().checked_add(count).context("context overflow")?;
        ensure!(
            !input.is_empty()
                && count > 0
                && capacity <= self.plan.context
                && input
                    .iter()
                    .all(|&token| (token as usize) < self.plan.vocabulary),
            "invalid prompt or context length"
        );

        let session = Session::start(&mut self.store, name, input, capacity, self.plan.layout)?;
        Ok(Prompt {
            session,
            input: input.to_vec(),
            count,
        })
    }

    pub fn generate(
        &mut self,
        prompt: Prompt,
        mut sampler: Sampler,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Generation> {
        let Prompt {
            mut session,
            input,
            count,
        } = prompt;
        let cached = session.position();
        let mut execution = Execution {
            store: &mut self.store,
            weights: &self.weights,
            work: &mut self.work,
            session: &mut session,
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
            let logits = self.decoder.logits(&mut execution, &hidden)?;
            token = sampler.draw(&logits)?;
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
        let decode_tokens_per_second = (tokens.len() > 1)
            .then(|| (tokens.len() - 1) as f64 / first_sample.unwrap().elapsed().as_secs_f64());
        session.commit(&mut self.store)?;
        Ok(Generation {
            tokens,
            text,
            prompt_tokens: input.len(),
            cached,
            stopped,
            decode_tokens_per_second,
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
    pub decode_tokens_per_second: Option<f64>,
}

impl Generation {
    pub fn finish_reason(&self) -> &'static str {
        if self.stopped { "stop" } else { "length" }
    }
}
