pub mod chat;
pub mod configuration;
mod sampling;
mod speculation;
use crate::{
    catalog::Catalog,
    inference::chat::Message,
    nn::{
        TransformerDecoder, Workspace,
        modules::transformer::{Plan, TokenBlock},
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
use speculation::DecodingActivity;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Engine {
    decoder: Box<dyn TransformerDecoder>,
    plan: Plan,
    tokenizer: Tokenizer,
    weights: Weights,
    store: InferenceStore,
    work: Workspace,
}

pub struct Prompt {
    started: Instant,
    first_sample: Option<Instant>,
    pub(crate) session: Session,
    history: Vec<u32>,
    prompt_tokens: usize,
    cached: usize,
    configuration: Configuration,
    sampler: Sampler,
    pub(crate) text: String,
    pending: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    stopped: bool,
    activity: DecodingActivity,
    draft_history: Option<crate::nn::modules::transformer::dense_qwen::dflash2::History>,
}

impl Prompt {
    pub(crate) fn done(&self) -> bool {
        self.stopped
            || self.history.len() - self.prompt_tokens == self.configuration.maximum_new_tokens
    }

    fn block(&mut self, batch: usize) -> TokenBlock<'_> {
        self.activity.iterations += 1;
        self.activity.peak_batch_requests = self.activity.peak_batch_requests.max(batch);
        let position = self.session.position();
        let end = speculation::prefill_end(
            position,
            &self.history,
            self.session.prior_tokens(),
            &self.configuration,
        );
        let mut tokens = self.history[position..end].to_vec();
        let score_from = tokens.len() - usize::from(end == self.history.len());
        let mut draft_limit = 0;
        if position + 1 == self.history.len() {
            let remaining =
                self.configuration.maximum_new_tokens - (self.history.len() - self.prompt_tokens);
            let limit = self.configuration.speculative_tokens.min(remaining - 1);
            let (draft, from_session) = speculation::propose(
                &self.history,
                self.session.prior_tokens(),
                self.configuration.matching_tokens,
                limit,
            );
            if draft.is_empty() {
                draft_limit = limit;
            } else {
                self.activity.session_proposals += usize::from(from_session) * draft.len();
                tokens.extend_from_slice(draft);
                self.session.begin_verification();
            }
        }
        TokenBlock {
            session: &mut self.session,
            configuration: &self.configuration,
            tokens,
            score_from,
            draft_limit,
            draft_history: &mut self.draft_history,
        }
    }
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
        Ok(Self {
            decoder,
            plan,
            work,
            tokenizer,
            weights,
            store: InferenceStore::open(store)?,
        })
    }

    pub(crate) fn release(&mut self, name: &str) -> Result<()> {
        crate::storage::session::release(self.store.storage(), name)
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
        ensure!(
            configuration.speculative_tokens == 0 || self.plan.speculative,
            "speculation requires a decoder with reversible cache state"
        );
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
            first_sample: None,
            cached: session.position(),
            session,
            history: input.to_vec(),
            prompt_tokens: input.len(),
            sampler: Sampler::new(&configuration, input),
            configuration,
            text: String::new(),
            pending: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            stopped: false,
            activity: DecodingActivity::default(),
            draft_history: None,
        })
    }

    pub(crate) fn step(&mut self, prompts: &mut [Prompt]) -> Result<()> {
        #[cfg(feature = "inference-profile")]
        let start_time = crate::inference_profile::begin();
        let batch = prompts.len();
        let mut blocks = prompts
            .iter_mut()
            .map(|prompt| prompt.block(batch))
            .collect::<Vec<_>>();
        let mut logits = self.decoder.forward(
            self.store.storage(),
            &self.weights,
            &mut self.work,
            &mut blocks,
        )?;
        let positions = blocks
            .into_iter()
            .map(|block| (block.tokens, block.score_from, block.draft_limit))
            .collect::<Vec<_>>();
        #[cfg(feature = "inference-profile")]
        let evaluated = positions.iter().map(|(tokens, _, _)| tokens.len()).sum();
        let expected: usize = positions
            .iter()
            .map(|(tokens, start, _)| tokens.len() - start)
            .sum();
        ensure!(
            logits.len() == self.plan.vocabulary * expected,
            "unexpected logits"
        );
        let mut scores = logits.chunks_exact_mut(self.plan.vocabulary);
        for (prompt, (tokens, start, draft_limit)) in prompts.iter_mut().zip(positions) {
            let count = tokens.len() - start;
            let proposed = count.saturating_sub(1);
            prompt.activity.proposed_tokens += proposed;
            if draft_limit != 0 {
                prompt.activity.model_proposals += proposed;
            }
            let mut rows = scores.by_ref().take(count);
            let mut consumed = 0;
            for (index, row) in rows.by_ref().enumerate() {
                let token = prompt.sampler.draw(row)?;
                prompt.first_sample.get_or_insert_with(Instant::now);
                prompt.history.push(token);
                consumed += 1;
                let accepted = tokens.get(start + index + 1) == Some(&token);
                prompt.activity.accepted_tokens += usize::from(accepted);
                prompt.activity.model_accepted_tokens += usize::from(accepted && draft_limit != 0);
                if self.plan.stops.contains(&token) {
                    prompt.stopped = true;
                    break;
                }
                if let Some(piece) = tokenizers::tokenizer::step_decode_stream(
                    &self.tokenizer,
                    vec![token],
                    true,
                    &mut prompt.pending,
                    &mut prompt.prefix,
                    &mut prompt.prefix_index,
                )
                .map_err(anyhow::Error::from_boxed)?
                {
                    prompt.text.push_str(&piece);
                }
                if !accepted {
                    break;
                }
            }
            rows.for_each(drop);
            if count > 1 {
                measure!("accept");
                prompt.session.accept(
                    self.store.storage(),
                    prompt.session.position() - count + consumed,
                )?;
            }
            prompt.session.publish_completed(self.store.storage())?;
        }
        #[cfg(feature = "inference-profile")]
        crate::inference_profile::finish(start_time, batch, evaluated, expected);
        Ok(())
    }

    pub(crate) fn finish(&mut self, mut prompt: Prompt) -> Result<Generation> {
        let first = prompt.first_sample.unwrap();
        let tokens = prompt.history.split_off(prompt.prompt_tokens);
        let decode_tokens_per_second =
            (tokens.len() > 1).then(|| (tokens.len() - 1) as f64 / first.elapsed().as_secs_f64());
        let key_value_cache = prompt.session.commit(self.store.storage())?;
        Ok(Generation {
            tokens,
            text: prompt.text,
            prompt_tokens: prompt.prompt_tokens,
            cached: prompt.cached,
            stopped: prompt.stopped,
            decode_tokens_per_second,
            first_token_seconds: first.duration_since(prompt.started).as_secs_f64(),
            key_value_cache,
            decoding: prompt.activity,
        })
    }

    pub fn generate(
        &mut self,
        mut prompt: Prompt,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Generation> {
        while !prompt.done() {
            let offset = prompt.text.len();
            self.step(std::slice::from_mut(&mut prompt))?;
            if prompt.text.len() > offset {
                emit(&prompt.text[offset..])?;
            }
        }
        self.finish(prompt)
    }
}

#[derive(serde::Serialize)]
pub struct Generation {
    pub decoding: DecodingActivity,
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
