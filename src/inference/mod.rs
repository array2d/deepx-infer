pub mod chat;
#[cfg(test)]
mod chunked_prefill;
pub mod configuration;
mod grammar;
mod sampling;
mod speculation;
use crate::{
    catalog::Catalog,
    inference::chat::Message,
    nn::{
        TransformerDecoder, Workspace,
        modules::transformer::{Logits, Plan, TokenBlock},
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
    vocabulary: grammar::Vocabulary,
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

    pub(crate) fn maximum_requests(&self) -> usize {
        self.configuration.maximum_requests
    }

    fn demand(&self) -> usize {
        let position = self.session.position();
        if position + 1 == self.history.len() {
            let remaining =
                self.configuration.maximum_new_tokens - (self.history.len() - self.prompt_tokens);
            remaining.min(1 + self.configuration.speculative_tokens)
        } else {
            speculation::prefill_demand(
                position,
                &self.history,
                self.session.prior_tokens(),
                &self.configuration,
            )
        }
    }

    fn block(&mut self, batch: usize, allowance: usize) -> TokenBlock<'_> {
        self.activity.iterations += 1;
        self.activity.peak_batch_requests = self.activity.peak_batch_requests.max(batch);
        let position = self.session.position();
        let end = (position + allowance).min(self.history.len());
        let mut tokens = self.history[position..end].to_vec();
        let score_from = tokens.len() - usize::from(end == self.history.len());
        let mut draft_limit = 0;
        if position + 1 == self.history.len() {
            let limit = allowance - 1;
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

fn distribute(allowances: &mut [usize], mut budget: usize) {
    assert!(budget >= allowances.len());
    if allowances.iter().sum::<usize>() <= budget {
        return;
    }
    let mut indices: [usize; configuration::BATCH_LIMIT] = std::array::from_fn(|index| index);
    let order = &mut indices[..allowances.len()];
    order.sort_unstable_by_key(|&index| (allowances[index], index));
    for (rank, &index) in order.iter().enumerate() {
        let share = budget / (allowances.len() - rank);
        allowances[index] = allowances[index].min(share);
        budget -= allowances[index];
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
        let mut store = InferenceStore::open(store)?;
        let context = store.load()?.maximum_context_tokens;
        let decoder = architecture.load(store.storage(), &weights, context)?;
        Self::from_decoder(store, weights, tokenizer, decoder)
    }

    fn from_decoder(
        store: InferenceStore,
        weights: Weights,
        tokenizer: Tokenizer,
        decoder: Box<dyn TransformerDecoder>,
    ) -> Result<Self> {
        let plan = decoder.plan();
        let work = Workspace::new(plan.maximum)?;
        Ok(Self {
            decoder,
            plan,
            work,
            tokenizer,
            vocabulary: grammar::Vocabulary::default(),
            weights,
            store,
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
        let started = Instant::now();
        let encoded = self
            .tokenizer
            .encode(prompt, false)
            .map_err(anyhow::Error::from_boxed)?;
        self.prepare_tokens(name, encoded.get_ids(), configuration, started)
    }

    fn prepare_tokens(
        &mut self,
        name: &str,
        input: &[u32],
        configuration: Configuration,
        started: Instant,
    ) -> Result<Prompt> {
        configuration.validate()?;
        ensure!(
            configuration.speculative_tokens == 0 || self.plan.speculative,
            "speculation requires a decoder with reversible cache state"
        );
        let count = configuration.maximum_new_tokens;
        let capacity = input.len().checked_add(count).context("context overflow")?;
        ensure!(
            !input.is_empty()
                && capacity <= self.plan.context.min(configuration.maximum_context_tokens)
                && input
                    .iter()
                    .all(|&token| (token as usize) < self.plan.vocabulary),
            "invalid prompt or context length"
        );

        let grammar = self
            .vocabulary
            .grammar(&configuration, &self.tokenizer, &self.plan)?;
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
            sampler: Sampler::new(&configuration, input, grammar),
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
        #[cfg(feature = "inference-profile")]
        let decoding = prompts
            .iter()
            .filter(|p| p.history.len() > p.prompt_tokens)
            .count();
        let mut blocks = {
            measure!("schedule");
            let mut limits = [0; configuration::BATCH_LIMIT];
            let allowances = &mut limits[..batch];
            let mut budget = usize::MAX;
            for (prompt, limit) in prompts.iter().zip(allowances.iter_mut()) {
                *limit = prompt.demand();
                budget = budget.min(prompt.configuration.maximum_batch_tokens);
            }
            distribute(allowances, budget);
            prompts
                .iter_mut()
                .zip(allowances.iter().copied())
                .map(|(prompt, allowance)| prompt.block(batch, allowance))
                .collect::<Vec<_>>()
        };
        let mut logits = {
            measure!("forward");
            self.decoder.forward(
                self.store.storage(),
                &self.weights,
                &mut self.work,
                &mut blocks,
            )?
        };
        #[cfg(feature = "inference-profile")]
        let evaluated = blocks.iter().map(|block| block.tokens.len()).sum::<usize>();
        #[cfg(feature = "inference-profile")]
        let verification = blocks
            .iter()
            .map(|block| (block.tokens.len() - block.score_from).saturating_sub(1))
            .sum();
        let positions = blocks
            .into_iter()
            .map(|block| (block.tokens, block.score_from, block.draft_limit))
            .collect::<Vec<_>>();
        let expected: usize = positions
            .iter()
            .map(|(tokens, start, _)| tokens.len() - start)
            .sum();
        let vocabulary = self.plan.vocabulary;
        ensure!(
            match &logits {
                Logits::Owned(values) => values.len() == vocabulary * expected,
                Logits::Mapped(values) => values.len() == vocabulary * expected,
                Logits::Greedy(tokens) => tokens.len() == expected,
            },
            "unexpected decoder output"
        );
        let mut offset = 0;
        for (prompt, (tokens, start, draft_limit)) in prompts.iter_mut().zip(positions) {
            let count = tokens.len() - start;
            let proposed = count.saturating_sub(1);
            prompt.activity.proposed_tokens += proposed;
            if draft_limit != 0 {
                prompt.activity.model_proposals += proposed;
            }
            let first = offset;
            offset += count;
            let mut consumed = 0;
            for index in 0..count {
                let token = {
                    measure!("sample");
                    prompt
                        .sampler
                        .draw_at(&mut logits, first + index, vocabulary)?
                };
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
                if let Some(grammar) = &mut prompt.sampler.grammar {
                    grammar.append(&self.vocabulary, token, &mut prompt.text);
                } else if let Some(piece) = tokenizers::tokenizer::step_decode_stream(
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
            if count > 1 {
                measure!("accept");
                prompt
                    .session
                    .accept(prompt.session.position() - count + consumed);
            }
            measure!("publish_cache");
            prompt.session.publish_completed(self.store.storage())?;
        }
        #[cfg(feature = "inference-profile")]
        crate::inference_profile::finish(
            start_time,
            batch,
            evaluated,
            expected,
            decoding,
            verification,
        );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an isolated benchmark on a published model"]
    fn fixed_batch_throughput() -> Result<()> {
        let path = std::env::var("INKSTONE_BENCHMARK_STORE")?;
        let mut engine = Engine::load(Store::open(std::path::Path::new(&path))?)?;
        let run = rand::random::<u64>();
        for batch in [1, 4, 8, 9, 16, 24, 32] {
            for trial in 0..4 {
                let names: Vec<_> = (0..batch)
                    .map(|index| format!("throughput-{run}-{batch}-{trial}-{index}"))
                    .collect();
                let result = fixed_batch(&mut engine, &names, trial);
                for name in &names {
                    engine.release(name)?;
                }
                result?;
            }
        }
        Ok(())
    }

    fn fixed_batch(engine: &mut Engine, names: &[String], trial: usize) -> Result<()> {
        let batch = names.len();
        let mut prompts = Vec::new();
        for (index, name) in names.iter().enumerate() {
            let mut configuration = engine.configuration()?;
            configuration.maximum_requests = batch;
            configuration.maximum_batch_tokens = batch;
            configuration.prefill_chunk = 1;
            configuration.maximum_new_tokens = 16;
            configuration.speculative_tokens = 0;
            configuration.reuse_prompt = false;
            ensure!(configuration.greedy(), "greedy benchmark required");
            let message = serde_json::from_value(serde_json::json!({
                "role":"user",
                "content":format!("从 {} 开始连续列出一百个整数，用逗号分隔。",11 + index)
            }))?;
            prompts.push(engine.chat(name, &[message], configuration)?);
        }
        let length = prompts[0].prompt_tokens;
        ensure!(
            prompts
                .iter()
                .all(|p| p.cached == 0 && p.prompt_tokens == length),
            "expected equal fresh prompts"
        );
        let start = Instant::now();
        for _ in 0..length {
            engine.step(&mut prompts)?;
        }
        let first = Instant::now();
        for _ in 1..16 {
            ensure!(prompts.iter().all(|p| !p.done()), "unexpected early stop");
            engine.step(&mut prompts)?;
        }
        let end = Instant::now();
        let tokens = prompts
            .into_iter()
            .map(|mut p| p.history.split_off(length))
            .collect::<Vec<_>>();
        ensure!(tokens.iter().all(|row| row.len() == 16), "incomplete batch");
        let report = serde_json::json!({
            "batch":batch, "trial":trial, "tokens":tokens, "prompt_tokens":length,
            "first_seconds":(first-start).as_secs_f64(),
            "decode_tokens_per_second": (batch*15) as f64 / (end-first).as_secs_f64(),
            "tokens_per_second": (batch*16) as f64 / (end-start).as_secs_f64()
        });
        println!("batch-throughput {report}");
        Ok(())
    }

    #[test]
    fn mixed_batches_reserve_decode_and_share_prefill_capacity() {
        for (mut requests, budget, expected) in [
            ([32, 1, 32, 1], 8, [3, 1, 3, 1]),
            ([1, 1, 32, 5], 12, [1, 1, 5, 5]),
            ([9, 8, 1, 1], 4, [1, 1, 1, 1]),
            ([4, 1, 3, 2], 32, [4, 1, 3, 2]),
        ] {
            distribute(&mut requests, budget);
            assert_eq!(requests, expected);
        }
        for count in 1..=configuration::BATCH_LIMIT {
            let demand: Vec<_> = (0..count).map(|index| 1 + (index * 7) % 32).collect();
            for budget in count..=count * 32 {
                let mut actual = demand.clone();
                distribute(&mut actual, budget);
                assert_eq!(
                    actual.iter().sum::<usize>(),
                    budget.min(demand.iter().sum())
                );
                assert!(
                    actual
                        .iter()
                        .zip(&demand)
                        .all(|(&n, &limit)| (1..=limit).contains(&n))
                );
            }
        }
    }
}
