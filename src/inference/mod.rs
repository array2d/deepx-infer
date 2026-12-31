pub mod chat;
#[cfg(test)]
mod chunked_prefill;
#[cfg(test)]
mod coding;
pub mod configuration;
#[cfg(test)]
mod context;
mod grammar;
#[cfg(feature = "nccl")]
pub mod handoff;
mod iteration;
mod sampling;
pub use sampling::DeviceSampling;
mod speculation;
use crate::storage::cuda_memory::Readback;
use crate::{
    catalog::Catalog,
    inference::chat::Message,
    nn::{
        TransformerDecoder, Workspace,
        modules::transformer::{DraftHistory, Logits, Plan},
    },
    storage::{
        Store,
        session::{CacheActivity, Layout, Session},
    },
    weight::Weights,
};
#[cfg(test)]
use anyhow::Context;
use anyhow::{Result, ensure};
use configuration::{Configuration, InferenceStore};
use sampling::Sampler;
use speculation::DecodingActivity;
pub use speculation::calibration::record_context_benchmark;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Engine {
    prefill_timer: Option<iteration::Timer>,
    prefill: Option<configuration::PrefillPlan>,
    draft_limits: [u8; configuration::BATCH_LIMIT],
    calibration: speculation::calibration::Calibration,
    readback: Readback,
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
    pub(crate) temporary: bool,
    history: Vec<u32>,
    prompt_tokens: usize,
    prefill_boundary: usize,
    cached: usize,
    configuration: Configuration,
    sampler: Sampler,
    pub(crate) text: String,
    pending: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    stopped: bool,
    activity: DecodingActivity,
    draft_history: Option<DraftHistory>,
    verification: speculation::Verification,
}

impl Prompt {
    fn transfer_position(&self) -> Result<usize> {
        ensure!(
            self.prompt_tokens > 1
                && self.session.position() == 0
                && !self.configuration.reuse_prompt
                && self.configuration.speculative_tokens == 0,
            "handoff requires a fresh prompt of at least two tokens without speculation"
        );
        Ok(self.prompt_tokens - 1)
    }

    pub fn receive_prefill(
        mut self,
        receive: impl FnMut(i32, *mut u8, usize) -> Result<()>,
    ) -> Result<Self> {
        let end = self.transfer_position()?;
        let _scope = Readback::RejectInference.enter();
        self.session = self
            .session
            .receive_indexed(&self.history[..end], receive)?;
        Ok(self)
    }

    pub(crate) fn done(&self) -> bool {
        self.stopped
            || self.history.len() - self.prompt_tokens == self.configuration.maximum_new_tokens
    }

    fn verify(
        &mut self,
        logits: &mut Logits<'_>,
        first: usize,
        plan: &Plan,
        tokenizer: &Tokenizer,
        vocabulary: &grammar::Vocabulary,
        reject: impl FnOnce(anyhow::Error) -> Result<()>,
    ) -> Result<bool> {
        let mut device_failure = false;
        let result = self
            .verification
            .verify(&mut self.session, &mut self.activity, |index| {
                let token = {
                    measure!("sample");
                    self.sampler
                        .draw_at(logits, first + index, plan.vocabulary)
                        .inspect_err(|_| device_failure = matches!(logits, Logits::Device(..)))?
                };
                self.first_sample.get_or_insert_with(Instant::now);
                self.history.push(token);
                self.stopped = plan.stops.contains(&token);
                if !self.stopped {
                    if let Some(grammar) = &mut self.sampler.grammar {
                        grammar.append(vocabulary, token, &mut self.text);
                    } else if let Some(piece) = tokenizers::tokenizer::step_decode_stream(
                        tokenizer,
                        vec![token],
                        true,
                        &mut self.pending,
                        &mut self.prefix,
                        &mut self.prefix_index,
                    )
                    .map_err(anyhow::Error::from_boxed)?
                    {
                        self.text.push_str(&piece);
                    }
                }
                Ok((token, self.stopped))
            });
        match result {
            Ok(_) => Ok(true),
            Err(error) if device_failure => Err(error),
            Err(error) => {
                reject(error)?;
                Ok(false)
            }
        }
    }

    pub(crate) fn maximum_requests(&self) -> usize {
        self.configuration.maximum_requests
    }
}

fn distribute(
    rows: &mut [usize],
    arrivals: &[Instant],
    decoding: u64,
    budget: usize,
    prefill_rows: usize,
    group_requests: usize,
) {
    assert!(budget >= rows.len());
    let decode_count = decoding.count_ones() as usize;
    let available = prefill_rows.min(budget - decode_count);
    if rows.iter().sum::<usize>() <= available + decode_count {
        return;
    }
    let mut indices = [0; configuration::ACTIVE_LIMIT];
    let order = &mut indices[..rows.len() - decode_count];
    for (slot, index) in order
        .iter_mut()
        .zip((0..rows.len()).filter(|index| decoding & (1 << index) == 0))
    {
        *slot = index;
    }
    order.sort_unstable_by_key(|&index| (arrivals[index], index));
    let mut spare = available;
    for group in order.chunks(group_requests) {
        let share = spare / group.len();
        spare -= group.iter().map(|&i| rows[i].min(share)).sum::<usize>();
        for &index in group {
            let extra = rows[index].saturating_sub(share).min(spare);
            rows[index] = rows[index].min(share) + extra;
            spare -= extra;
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
        let mut store = InferenceStore::open(store)?;
        let context = store.load()?.maximum_context_tokens;
        let decoder = architecture.load(store.storage(), &weights, context)?;
        Self::from_decoder(store, weights, tokenizer, decoder)
    }

    fn from_decoder(
        mut store: InferenceStore,
        weights: Weights,
        tokenizer: Tokenizer,
        decoder: Box<dyn TransformerDecoder>,
    ) -> Result<Self> {
        let plan = decoder.plan();
        let work = Workspace::new(plan.maximum)?;
        Ok(Self {
            prefill_timer: (std::env::var("DEEPX_INFER_PREFILL_TIMING").as_deref() == Ok("1"))
                .then(iteration::Timer::new)
                .transpose()?,
            prefill: configuration::PrefillPlan::load(store.storage())?,
            draft_limits: InferenceStore::draft_limits(store.storage())?,
            calibration: speculation::calibration::Calibration::load(store.storage())?,
            readback: if InferenceStore::reject_downloads(store.storage())? {
                Readback::RejectInference
            } else {
                Readback::Inference
            },
            decoder,
            plan,
            work,
            tokenizer,
            vocabulary: grammar::Vocabulary::default(),
            weights,
            store,
        })
    }

    pub(crate) fn temporary_batch_limit(&self) -> Option<usize> {
        let plan = self.prefill?;
        (matches!(
            self.plan.layout.restoration,
            crate::storage::session::Restoration::Indexed { .. }
        ) && plan.group_requests > configuration::BATCH_LIMIT)
            .then_some(plan.group_requests)
    }

    pub(crate) fn release(&mut self, name: &str) -> Result<()> {
        crate::storage::session::release(self.store.storage(), name)
    }

    pub fn shutdown(mut self) -> Result<()> {
        drop(self.decoder);
        self.store.storage().drain_publications()
    }

    pub(crate) fn release_uncommitted(&mut self, name: &str) -> Result<()> {
        crate::storage::session::release_uncommitted(self.store.storage(), name)
    }

    pub fn configuration(&mut self) -> Result<Configuration> {
        self.store.load()
    }

    pub(crate) fn cache_budget(&mut self) -> Result<configuration::CacheBudget> {
        self.store.cache_budget(self.plan.layout)
    }

    pub(crate) fn request_capacity(
        &self,
        input: &[u32],
        configuration: &Configuration,
    ) -> Result<usize> {
        self.store.request_capacity(
            input.len(),
            configuration.maximum_new_tokens,
            self.plan.context.min(configuration.maximum_context_tokens),
        )
    }

    pub(crate) fn chat_input(
        &self,
        messages: &[Message],
        configuration: &Configuration,
    ) -> Result<Vec<u32>> {
        self.encode(&self.plan.template.render(messages, configuration)?)
    }

    pub(crate) fn chat_encoder(
        &self,
    ) -> impl Fn(&[Message], &Configuration) -> Result<Vec<u32>> + Send + Sync + 'static {
        let tokenizer = self.tokenizer.clone();
        let template = self.plan.template;
        move |messages, configuration| {
            Self::tokenize(&tokenizer, &template.render(messages, configuration)?)
        }
    }

    fn encode(&self, prompt: &str) -> Result<Vec<u32>> {
        Self::tokenize(&self.tokenizer, prompt)
    }

    fn tokenize(tokenizer: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(prompt, false)
            .map_err(anyhow::Error::from_boxed)?
            .get_ids()
            .to_vec())
    }

    pub fn chat(
        &mut self,
        name: &str,
        messages: &[Message],
        configuration: Configuration,
    ) -> Result<Prompt> {
        let started = Instant::now();
        let input = self.chat_input(messages, &configuration)?;
        self.prepare_tokens(name, &input, configuration, started)
    }

    pub fn prepare(
        &mut self,
        name: &str,
        prompt: &str,
        configuration: Configuration,
    ) -> Result<Prompt> {
        let started = Instant::now();
        let input = self.encode(prompt)?;
        self.prepare_tokens(name, &input, configuration, started)
    }

    pub(crate) fn prepare_tokens(
        &mut self,
        name: &str,
        input: &[u32],
        configuration: Configuration,
        started: Instant,
    ) -> Result<Prompt> {
        let layout = self.plan.layout.with_prefill(configuration.prefill_chunk)?;
        self.prepare_batch_tokens(name, input, configuration, started, layout)
    }

    pub(crate) fn prepare_batch_tokens(
        &mut self,
        name: &str,
        input: &[u32],
        configuration: Configuration,
        started: Instant,
        layout: Layout,
    ) -> Result<Prompt> {
        configuration.validate()?;
        ensure!(
            configuration.speculative_tokens == 0 || self.plan.reversible_cache,
            "speculation requires a decoder with reversible cache state"
        );
        let capacity = self.request_capacity(input, &configuration)?;
        ensure!(
            input
                .iter()
                .all(|&token| (token as usize) < self.plan.vocabulary),
            "token outside model vocabulary"
        );

        let grammar = self
            .vocabulary
            .grammar(&configuration, &self.tokenizer, &self.plan)?;
        let session = Session::start(
            self.store.storage(),
            name,
            input,
            capacity,
            layout,
            configuration.reuse_prompt,
        )?;
        Ok(Prompt {
            started,
            first_sample: None,
            cached: session.position(),
            temporary: false,
            session,
            history: input.to_vec(),
            prompt_tokens: input.len(),
            prefill_boundary: self.decoder.prefill_boundary(input.len()),
            sampler: Sampler::new(&configuration, input, grammar),
            configuration,
            text: String::new(),
            pending: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            stopped: false,
            activity: DecodingActivity::default(),
            draft_history: None,
            verification: speculation::Verification::default(),
        })
    }

    pub fn prefill_for_decode(&mut self, mut prompt: Prompt) -> Result<Session> {
        ensure!(
            matches!(
                self.plan.layout.restoration,
                crate::storage::session::Restoration::Indexed { .. }
            ),
            "handoff requires indexed history"
        );
        let end = prompt.transfer_position()?;
        while prompt.session.position() < end {
            let remaining = end - prompt.session.position();
            prompt.configuration.prefill_chunk = prompt.configuration.prefill_chunk.min(remaining);
            self.step(std::slice::from_mut(&mut prompt))?;
        }
        ensure!(
            prompt.session.position() == end && prompt.first_sample.is_none(),
            "prefill crossed the sampling boundary"
        );
        for &device in self.plan.layout.cache_devices()?.ranks() {
            use crate::storage::cuda_memory;
            cuda_memory::on_device(device, cuda_memory::synchronize)?;
        }
        Ok(prompt.session)
    }

    pub(crate) fn step(&mut self, prompts: &mut [Prompt]) -> Result<()> {
        self.step_with_rejections(prompts, |_, error| Err(error))
    }

    pub(crate) fn step_with_rejections(
        &mut self,
        prompts: &mut [Prompt],
        mut reject: impl FnMut(usize, anyhow::Error) -> Result<()>,
    ) -> Result<()> {
        let _phase = self.readback.enter();
        #[cfg(feature = "inference-profile")]
        let start_time = crate::inference_profile::begin();

        let (mut blocks, selected, decoding) = {
            measure!("schedule");
            speculation::schedule(
                prompts,
                self.prefill,
                &self.draft_limits,
                &self.calibration,
                |requests| {
                    self.decoder
                        .propose(self.store.storage(), &self.weights, requests)
                },
            )?
        };
        let batch = blocks.len();
        let timing = if batch > decoding
            && let Some(timer) = &self.prefill_timer
        {
            let verification = blocks
                .iter()
                .map(|block| (block.tokens.len() - block.score_from).saturating_sub(1))
                .sum::<usize>();
            Some((timer, verification, timer.start()?))
        } else {
            None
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
        let verification = blocks
            .iter()
            .map(|block| (block.tokens.len() - block.score_from).saturating_sub(1))
            .sum();
        let mut offsets = [0; configuration::ACTIVE_LIMIT];
        let mut evaluated = 0;
        let mut expected = 0;
        for (block, offset) in blocks.iter().zip(&mut offsets) {
            *offset = expected;
            evaluated += block.tokens.len();
            expected += block.tokens.len() - block.score_from;
        }
        drop(blocks);
        let vocabulary = self.plan.vocabulary;
        ensure!(
            match &logits {
                Logits::Device(_, _, rows) => *rows == expected,
                Logits::Owned(values) => values.len() == vocabulary * expected,
                Logits::Selected(tokens) => tokens.len() == expected,
            },
            "unexpected decoder output"
        );
        if expected > 1
            && prompts.iter().enumerate().all(|(index, prompt)| {
                selected & (1 << index) == 0 || prompt.verification.scores <= 1
            })
            && let Logits::Device(device, scores, _) = logits
        {
            measure!("sample");
            let samplers = prompts
                .iter_mut()
                .enumerate()
                .filter_map(|(index, prompt)| {
                    (selected & (1 << index) != 0 && prompt.verification.scores == 1)
                        .then_some(&mut prompt.sampler)
                });
            logits = Logits::Selected(device.draw_batch(scores, samplers)?);
        }
        let mut outputs = offsets.into_iter();
        for (index, prompt) in prompts.iter_mut().enumerate() {
            if selected & (1 << index) == 0 {
                continue;
            }
            prompt
                .activity
                .record_batch(batch, evaluated, decoding, prompt.verification.scores);
            if !prompt.verify(
                &mut logits,
                outputs.next().unwrap(),
                &self.plan,
                &self.tokenizer,
                &self.vocabulary,
                |error| reject(index, error),
            )? || !prompt.configuration.reuse_prompt
            {
                continue;
            }
            measure!("publish_cache");
            prompt.session.publish_completed(self.store.storage())?;
        }
        if let Some((timer, verification, start)) = timing {
            timer.report(start, batch, evaluated, decoding, verification)?;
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

    pub(crate) fn finish(&mut self, mut prompt: Prompt, temporary: bool) -> Result<Generation> {
        let first = prompt.first_sample.unwrap();
        let tokens = prompt.history.split_off(prompt.prompt_tokens);
        let decode_tokens_per_second =
            (tokens.len() > 1).then(|| (tokens.len() - 1) as f64 / first.elapsed().as_secs_f64());
        let key_value_cache = if temporary {
            prompt.session.discard()
        } else {
            prompt.session.commit(self.store.storage())?
        };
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
        self.finish(prompt, false)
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
        let mut engine = Engine::load(Store::benchmark()?)?;
        engine.readback = Readback::RejectInference;
        let run = rand::random::<u64>();
        use crate::nn::linear::float8::{BATCHES, PREFILL_ROWS};
        let batches = match std::env::var_os("DEEPX_INFER_BENCHMARK_BATCHES") {
            Some(value) => value
                .to_str()
                .context("invalid batch list")?
                .split(',')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?,
            None => BATCHES.to_vec(),
        };
        ensure!(
            batches.windows(2).all(|pair| pair[0] < pair[1])
                && batches
                    .iter()
                    .all(|batch| BATCHES.contains(batch) || PREFILL_ROWS.contains(batch)),
            "invalid benchmark batches"
        );
        for batch in batches {
            let requests = if PREFILL_ROWS.contains(&batch) {
                1
            } else {
                batch
            };
            for trial in 0..4 {
                let names: Vec<_> = (0..requests)
                    .map(|index| format!("throughput-{run}-{batch}-{trial}-{index}"))
                    .collect();
                let result = fixed_batch(&mut engine, &names, trial, batch / requests);
                for name in &names {
                    engine.release(name)?;
                }
                result?;
            }
        }
        crate::nn::linear::float8::report_selection();
        Ok(())
    }

    fn fixed_batch(
        engine: &mut Engine,
        names: &[String],
        trial: usize,
        chunk: usize,
    ) -> Result<()> {
        let batch = names.len();
        if chunk > 1 {
            let prompt = chunked_prefill::prepare(engine, &names[0], chunk, chunk)?;
            let decoding = prompt.configuration.decoding_name();
            return report_batch(engine, vec![prompt], trial, 1, "numbers", decoding);
        }
        let workload =
            std::env::var("DEEPX_INFER_BENCHMARK_WORKLOAD").unwrap_or_else(|_| "numbers".into());
        let mut configuration = engine.benchmark_configuration()?;
        let decoding = std::env::var("DEEPX_INFER_BENCHMARK_DECODING")
            .unwrap_or_else(|_| configuration.decoding_name().into());
        match decoding.as_str() {
            "sampling" => ensure!(!configuration.greedy(), "expected sampling"),
            "greedy" => {
                configuration.reasoning_effort = 0;
                configuration.temperature = 0.0;
            }
            "top_one" => {
                configuration.reasoning_effort = 0;
                configuration.temperature = 1.0;
                configuration.top_k = 1;
            }
            _ => anyhow::bail!("unknown benchmark decoding"),
        }
        let numbers = match workload.as_str() {
            "numbers" => batch,
            "articles" => 0,
            "mixed" => batch / 2,
            _ => anyhow::bail!("unknown benchmark workload"),
        };
        let mut messages = (0..batch)
            .map(|index| {
                Message::user(format!(
                    "从 {} 开始连续列出一百个整数，用逗号分隔。",
                    11 + index
                ))
            })
            .collect::<Vec<_>>();
        if numbers < batch {
            let length = engine.chat_input(&messages[..1], &configuration)?.len();
            messages.truncate(numbers);
            for topic in "music history energy water law science space art health food work life trade nature language culture education weather sports travel money time software physics politics medicine cities security air literature farming schools oceans math cinema transport birds books taxes games tourism trees architecture machines design sleep light democracy finance engineering economics markets photography wildlife migration poetry theater chemistry biology religion family technology business communication agriculture computers climate mathematics advertising cooking memory clothing fish evolution community traffic animals ships war cars competition justice training media philosophy geography children power painting growth fire languages houses football construction metal banking coffee movies".split_whitespace() {
                if messages.len() == batch {
                    break;
                }
                let article = Message::user(format!("Please write a detailed article about {topic} in ten paragraphs, starting with a surprising fact."));
                if engine.chat_input(std::slice::from_ref(&article), &configuration)?.len() == length {
                    messages.push(article);
                }
            }
            ensure!(messages.len() == batch, "insufficient equal-length prompts");
        }
        let width = std::env::var("DEEPX_INFER_BENCHMARK_DRAFT_WIDTH")
            .map_or(Ok(0), |value| value.parse::<usize>())?;
        let budget = std::env::var("DEEPX_INFER_BENCHMARK_TOKEN_BUDGET")
            .map_or(Ok(batch), |value| value.parse::<usize>())?;
        ensure!(
            budget >= batch && (width == 0 || budget > batch),
            "no verification rows"
        );
        configuration.maximum_requests = batch;
        configuration.maximum_batch_tokens = batch;
        configuration.decode_rows = budget;
        configuration.prefill_chunk = 1;
        configuration.maximum_new_tokens = 16;
        configuration.speculative_tokens = width;
        configuration.matching_tokens = engine.plan.context;
        configuration.reuse_prompt = false;
        let prompts = messages
            .into_iter()
            .zip(names)
            .map(|(message, name)| engine.chat(name, &[message], configuration.clone()))
            .collect::<Result<Vec<_>>>()?;
        report_batch(engine, prompts, trial, budget, &workload, &decoding)
    }

    fn report_batch(
        engine: &mut Engine,
        prompts: Vec<Prompt>,
        trial: usize,
        budget: usize,
        workload: &str,
        decoding: &str,
    ) -> Result<()> {
        let sampling = prompts[0].configuration.sampling_report();
        let mut measured = measure_batch(engine, prompts, trial, budget, workload, decoding, 0)?;
        measured.report["sampling"] = sampling;
        ensure!(!measured.stopped.contains(&true), "incomplete batch");
        println!("batch-throughput {}", measured.report);
        Ok(())
    }

    pub(super) struct MeasuredBatch {
        pub tokens: Vec<Vec<u32>>,
        pub stopped: Vec<bool>,
        pub report: serde_json::Value,
    }

    pub(super) fn measure_batch(
        engine: &mut Engine,
        mut prompts: Vec<Prompt>,
        trial: usize,
        budget: usize,
        workload: &str,
        decoding: &str,
        cached: usize,
    ) -> Result<MeasuredBatch> {
        let batch = prompts.len();
        let limit = prompts[0].configuration.maximum_new_tokens;
        let width = prompts[0].configuration.speculative_tokens;
        let chunk = prompts[0].configuration.prefill_chunk;
        let length = prompts[0].prompt_tokens;
        ensure!(
            prompts
                .iter()
                .all(|p| p.cached == cached && p.prompt_tokens == length),
            "unexpected prompt or cached length"
        );
        let mut order: Vec<_> = (0..batch).collect();
        let mut active = batch;
        let mut times = Vec::with_capacity(limit - 1);
        let mut request_steps = 0;
        let prefill_steps = (length - cached).div_ceil(chunk);
        let start = Instant::now();
        for _ in 0..prefill_steps {
            engine.step(&mut prompts)?;
        }
        let first = Instant::now();
        let mut natural_stop = false;
        for prompt in &mut prompts {
            ensure!(prompt.history.len() == length + 1, "first token boundary");
            prompt.configuration.maximum_batch_tokens = budget;
            natural_stop |= prompt.stopped;
        }
        let width = if prompts[0].configuration.enumeration {
            engine
                .calibration
                .choice(&prompts, budget)
                .context("no matching enumeration measurement")?
                .min(width)
        } else {
            width
        };
        while active > 0 && !natural_stop {
            request_steps += active;
            let step = Instant::now();
            engine.step(&mut prompts[..active])?;
            times.push(step.elapsed().as_secs_f64() * 1000.);
            for index in (0..active).rev() {
                if prompts[index].done() {
                    natural_stop |= prompts[index].stopped;
                    active -= 1;
                    prompts.swap(index, active);
                    order.swap(index, active);
                }
            }
        }
        let end = Instant::now();
        let mut tokens = vec![Vec::new(); batch];
        let mut stopped = vec![false; batch];
        let mut proposed = 0;
        let mut accepted = 0;
        let mut accepted_stops = 0;
        for (mut prompt, index) in prompts.into_iter().zip(order) {
            ensure!(
                prompt.session.position() + 1 == prompt.history.len(),
                "unverified cache tail"
            );
            let activity = prompt.activity;
            let steps = activity.iterations - prefill_steps;
            let decoded = prompt.history.len() - length - 1;
            let accepted_stop = usize::from(
                prompt.stopped && steps + activity.model_accepted_tokens == decoded + 1,
            );
            ensure!(
                steps + activity.model_accepted_tokens == decoded + accepted_stop
                    && activity.model_accepted_tokens <= activity.model_proposals
                    && activity.model_proposals <= steps * width,
                "draft accounting mismatch for request {index}"
            );
            accepted_stops += accepted_stop;
            proposed += activity.model_proposals;
            accepted += activity.model_accepted_tokens;
            tokens[index] = prompt.history.split_off(length);
            stopped[index] = prompt.stopped;
        }
        let generated = tokens.iter().map(Vec::len).sum::<usize>();
        let decoded = generated - batch;
        ensure!(
            (natural_stop || generated == limit * batch)
                && (natural_stop || (width > 0 && limit > 2) == (proposed > 0))
                && request_steps + accepted == decoded + accepted_stops,
            "draft accounting mismatch"
        );
        times.sort_unstable_by(f64::total_cmp);
        let decode_seconds = if decoded == 0 {
            0.0
        } else {
            (end - first).as_secs_f64()
        };
        let mut report = serde_json::json!({
            "decoding":decoding, "readback":format!("{:?}", engine.readback),
            "width":width,"decode_budget":budget,"steps":times.len(),"request_steps":request_steps,
            "proposed":proposed,"accepted":accepted,"accepted_stops":accepted_stops,
            "step_p95_ms":times.get((times.len()*95).div_ceil(100).saturating_sub(1)),
            "cached":cached,"prefill_chunk":chunk,"decode_seconds":decode_seconds,
            "batch":batch, "trial":trial, "prompt_tokens":length,"workload":workload,
            "first_seconds":(first-start).as_secs_f64(),
            "decode_tokens":decoded,
            "decode_tokens_per_second": (decoded > 0).then(|| decoded as f64 / decode_seconds),
            "tokens_per_second": generated as f64 / (end-start).as_secs_f64()
        });
        if limit <= 16 {
            report["tokens"] = serde_json::to_value(&tokens)?;
        }
        Ok(MeasuredBatch {
            tokens,
            stopped,
            report,
        })
    }

    #[test]
    fn prefill_groups_follow_arrival_and_spend_remaining_rows() {
        let mut arrivals = [Instant::now(); 6];
        arrivals[0] += std::time::Duration::from_secs(1);
        let mut rows = [1024, 1, 256, 1024, 1, 1024];
        distribute(&mut rows, &arrivals, 0b010010, 2048, 2048, 2);
        assert_eq!(rows, [383, 1, 256, 1024, 1, 383]);
        let mut rows = [1024, 1, 256, 1024, 1, 1024];
        distribute(&mut rows, &arrivals, 0b010010, 1024, 512, 2);
        assert_eq!(rows, [0, 1, 256, 256, 1, 0]);
        let mut rows = [1024; 16];
        distribute(&mut rows, &[Instant::now(); 16], 0, 4096, 4096, 4);
        assert_eq!(rows[..4], [1024; 4]);
        assert_eq!(rows[4..], [0; 12]);
    }

    #[test]
    fn full_batch_prefill_preserves_every_decode_slot() {
        let configuration = crate::modelloader::deepseek_defaults();
        let arrivals = [Instant::now(); 32];
        for budget in [256, 512, 1024, 2048, 4096] {
            for decoding in 0..=32u32 {
                let mask = (1u64 << decoding) - 1;
                let mut rows = [configuration.prefill_chunk; 32];
                rows[..decoding as usize].fill(1);
                distribute(&mut rows, &arrivals, mask, budget, budget, 32);
                let (decode, prefill) = rows.split_at(decoding as usize);
                assert!(decode.iter().all(|&count| count == 1));
                assert!(
                    prefill
                        .iter()
                        .all(|&count| (budget / 32..=128).contains(&count))
                );
                assert_eq!(
                    rows.iter().sum::<usize>(),
                    (decode.len() + prefill.len() * 128).min(budget)
                );
            }
        }
    }

    #[test]
    fn high_decode_bits_do_not_alias_low_prefill_rows() {
        let mut rows = [128; 64];
        rows[32] = 1;
        rows[63] = 1;
        distribute(
            &mut rows,
            &[Instant::now(); 64],
            (1 << 32) | (1 << 63),
            126,
            124,
            64,
        );
        for (slot, count) in rows.into_iter().enumerate() {
            assert_eq!(count, if matches!(slot, 32 | 63) { 1 } else { 2 });
        }
    }

    #[test]
    fn mixed_batches_reserve_decode_and_share_prefill_capacity() {
        let start = Instant::now();
        let arrivals = [start; configuration::ACTIVE_LIMIT];
        let configuration = crate::modelloader::deepseek_defaults();
        for (batch, expected) in [(1, 128), (2, 128), (8, 32), (32, 8)] {
            let mut rows = vec![configuration.prefill_chunk; batch];
            distribute(
                &mut rows,
                &arrivals,
                0,
                configuration.maximum_batch_tokens,
                configuration.prefill_rows,
                32,
            );
            assert_eq!(rows, vec![expected; batch]);
        }
        let mut rows = [128, 1, 128, 1, 2];
        let mut order = arrivals;
        order[0] += std::time::Duration::from_secs(1);
        distribute(&mut rows, &order, 0b1010, 128, 128, 32);
        assert_eq!(rows, [42, 1, 82, 1, 2]);
        let mut rows = [8, 1, 8, 1];
        distribute(&mut rows, &order, 0b1010, 8, 1, 32);
        assert_eq!(rows, [0, 1, 1, 1]);
        for count in 1..=configuration::ACTIVE_LIMIT {
            for budget in count..=count * 32 {
                let mut requests = [1; configuration::ACTIVE_LIMIT];
                let rows = &mut requests[..count];
                let mut decoding = 0u64;
                for (i, row) in rows.iter_mut().enumerate() {
                    if i % 3 == 0 {
                        decoding |= 1 << i;
                    } else {
                        *row = 1 + i * 7 % 32;
                    }
                }
                let demand = rows.iter().sum::<usize>();
                distribute(rows, &arrivals, decoding, budget, 32, 32);
                assert_eq!(
                    rows.iter().sum::<usize>(),
                    demand.min(budget).min(32 + decoding.count_ones() as usize)
                );
                assert!(rows.iter().step_by(3).all(|&row| row == 1));
            }
        }
    }
}
