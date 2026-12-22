use super::speculation::calibration::{CALIBRATION_BATCHES, hexadecimal, profile, window};
use super::*;
use crate::storage::session::PAGE_ROWS;
use sha2::{Digest, Sha256};

pub(super) fn benchmark_engine(context: usize) -> Result<Engine> {
    let mut store = Store::benchmark()?;
    let (catalog, tokenizer) = Catalog::load(&mut store)?;
    let decoder = catalog
        .architecture
        .load(&mut store, &catalog.weights, context)?;
    let mut engine = Engine::from_decoder(
        InferenceStore::open(store)?,
        catalog.weights,
        tokenizer,
        decoder,
    )?;
    engine.readback = Readback::RejectInference;
    Ok(engine)
}

impl Engine {
    pub(super) fn benchmark_configuration(&mut self) -> Result<Configuration> {
        match self.plan.template {
            chat::Template::DeepSeekV41 => {
                let configuration = self.store.flash_benchmark(self.plan.context)?;
                ensure!(
                    configuration.flash_sampling() && configuration.seed == 0,
                    "expected Flash benchmark defaults"
                );
                Ok(configuration)
            }
            _ => self.configuration(),
        }
    }
}

impl Configuration {
    pub(super) fn decoding_name(&self) -> &'static str {
        if self.greedy() { "greedy" } else { "sampling" }
    }

    pub(super) fn sampling_report(&self) -> serde_json::Value {
        serde_json::json!({
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed
        })
    }
}

pub(super) fn inputs(
    engine: &Engine,
    configuration: &Configuration,
    length: usize,
    batch: usize,
    shared: bool,
) -> Result<Vec<Vec<u32>>> {
    let count = match configuration.maximum_new_tokens {
        ..=16 => "一百".to_string(),
        output => output.to_string(),
    };
    (0..batch)
        .map(|index| {
            let variant = if shared {
                String::new()
            } else {
                format!("_{index}")
            };
            let code = engine.encode(&format!(
                "fn sum{variant}(values: &[u32]) -> u32 {{ values.iter().sum() }}\n"
            ))?;
            let message = Message::user(format!(
                "{{source}}\n从 {} 开始连续列出{count}个整数，用逗号分隔。",
                11 + index
            ));
            let text = engine.plan.template.render(&[message], configuration)?;
            let (start, end) = text
                .split_once("{source}")
                .context("missing source marker")?;
            let mut tokens = engine.encode(start)?;
            let suffix = engine.encode(end)?;
            let padding = length
                .checked_sub(tokens.len() + suffix.len())
                .context("template exceeds prompt length")?;
            tokens.extend(code.iter().copied().cycle().take(padding));
            tokens.extend(suffix);
            Ok(tokens)
        })
        .collect()
}

fn scheduled(
    engine: &mut Engine,
    mut prompts: Vec<Prompt>,
    trial: usize,
    cached: usize,
) -> Result<tests::MeasuredBatch> {
    let batch = prompts.len();
    let length = prompts[0].prompt_tokens;
    let rows = prompts[0].configuration.prefill_rows;
    let chunk = prompts[0].configuration.prefill_chunk;
    ensure!(
        prompts.iter().all(|p| p.cached == cached),
        "unexpected prefix"
    );
    let mut active = batch;
    let mut order: Vec<_> = (0..batch).collect();
    let mut completion = vec![0.; batch];
    let mut first = vec![0.; batch];
    let mut tokens = vec![Vec::new(); batch];
    let mut positions = vec![cached; batch];
    let mut timeline = Vec::new();
    let start = Instant::now();
    while active > 0 {
        engine.step(&mut prompts[..active])?;
        let elapsed = start.elapsed().as_secs_f64();
        let mut prefill = 0;
        let mut decoding = 0;
        for index in (0..active).rev() {
            let request = order[index];
            let prompt = &mut prompts[index];
            let previous = positions[request];
            let end = prompt.session.position();
            positions[request] = end;
            if previous < length {
                prefill += end - previous;
            } else {
                ensure!(end == previous + 1, "decode skipped");
                decoding += 1;
            }
            if prompt.done() {
                ensure!(
                    !prompt.stopped && end + 1 == prompt.history.len(),
                    "incomplete generation"
                );
                first[request] = (prompt.first_sample.unwrap() - start).as_secs_f64();
                completion[request] = elapsed;
                tokens[request] = prompt.history.split_off(length);
                active -= 1;
                prompts.swap(index, active);
                order.swap(index, active);
            }
        }
        ensure!(
            prefill <= rows && prefill + decoding > 0,
            "invalid scheduling step"
        );
        timeline.push([prefill, decoding]);
    }
    let seconds = completion.iter().copied().fold(0., f64::max);
    let report = serde_json::json!({
        "prompt_tokens":length, "batch":batch, "trial":trial, "cached":cached,
        "prefill_chunk":chunk, "prefill_rows":rows, "timeline":timeline,
        "first_seconds":first, "completion_seconds":completion,
        "tokens_per_second":tokens.iter().map(Vec::len).sum::<usize>() as f64 / seconds
    });
    Ok(tests::MeasuredBatch {
        tokens,
        stopped: vec![false; batch],
        report,
    })
}

fn stage(
    engine: &mut Engine,
    root: &str,
    length: usize,
    batches: &[usize],
    widths: &[usize],
    output: usize,
    prefix: &str,
) -> Result<()> {
    let mut configuration = engine.benchmark_configuration()?;
    let decoding = configuration.decoding_name();
    configuration.maximum_context_tokens = engine.plan.context;
    configuration.matching_tokens = engine.plan.context;
    configuration.maximum_new_tokens = output;
    let prefill_rows = std::env::var("DEEPX_INFER_BENCHMARK_PREFILL_ROWS")
        .map_or(Ok(configuration.prefill_rows), |value| {
            value.parse::<usize>()
        })?;
    ensure!(
        prefill_rows.is_power_of_two()
            && (configuration::BATCH_LIMIT..=configuration::BATCH_LIMIT * PAGE_ROWS)
                .contains(&prefill_rows),
        "invalid prefill rows"
    );
    configuration.maximum_batch_tokens = prefill_rows;
    let request_limit = prefill_rows.min(configuration.prefill_chunk);
    configuration.prefill_chunk = request_limit;
    configuration.prefill_rows = prefill_rows;
    configuration.speculative_tokens = 0;
    configuration.reuse_prompt = false;
    let shared = prefix == "shared";
    let inputs = inputs(
        engine,
        &configuration,
        length,
        *batches.last().unwrap(),
        shared,
    )?;
    let capacity = engine.request_capacity(&inputs[0], &configuration)?;
    let cached = if shared {
        length.saturating_sub(128)
    } else {
        0
    };
    ensure!(
        inputs
            .iter()
            .all(|tokens| tokens.len() == length && tokens[..cached] == inputs[0][..cached]),
        "unequal shared prefix"
    );
    if !shared {
        let prefixes: std::collections::HashSet<_> = inputs
            .iter()
            .map(|tokens| &tokens[..length.min(128)])
            .collect();
        ensure!(
            prefixes.len() == inputs.len(),
            "repeated independent prefix"
        );
    }
    let mut digest = Sha256::new();
    for input in &inputs {
        digest.update(bytemuck::cast_slice(input));
    }
    println!(
        "context-input length={length} cached={cached} prefix={prefix} sha256={}",
        hexadecimal(digest)
    );
    if cached > 0 {
        let started = Instant::now();
        let mut seed = engine.prepare_tokens(root, &inputs[0], configuration.clone(), started)?;
        while seed.session.position() < cached {
            seed.configuration.prefill_chunk =
                (cached - seed.session.position()).min(request_limit);
            engine.step(std::slice::from_mut(&mut seed))?;
        }
        ensure!(
            seed.session.position() == cached && seed.first_sample.is_none(),
            "invalid shared prefix"
        );
        seed.session.commit(engine.store.storage())?;
        println!(
            "context-prefix tokens={cached} seconds={:.6} rows={prefill_rows} steps={}",
            started.elapsed().as_secs_f64(),
            cached.div_ceil(request_limit)
        );
        configuration.reuse_prompt = true;
    }
    let scheduling = std::env::var_os("DEEPX_INFER_BENCHMARK_SCHEDULE").is_some();
    let calibrated = std::env::var_os("DEEPX_INFER_BENCHMARK_DRAFT_CALIBRATION").is_some();
    for &batch in batches {
        configuration.maximum_requests = batch;
        let budget = (2 * batch).max(32);
        let names: Vec<_> = (0..batch).map(|index| format!("{root}-{index}")).collect();
        let mut reference = None;
        let chunk = (prefill_rows / batch).min(request_limit);
        let mut plans: Vec<_> = widths
            .iter()
            .map(|&width| ("batch", width, prefill_rows, chunk))
            .collect();
        if calibrated {
            plans.push(("calibrated", *widths.last().unwrap(), prefill_rows, chunk));
        }
        if scheduling && batch == 32 {
            for (rows, chunk) in [(32, 1), (32, 4), (32, 8), (64, 2), (128, 4), (256, 8)] {
                plans.push(("schedule", 0, rows, chunk));
            }
        }
        for (mode, width, rows, chunk) in plans {
            configuration.enumeration = mode == "calibrated";
            configuration.maximum_batch_tokens = if mode == "schedule" {
                rows.max(budget)
            } else {
                rows
            };
            configuration.decode_rows = budget;
            configuration.prefill_rows = rows;
            configuration.prefill_chunk = chunk;
            configuration.speculative_tokens = width;
            let layout = engine.plan.layout.with_prefill(chunk)?;
            for trial in 0..4 {
                let result = (|| {
                    let mut prompts = Vec::with_capacity(batch);
                    for (slot, (name, input)) in names.iter().zip(&inputs).enumerate() {
                        if cached > 0 {
                            crate::storage::session::fork(engine.store.storage(), root, name)?;
                        }
                        prompts.push(engine.prepare_batch_tokens(
                            name,
                            input,
                            configuration.clone(),
                            Instant::now(),
                            layout.for_request(slot),
                        )?);
                    }
                    if mode == "schedule" {
                        return scheduled(engine, prompts, trial, cached);
                    }
                    tests::measure_batch(
                        engine, prompts, trial, budget, "context", decoding, cached,
                    )
                })();
                for name in &names {
                    engine.release(name)?;
                }
                let tests::MeasuredBatch {
                    tokens,
                    stopped,
                    mut report,
                } = result?;
                let complete = !stopped.contains(&true);
                if complete && let Some(expected) = &reference {
                    ensure!(
                        expected == &tokens,
                        "token mismatch at {length}/{batch}/{width}/{trial}"
                    );
                }
                let digests: Vec<_> = tokens
                    .iter()
                    .map(|row| hexadecimal(Sha256::new().chain_update(bytemuck::cast_slice(row))))
                    .collect();
                report["sampling"] = configuration.sampling_report();
                report["output_sha256"] = digests.into();
                report["output_tokens"] = tokens.iter().map(Vec::len).collect::<Vec<_>>().into();
                report["effective_output_tokens"] = tokens
                    .iter()
                    .zip(&stopped)
                    .map(|(row, &stop)| row.len() - usize::from(stop))
                    .collect::<Vec<_>>()
                    .into();
                report["stopped"] = stopped.into();
                report["complete"] = complete.into();
                report["output_limit"] = output.into();
                report["request_capacity"] = capacity.into();
                report["context_capacity"] = engine.plan.context.into();
                report["prefix"] = prefix.into();
                println!("{mode}-throughput {report}");
                if !complete {
                    return Ok(());
                }
                reference.get_or_insert(tokens);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an isolated benchmark on a published model"]
fn decode() -> Result<()> {
    let length = std::env::var("DEEPX_INFER_BENCHMARK_PROMPT_TOKENS")?.parse()?;
    let list = |key| -> Result<Vec<usize>> {
        Ok(std::env::var(key)?
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?)
    };
    let batches = list("DEEPX_INFER_BENCHMARK_BATCHES")?;
    let widths = list("DEEPX_INFER_BENCHMARK_DRAFT_WIDTHS")?;
    ensure!(
        batches.windows(2).all(|row| row[0] < row[1])
            && batches
                .iter()
                .all(|batch| CALIBRATION_BATCHES.contains(batch)),
        "invalid batches"
    );
    ensure!(
        widths[0] == 0
            && widths.windows(2).all(|row| row[0] < row[1])
            && *widths.last().unwrap() <= 5,
        "invalid candidate counts"
    );
    let output = std::env::var("DEEPX_INFER_BENCHMARK_OUTPUT_TOKENS")
        .map_or(Ok(16), |value| value.parse::<usize>())?;
    let prefix = std::env::var("DEEPX_INFER_BENCHMARK_PREFIX").unwrap_or_else(|_| "shared".into());
    ensure!(
        matches!(prefix.as_str(), "shared" | "independent"),
        "invalid prefix mode"
    );
    let mut engine = benchmark_engine(window(length, output)?)?;
    let mut private = engine
        .store
        .storage()
        .private_plan()?
        .context("isolated benchmark plan")?;
    let profile = profile(&mut private, &engine.configuration()?.model_name)?;
    println!("\ncontext-profile {profile}");
    if let Some(path) = std::env::var_os("DEEPX_INFER_BENCHMARK_DRAFT_CALIBRATION") {
        engine.calibration = speculation::calibration::Calibration::enumeration(
            std::path::Path::new(&path),
            &profile,
        )?;
    }
    let root = format!("context-{:016x}", rand::random::<u64>());
    let result = stage(
        &mut engine,
        &root,
        length,
        &batches,
        &widths,
        output,
        &prefix,
    );
    engine.release(&root)?;
    result
}

#[test]
#[ignore = "requires an isolated model store"]
fn scheduled_generation() -> Result<()> {
    ensure!(
        std::env::var_os("DEEPX_INFER_BENCHMARK_SCHEDULE").is_some(),
        "missing scheduling benchmark"
    );
    let mut engine = Engine::load(Store::benchmark()?)?;
    engine.readback = Readback::RejectInference;
    for length in [256, 2_048] {
        let root = format!("schedule-{:016x}", rand::random::<u64>());
        let result = stage(&mut engine, &root, length, &[32], &[0], 16, "shared");
        engine.release(&root)?;
        result?;
    }
    Ok(())
}

#[test]
fn context_benchmark_window() -> Result<()> {
    for length in [256, 2_048, 16_384, 131_072, 1_000_000] {
        assert_eq!(window(length, 100)?, 1_048_576);
    }
    assert_eq!(window(1_000_000, 48_576)?, 1_048_576);
    assert_eq!(window(131_072, 384_000)?, 1_048_576);
    for output in [48_577, 131_072, 384_000, 393_216] {
        assert!(window(1_000_000, output).is_err());
        assert!(window(1_048_576 - output, output).is_err());
    }
    for length in [100, 999_999, 1_000_001, 1_048_476, 1_048_576] {
        assert!(window(length, 100).is_err());
    }
    assert!(window(256, 393_217).is_err());
    assert!(window(256, 1).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a resident DeepSeek model and isolated sessions"]
fn indexed_prefill_matches_continuous_generation() -> Result<()> {
    use crate::storage::cuda_memory;

    let mut engine = benchmark_engine(1024)?;
    let mut configuration = engine.benchmark_configuration()?;
    configuration.speculative_tokens = 0;
    configuration.maximum_new_tokens = 16;
    configuration.reuse_prompt = false;
    let run = rand::random::<u64>();
    for length in [100, 257, 1000] {
        let input = inputs(&engine, &configuration, length, 1, false)?.remove(0);
        let names = ["continuous", "prefill", "decode"]
            .map(|role| format!("handoff-{run}-{length}-{role}"));
        let prepare = |engine: &mut Engine, name: &str| {
            engine.prepare_tokens(name, &input, configuration.clone(), Instant::now())
        };
        let generate = |engine: &mut Engine, mut prompt: Prompt| -> Result<Vec<u32>> {
            while !prompt.done() {
                engine.step(std::slice::from_mut(&mut prompt))?;
            }
            Ok(engine.finish(prompt, true)?.tokens)
        };
        let result = (|| -> Result<()> {
            let reference = prepare(&mut engine, &names[0])?;
            let tokens = generate(&mut engine, reference)?;
            let prefill = prepare(&mut engine, &names[1])?;
            let source = engine.prefill_for_decode(prefill)?;
            let mut regions = Vec::new();
            source.send_indexed(|device, address, bytes| {
                regions.push((device, address, bytes));
                Ok(())
            })?;
            let mut regions = regions.into_iter();
            let prompt =
                prepare(&mut engine, &names[2])?.receive_prefill(|device, address, bytes| {
                    let (owner, original, count) =
                        regions.next().context("unexpected cache region")?;
                    ensure!((owner, count) == (device, bytes), "cache placement differs");
                    cuda_memory::on_device(device, || {
                        unsafe { cuda_memory::copy_device(address, original, bytes)? };
                        cuda_memory::synchronize()
                    })
                })?;
            ensure!(regions.next().is_none(), "missing cache region");
            drop(source);
            let decoded = generate(&mut engine, prompt)?;
            ensure!(
                tokens == decoded && tokens.len() == configuration.maximum_new_tokens,
                "handoff changed output at {length}"
            );
            println!(
                "handoff input={length} output={} identical=true",
                tokens.len()
            );
            Ok(())
        })();
        for name in &names {
            engine.release_uncommitted(name)?;
        }
        result?;
    }
    Ok(())
}
