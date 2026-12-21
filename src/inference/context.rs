use super::speculation::calibration::{hexadecimal, profile, window};
use super::*;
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

fn inputs(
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

fn stage(
    engine: &mut Engine,
    root: &str,
    length: usize,
    batches: &[usize],
    widths: &[usize],
    output: usize,
    prefix: &str,
) -> Result<()> {
    let mut configuration = engine.configuration()?;
    ensure!(configuration.greedy(), "greedy benchmark required");
    configuration.maximum_context_tokens = engine.plan.context;
    configuration.matching_tokens = engine.plan.context;
    configuration.maximum_new_tokens = output;
    configuration.maximum_batch_tokens = 32;
    configuration.prefill_chunk = 32;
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
            seed.configuration.prefill_chunk = (cached - seed.session.position()).min(32);
            engine.step(std::slice::from_mut(&mut seed))?;
        }
        ensure!(
            seed.session.position() == cached && seed.first_sample.is_none(),
            "invalid shared prefix"
        );
        seed.session.commit(engine.store.storage())?;
        println!(
            "context-prefix tokens={cached} seconds={:.6}",
            started.elapsed().as_secs_f64()
        );
        configuration.reuse_prompt = true;
    }
    for &batch in batches {
        configuration.maximum_requests = batch;
        configuration.prefill_chunk = 32 / batch;
        let budget = (2 * batch).max(32);
        let names: Vec<_> = (0..batch).map(|index| format!("{root}-{index}")).collect();
        let mut reference = None;
        for &width in widths {
            configuration.speculative_tokens = width;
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
                            slot,
                        )?);
                    }
                    tests::measure_batch(
                        engine, prompts, trial, budget, "context", "greedy", cached,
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
                println!("batch-throughput {report}");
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
            && batches.iter().all(|batch| [1, 8, 32].contains(batch)),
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
    println!(
        "\ncontext-profile {}",
        profile(&mut private, &engine.configuration()?.model_name)?
    );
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
fn context_benchmark_window() -> Result<()> {
    assert_eq!(window(100, 16)?, 1_048_576);
    assert_eq!(window(1_000_000, 16)?, 1_048_576);
    assert_eq!(window(100, 393_216)?, 1_048_576);
    assert_eq!(window(655_360, 393_216)?, 1_048_576);
    assert_eq!(window(1_000_000, 48_576)?, 1_048_576);
    assert!(window(655_361, 393_216).is_err());
    assert!(window(1_000_000, 48_577).is_err());
    assert!(window(1_000_000, 393_216).is_err());
    assert!(window(100, 393_217).is_err());
    assert!(window(1_000_000, 1).is_err());
    Ok(())
}
