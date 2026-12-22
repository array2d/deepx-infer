use super::*;

mod batch;

pub(super) fn prepare(
    engine: &mut Engine,
    name: &str,
    length: usize,
    chunk: usize,
) -> Result<Prompt> {
    let mut configuration = engine.benchmark_configuration()?;
    configuration.maximum_requests = 3;
    configuration.maximum_batch_tokens = chunk.max(32);
    configuration.prefill_rows = configuration.maximum_batch_tokens;
    configuration.prefill_chunk = chunk;
    configuration.maximum_new_tokens = 16;
    configuration.maximum_context_tokens = engine.plan.context;
    configuration.speculative_tokens = 0;
    configuration.reuse_prompt = false;

    let render = |padding: usize| {
        let message = Message::user(format!(
            "hello{}\n从 11 开始连续列出一百个整数，用逗号分隔。",
            " hello".repeat(padding)
        ));
        engine.plan.template.render(&[message], &configuration)
    };
    let base = engine
        .tokenizer
        .encode(render(0)?, false)
        .map_err(anyhow::Error::from_boxed)?
        .len();
    let text = render(
        length
            .checked_sub(base)
            .context("chat template exceeds benchmark length")?,
    )?;
    let prompt = engine.prepare(name, &text, configuration)?;
    ensure!(
        prompt.prompt_tokens == length && prompt.cached == 0,
        "expected {length} fresh tokens, got {} with {} cached",
        prompt.prompt_tokens,
        prompt.cached
    );
    Ok(prompt)
}

fn prefill(engine: &mut Engine, prompt: &mut Prompt) -> Result<f64> {
    let length = prompt.prompt_tokens;
    let chunk = prompt.configuration.prefill_chunk;
    let started = Instant::now();
    for step in 1..=length.div_ceil(chunk) {
        engine.step(std::slice::from_mut(prompt))?;
        let position = (chunk * step).min(length);
        ensure!(
            prompt.session.position() == position
                && prompt.first_sample.is_some() == (position == length),
            "invalid prefill at {length}/{chunk} step {step}"
        );
    }
    Ok(started.elapsed().as_secs_f64())
}

fn measure(
    engine: &mut Engine,
    name: &str,
    length: usize,
    chunk: usize,
    trial: usize,
    reference: &mut Vec<u32>,
) -> Result<bool> {
    let mut prompt = prepare(engine, name, length, chunk)?;
    let started = prompt.started;
    let mut intervals = Vec::with_capacity(prompt.configuration.maximum_new_tokens - 1);
    let seconds = prefill(engine, &mut prompt)?;
    let mut previous = Instant::now();
    while !prompt.done() {
        engine.step(std::slice::from_mut(&mut prompt))?;
        let now = Instant::now();
        intervals.push((now - previous).as_secs_f64());
        previous = now;
    }
    let generation = engine.finish(prompt, false)?;
    let elapsed = started.elapsed().as_secs_f64();
    if reference.is_empty() {
        reference.clone_from(&generation.tokens);
    }
    let matches = generation.tokens == *reference && generation.tokens.len() == 16;
    let report = serde_json::json!({
        "prompt_tokens": length, "chunk": chunk, "trial": trial, "warmup": trial == 0,
        "prefill_steps": length.div_ceil(chunk), "prefill_seconds": seconds,
        "prefill_tokens_per_second": length as f64 / seconds,
        "first_token_seconds": generation.first_token_seconds, "inter_token_seconds": intervals,
        "decode_tokens_per_second": generation.decode_tokens_per_second,
        "tokens_per_second": generation.tokens.len() as f64 / elapsed,
        "tokens": generation.tokens, "matches": matches
    });
    println!("chunked-prefill {report}");
    Ok(matches)
}

fn mixed(engine: &mut Engine, names: &[String; 3], references: &[Vec<u32>; 2]) -> Result<()> {
    let mut decoder = prepare(engine, &names[2], 496, 128)?;
    prefill(engine, &mut decoder)?;
    let mut prompts = [
        prepare(engine, &names[0], 129, 128)?,
        prepare(engine, &names[1], 129, 128)?,
        decoder,
    ];
    for expected in [[64, 63, 497], [128, 126, 498], [129, 129, 499]] {
        engine.step(&mut prompts)?;
        assert_eq!(
            prompts.each_ref().map(|prompt| prompt.session.position()),
            expected
        );
    }
    for (prompt, reference) in
        prompts
            .into_iter()
            .zip([&references[0], &references[0], &references[1]])
    {
        let generation = engine.generate(prompt, |_| Ok(()))?;
        ensure!(
            generation.tokens == *reference,
            "mixed batch mismatch for {} tokens: {:?} vs {reference:?}",
            generation.prompt_tokens,
            generation.tokens
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an isolated benchmark on a published model"]
fn throughput() -> Result<()> {
    let mut engine = Engine::load(Store::benchmark()?)?;
    let run = rand::random::<u64>();
    let names = [
        format!("prefill-{run}"),
        format!("second-{run}"),
        format!("decode-{run}"),
    ];
    let mut references = [Vec::new(), Vec::new()];
    let mut mismatches = 0;
    for (length, reference) in [129usize, 496].into_iter().zip(&mut references) {
        for chunk in [1, 4, 8, 16, 32, 64, 128] {
            for trial in 0..4 {
                let result = measure(&mut engine, &names[0], length, chunk, trial, reference);
                engine.release(&names[0])?;
                mismatches += usize::from(!result?);
            }
        }
    }
    let result = mixed(&mut engine, &names, &references);
    for name in &names {
        engine.release(name)?;
    }
    result?;
    ensure!(
        mismatches == 0,
        "{mismatches} chunked prefill token mismatches"
    );
    Ok(())
}

fn indexed_generation(
    engine: &mut Engine,
    name: &str,
    length: usize,
    chunk: usize,
    reopen: bool,
) -> Result<Vec<u32>> {
    let mut prompt = prepare(engine, name, length, chunk)?;
    if reopen {
        prompt.configuration.prefill_chunk = 1;
        engine.step(std::slice::from_mut(&mut prompt))?;
        prompt.configuration.prefill_chunk = chunk;
        while prompt.session.position() < 1025 {
            engine.step(std::slice::from_mut(&mut prompt))?;
        }
        ensure!(
            prompt.session.position() == 1025,
            "missed half-pair checkpoint"
        );
        prompt.session.commit(engine.store.storage())?;
        prompt.session = Session::start(
            engine.store.storage(),
            name,
            &prompt.history,
            length + 16,
            engine.plan.layout.with_prefill(chunk)?,
            true,
        )?;
        ensure!(prompt.session.position() == 1025, "index checkpoint lost");
    }
    let generation = engine.generate(prompt, |_| Ok(()))?;
    ensure!(generation.tokens.len() == 16, "early stop at {length}");
    println!(
        "indexed-generation {}",
        serde_json::json!({"prompt_tokens":length,"chunk":chunk,"reopened":reopen,"tokens":generation.tokens,"first_token_seconds":generation.first_token_seconds,"decode_tokens_per_second":generation.decode_tokens_per_second})
    );
    Ok(generation.tokens)
}

fn indexed_engine(context: usize) -> Result<Engine> {
    use crate::nn::modules::transformer::deepseek;
    let mut store = Store::benchmark()?;
    let (catalog, tokenizer) = Catalog::load(&mut store)?;
    let decoder = deepseek::Decoder::with_context(&mut store, context)?;
    Engine::from_decoder(
        InferenceStore::open(store)?,
        catalog.weights,
        tokenizer,
        Box::new(decoder),
    )
}

#[test]
#[ignore = "requires the complete DeepSeek model and separate indexer publication"]
fn indexed_context() -> Result<()> {
    let mut engine = indexed_engine(4096)?;
    let name = format!("index-{}", rand::random::<u64>());
    let mut generate = |length, chunk, reopen| {
        let result = indexed_generation(&mut engine, &name, length, chunk, reopen);
        engine.release(&name)?;
        result
    };
    generate(496, 32, false)?;
    let reference = generate(1032, 32, false)?;
    ensure!(
        generate(1032, 1, false)? == reference,
        "single token differs from chunk 32"
    );
    ensure!(
        generate(1032, 32, true)? == reference,
        "checkpoint differs from continuous execution"
    );
    let full = generate(4080, 32, false)?;
    for chunk in [16, 64, 128, 256, 512, 1024] {
        ensure!(
            generate(4080, chunk, false)? == full,
            "4K chunk {chunk} mismatch"
        );
    }
    ensure!(
        generate(4080, 512, true)? == full,
        "4K odd checkpoint mismatch"
    );
    Ok(())
}

fn retrieval(engine: &mut Engine, context: usize) -> Result<(String, Configuration)> {
    let mut configuration = engine.configuration()?;
    configuration.maximum_context_tokens = context;
    configuration.maximum_new_tokens = 64;
    configuration.maximum_batch_tokens = 32;
    configuration.prefill_chunk = 32;
    configuration.speculative_tokens = 0;
    configuration.reuse_prompt = false;
    configuration.temperature = 0.0;
    configuration.reasoning_effort = 0;
    let target = context - configuration.maximum_new_tokens;
    let archive: String = (0..256)
        .map(|i| {
            format!(
                "观测站{}报告，风速{}米每秒，气温{}摄氏度，相对湿度{}%。\n",
                i + 1,
                (i * 17) % 31,
                (i * 13) % 45,
                (i * 7) % 97
            )
        })
        .collect();
    let count = |text: &str| -> Result<usize> {
        Ok(engine
            .tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::from_boxed)?
            .len())
    };
    let render = |records: &str, padding: usize| -> Result<String> {
        let message = Message::user(format!(
            "请查阅观测记录。\n琥珀站的观测编号为572913。\n{records}钴蓝站的观测编号为841625。\n{records}{}\n翠绿站的观测编号为369047。\n请按琥珀、钴蓝、翠绿顺序列出三个观测编号，随后用一百字概括气象记录。",
            " hello".repeat(padding)
        ));
        engine.plan.template.render(&[message], &configuration)
    };
    let repeats = target / (2 * count(&archive)?);
    let mut records = archive.repeat(repeats);
    while count(&render(&records, 1)?)? > target {
        records.truncate(records.len() - archive.len());
    }
    let remaining = target - count(&render(&records, 1)?)?;
    let line = archive.lines().next().unwrap().to_owned() + "\n";
    records.push_str(&line.repeat(remaining / (2 * count(&line)? + 2)));
    let base = count(&render(&records, 1)?)? - 1;
    let text = render(
        &records,
        target
            .checked_sub(base)
            .context("retrieval template exceeds target")?,
    )?;
    Ok((text, configuration))
}

fn run_segmented(
    engine: &mut Engine,
    name: &str,
    branch: &str,
    mut prompt: Prompt,
) -> Result<(Generation, usize)> {
    let context = prompt.configuration.maximum_context_tokens;
    let target = context - prompt.configuration.maximum_new_tokens;
    ensure!(
        prompt.prompt_tokens == target && prompt.cached == 0,
        "retrieval length {} expected {target}",
        prompt.prompt_tokens
    );
    let reopen = context - 256 + 1;
    let fork = reopen - prompt.configuration.prefill_chunk;
    let mut start = 0;
    let mut elapsed = 0.;
    for end in [
        512, 1026, 4096, 8192, 16385, 32769, 65537, 131073, 262145, 524289, 786433,
    ]
    .into_iter()
    .filter(|&end| end < fork)
    .chain([fork, reopen, target])
    {
        let timer = Instant::now();
        while prompt.session.position() < end {
            prompt.configuration.prefill_chunk = 32.min(end - prompt.session.position());
            engine.step(std::slice::from_mut(&mut prompt))?;
        }
        ensure!(prompt.session.position() == end, "incorrect chunk boundary");
        let seconds = timer.elapsed().as_secs_f64();
        elapsed += seconds;
        println!(
            "prefill start={start} end={end} seconds={seconds:.6} tokens_per_second={:.3}",
            (end - start) as f64 / seconds
        );
        if end < target && (end >= 32769 || end >= fork) {
            let timer = Instant::now();
            prompt.session.commit(engine.store.storage())?;
            if end == fork {
                crate::storage::session::fork(engine.store.storage(), name, branch)?;
            }
            prompt.session = Session::start(
                engine.store.storage(),
                name,
                &prompt.history,
                context,
                engine.plan.layout,
                true,
            )?;
            ensure!(prompt.session.position() == end, "checkpoint lost at {end}");
            println!(
                "reopened position={end} seconds={:.6}",
                timer.elapsed().as_secs_f64()
            );
        }
        start = end;
    }
    let result = engine.generate(prompt, |_| Ok(()))?;
    println!(
        "prefill tokens_per_second={:.3} first_token_seconds={:.6} decode_tokens_per_second={:?}",
        target as f64 / elapsed,
        result.first_token_seconds,
        result.decode_tokens_per_second
    );
    Ok((result, fork))
}

fn last_position(
    engine: &mut Engine,
    branch: &str,
    fork: usize,
    mut input: Vec<u32>,
    mut configuration: Configuration,
) -> Result<()> {
    let context = configuration.maximum_context_tokens;
    input.extend_from_within(..configuration.maximum_new_tokens - 1);
    ensure!(input.len() + 1 == context, "incorrect last position");
    batch::with_forks(engine, branch, 2, |engine, names| {
        let name = &names[0];
        configuration.maximum_new_tokens = 2;
        let overflow = engine.prepare_tokens(name, &input, configuration.clone(), Instant::now());
        ensure!(
            overflow.is_err_and(|error| error.to_string() == "invalid prompt or context length"),
            "unexpected overflow result"
        );
        configuration.maximum_new_tokens = 1;
        let mut requests = names
            .iter()
            .zip([32, 1])
            .map(|(name, chunk)| {
                configuration.prefill_chunk = chunk;
                let prompt =
                    engine.prepare_tokens(name, &input, configuration.clone(), Instant::now())?;
                ensure!(
                    prompt.cached == fork,
                    "expected fork {fork}, restored {} before chunk {chunk}",
                    prompt.cached
                );
                Ok(prompt)
            })
            .collect::<Result<Vec<_>>>()?;
        for prompt in &mut requests {
            while !prompt.done() {
                engine.step(std::slice::from_mut(prompt))?;
            }
            ensure!(
                prompt.history.len() == context,
                "incorrect generation length"
            );
        }
        let last = requests[0].history[context - 1];
        ensure!(
            requests[1].history[context - 1] == last,
            "last token mismatch at {context}"
        );
        println!(
            "context-limit input={} generated=1 token={last} rejected={}",
            input.len(),
            context + 1
        );
        Ok(())
    })
}

fn segmented_generation(
    engine: &mut Engine,
    context: usize,
    measure_batches: bool,
) -> Result<Generation> {
    let name = format!("segments-{}", rand::random::<u64>());
    let branch = format!("{name}-continuous");
    let (text, mut configuration) = retrieval(engine, context)?;
    let prompt = engine.prepare(&name, &text, configuration.clone())?;
    let input = prompt.history.clone();
    let generation = run_segmented(engine, &name, &branch, prompt);
    engine.release(&name)?;
    let compared = generation.and_then(|(result, fork)| {
        configuration.reuse_prompt = true;
        if measure_batches {
            batch::measure(engine, &branch, fork, &text, configuration.clone(), &result)?;
        }
        last_position(engine, &branch, fork, input, configuration.clone())?;
        let continuous = engine.prepare(&branch, &text, configuration)?;
        ensure!(
            continuous.cached == fork,
            "expected fork at {fork}, got {}",
            continuous.cached
        );
        let reference = engine.generate(continuous, |_| Ok(()))?;
        ensure!(
            result.tokens == reference.tokens,
            "different tokens after fork at {fork}: {:?} vs {:?}",
            result.tokens,
            reference.tokens
        );
        println!("replay fork={fork} compared={}", result.tokens.len());
        Ok(result)
    });
    engine.release(&branch)?;
    compared
}

#[test]
#[ignore = "requires an isolated benchmark on a published model with at least 4096 positions"]
fn replay_context() -> Result<()> {
    let mut engine = Engine::load(Store::benchmark()?)?;
    let result = segmented_generation(&mut engine, 4096, true)?;
    ensure!(!result.tokens.is_empty(), "empty comparison");
    Ok(())
}

fn verify_retrieval(result: Generation) -> Result<()> {
    let positions = ["572913", "841625", "369047"].map(|code| result.text.find(code));
    println!(
        "retrieval input={} generated={} positions={positions:?} output={:?}",
        result.prompt_tokens,
        result.tokens.len(),
        result.text
    );
    ensure!(result.tokens.len() == 64, "early stop before full context");
    ensure!(
        matches!(positions, [Some(first), Some(middle), Some(last)] if first < middle && middle < last),
        "missing or unordered retrieval result"
    );
    Ok(())
}

#[test]
#[ignore = "requires published DeepSeek, indexer and explicit context length"]
fn segmented_context() -> Result<()> {
    verify_context(false)
}

#[test]
#[ignore = "requires published DeepSeek, indexer and explicit context length"]
fn segmented_batch() -> Result<()> {
    verify_context(true)
}

fn verify_context(measure_batches: bool) -> Result<()> {
    use crate::nn::modules::transformer::deepseek::index::CONTEXT_TOKENS;
    let context = std::env::var("DEEPX_INFER_CONTEXT_TOKENS")?.parse()?;
    ensure!(
        (4096..=CONTEXT_TOKENS).contains(&context),
        "benchmark context outside 4096..={CONTEXT_TOKENS}"
    );
    let mut engine = indexed_engine(context)?;
    verify_retrieval(segmented_generation(&mut engine, context, measure_batches)?)
}
