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
) -> Result<Vec<Vec<u32>>> {
    let code = engine.encode("fn sum(values: &[u32]) -> u32 { values.iter().sum() }\n")?;
    (0..batch)
        .map(|index| {
            let message = Message::user(format!(
                "{{source}}\n从 {} 开始连续列出一百个整数，用逗号分隔。",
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
) -> Result<()> {
    let mut configuration = engine.configuration()?;
    ensure!(configuration.greedy(), "greedy benchmark required");
    configuration.maximum_context_tokens = engine.plan.context;
    configuration.matching_tokens = engine.plan.context;
    configuration.maximum_new_tokens = 16;
    configuration.maximum_batch_tokens = 32;
    configuration.prefill_chunk = 32;
    configuration.speculative_tokens = 0;
    configuration.reuse_prompt = false;
    let inputs = inputs(engine, &configuration, length, *batches.last().unwrap())?;
    engine.request_capacity(&inputs[0], &configuration)?;
    let cached = length.saturating_sub(128);
    ensure!(
        inputs
            .iter()
            .all(|tokens| tokens.len() == length && tokens[..cached] == inputs[0][..cached]),
        "unequal shared prefix"
    );
    let mut digest = Sha256::new();
    for input in &inputs {
        digest.update(bytemuck::cast_slice(input));
    }
    println!(
        "context-input length={length} cached={cached} sha256={}",
        digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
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
        for &width in widths {
            configuration.speculative_tokens = width;
            for trial in 0..4 {
                let result = (|| {
                    let mut prompts = Vec::with_capacity(batch);
                    for (name, input) in names.iter().zip(&inputs) {
                        if cached > 0 {
                            crate::storage::session::fork(engine.store.storage(), root, name)?;
                        }
                        prompts.push(engine.prepare_tokens(
                            name,
                            input,
                            configuration.clone(),
                            Instant::now(),
                        )?);
                    }
                    tests::measure_batch(
                        engine, prompts, trial, budget, "context", "greedy", cached,
                    )
                })();
                for name in &names {
                    engine.release(name)?;
                }
                result?;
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
    let mut engine = benchmark_engine(1_048_576)?;
    let root = format!("context-{:016x}", rand::random::<u64>());
    let result = stage(&mut engine, &root, length, &batches, &widths);
    engine.release(&root)?;
    result
}
