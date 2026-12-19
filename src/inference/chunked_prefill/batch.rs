use super::*;
use crate::storage::{cuda_memory::synchronize, session::fork};

const SIZES: &[usize] = &[1, 4, 8, 16, 32];
const STEPS: usize = 24;

pub(super) fn with_forks(
    engine: &mut Engine,
    source: &str,
    count: usize,
    run: impl FnOnce(&mut Engine, &[String]) -> Result<()>,
) -> Result<()> {
    let mut names = Vec::with_capacity(count);
    let result = (|| {
        for index in 0..count {
            let name = format!("{source}-{index}");
            fork(engine.store.storage(), source, &name)?;
            names.push(name);
        }
        run(engine, &names)
    })();
    for name in names {
        engine.release(&name)?;
    }
    result
}

pub(super) fn measure(
    engine: &mut Engine,
    branch: &str,
    checkpoint: usize,
    text: &str,
    mut configuration: Configuration,
    reference: &Generation,
) -> Result<()> {
    let base = reference.prompt_tokens;
    let maximum = configuration.maximum_batch_tokens;
    ensure!(
        reference.tokens.len() >= maximum + STEPS + 2,
        "insufficient reference tokens"
    );
    with_forks(engine, branch, 1, |engine, roots| {
        let root = &roots[0];
        let mut seed = engine.prepare(root, text, configuration.clone())?;
        ensure!(seed.cached == checkpoint, "unexpected batch prefix");
        while seed.first_sample.is_none() {
            engine.step(std::slice::from_mut(&mut seed))?;
        }
        ensure!(
            seed.history[base..] == reference.tokens[..1],
            "prefix token mismatch"
        );
        seed.session.commit(engine.store.storage())?;
        seed.history.truncate(base);
        seed.history.extend_from_slice(&reference.tokens);
        configuration.maximum_requests = maximum;
        configuration.maximum_new_tokens = STEPS + 2;
        let request = |engine: &mut Engine, name: &str, known: usize| -> Result<Prompt> {
            let input = &seed.history[..base + known];
            let prompt =
                engine.prepare_tokens(name, input, configuration.clone(), Instant::now())?;
            ensure!(
                prompt.cached == base,
                "expected {base} cached tokens, got {}",
                prompt.cached
            );
            Ok(prompt)
        };
        for &chunk in SIZES {
            with_forks(engine, root, 4, |engine, names| {
                let mut times = [0.; 4];
                for (name, seconds) in names.iter().zip(&mut times) {
                    let mut prompt = request(engine, name, maximum + 1)?;
                    prompt.configuration.prefill_chunk = chunk;
                    synchronize()?;
                    let start = Instant::now();
                    for _ in 0..maximum / chunk {
                        engine.step(std::slice::from_mut(&mut prompt))?;
                    }
                    synchronize()?;
                    *seconds = start.elapsed().as_secs_f64();
                    ensure!(
                        prompt.session.position() == base + maximum
                            && prompt.first_sample.is_none(),
                        "prefill boundary mismatch"
                    );
                    engine.step(std::slice::from_mut(&mut prompt))?;
                    ensure!(
                        prompt.history[base..] == reference.tokens[..maximum + 2],
                        "prefill mismatch chunk={chunk}"
                    );
                }
                times[1..].sort_unstable_by(f64::total_cmp);
                println!(
                    "prefill prefix={base} batch_tokens={chunk} tokens={maximum} tokens_per_second={:.3}",
                    maximum as f64 / times[2]
                );
                Ok(())
            })?;
        }
        with_forks(engine, root, 2, |engine, names| {
            let mut pair = [
                request(engine, &names[0], 1)?,
                request(engine, &names[1], 31)?,
            ];
            engine.step(&mut pair[..1])?;
            let start = Instant::now();
            engine.step(&mut pair)?;
            ensure!(
                pair[0].history[base..] == reference.tokens[..3]
                    && pair[1].history[base..] == reference.tokens[..32],
                "mixed output mismatch"
            );
            println!(
                "mixed prefix={base} prefill=31 decode=1 seconds={:.6}",
                start.elapsed().as_secs_f64()
            );
            Ok(())
        })?;
        for &batch in SIZES {
            with_forks(engine, root, batch, |engine, names| {
                let mut prompts = Vec::with_capacity(batch);
                for (index, name) in names.iter().enumerate() {
                    let mut prompt = request(engine, name, index + 1)?;
                    engine.step(std::slice::from_mut(&mut prompt))?;
                    prompts.push(prompt);
                }
                let mappings: usize = prompts
                    .iter()
                    .map(|prompt| prompt.session.device_page_hits())
                    .sum();
                engine.step(&mut prompts)?;
                let mut intervals = [0.; STEPS];
                for interval in &mut intervals {
                    let start = Instant::now();
                    engine.step(&mut prompts)?;
                    *interval = start.elapsed().as_secs_f64();
                }
                for (index, prompt) in prompts.iter().enumerate() {
                    ensure!(
                        prompt.done()
                            && prompt.history[base..] == reference.tokens[..index + 1 + STEPS + 2],
                        "decode mismatch batch={batch} request={index}"
                    );
                }
                let seconds: f64 = intervals.iter().sum();
                intervals.sort_unstable_by(f64::total_cmp);
                println!(
                    "decode prefix={base} batch={batch} mapped_pages={mappings} steps={STEPS} tokens_per_second={:.3} per_request={:.3} p95_ms={:.3}",
                    (batch * STEPS) as f64 / seconds,
                    STEPS as f64 / seconds,
                    intervals[(STEPS * 95).div_ceil(100) - 1] * 1000.
                );
                Ok(())
            })?;
        }
        Ok(())
    })
}
