use crate::inference::{Configuration, Engine, Message, Store};
use anyhow::{Result, ensure};
use std::{path::Path, time::Instant};

fn run(
    engine: &mut Engine,
    names: &[String],
    configuration: &Configuration,
    trial: usize,
) -> Result<Vec<Vec<u32>>> {
    let batch = names.len();
    let width = configuration.speculative_tokens;
    let mut prompts = Vec::with_capacity(batch);
    for (index, name) in names.iter().enumerate() {
        let input = Message::user(format!(
            "请从 {} 开始连续列出一百个整数，用逗号隔开，只输出数字和逗号。",
            index + 11
        ));
        prompts.push(engine.chat(name, &[input], configuration.clone())?);
    }
    let prompt_tokens = prompts
        .iter()
        .map(|prompt| prompt.prompt_tokens)
        .collect::<Vec<_>>();
    for prompt in &mut prompts {
        while prompt.first_sample.is_none() {
            engine.step(std::slice::from_mut(prompt))?;
        }
        ensure!(!prompt.done(), "draft comparison requires decode positions");
    }
    let mut times = Vec::new();
    let mut tokens = 0;
    let mut proposed = 0;
    let mut accepted = 0;
    let mut iterations = 0;
    let mut results = vec![Vec::new(); batch];
    let mut indices: Vec<_> = (0..batch).collect();
    let started = Instant::now();
    while !prompts.is_empty() {
        let start = Instant::now();
        engine.step(&mut prompts)?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
        iterations += prompts.len();
        for index in (0..prompts.len()).rev() {
            if prompts[index].done() {
                let prompt = prompts.remove(index);
                let row = indices.remove(index);
                let generated = prompt.history.len() - prompt.prompt_tokens;
                tokens += generated - 1;
                proposed += prompt.activity.model_proposals;
                accepted += prompt.activity.model_accepted_tokens;
                results[row] = prompt.history[prompt.prompt_tokens..].to_vec();
                ensure!(
                    prompt.session.position() + 1 == prompt.history.len(),
                    "incorrect verified cache length"
                );
            }
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    times.sort_unstable_by(f64::total_cmp);
    ensure!(width == 0 || proposed > 0, "model draft did not run");
    let report = serde_json::json!({
        "batch":batch,"width":width,"trial":trial,"temperature":configuration.temperature,
        "grammar":!configuration.grammar.is_empty(),"seed":configuration.seed,"decode_tokens":tokens,"prompt_tokens":prompt_tokens,
        "seconds":seconds,"tokens_per_second":tokens as f64/seconds,
        "step_p95_ms":times[(times.len()*95).div_ceil(100)-1],
        "steps":times.len(),"request_steps":iterations,"proposed":proposed,"accepted":accepted,
        "tokens_per_request_step":tokens as f64/iterations as f64,"output":results,
    });
    println!("draft-comparison {report}");
    Ok(results)
}

fn compare(
    engine: &mut Engine,
    mut configuration: Configuration,
    batch: usize,
    widths: &[usize],
    trials: usize,
) -> Result<()> {
    configuration.maximum_requests = batch;
    configuration.maximum_batch_tokens = 32;
    configuration.prefill_chunk = 32;
    configuration.matching_tokens = engine.plan.context;
    configuration.reuse_prompt = false;
    let run_id = rand::random::<u64>();
    let names: Vec<_> = (0..batch)
        .map(|index| format!("draft-{run_id}-{index}"))
        .collect();
    let mut reference = None;
    for &width in widths {
        configuration.speculative_tokens = width;
        for trial in 0..trials {
            let result = run(engine, &names, &configuration, trial);
            for name in &names {
                engine.release(name)?;
            }
            let result = result?;
            ensure!(
                reference.get_or_insert_with(|| result.clone()) == &result,
                "draft mismatch batch={batch} width={width} trial={trial}"
            );
        }
    }
    Ok(())
}

fn engine() -> Result<Engine> {
    let directory = std::env::var("INKSTONE_BENCHMARK_STORE")?;
    Engine::load(Store::open(Path::new(&directory))?)
}

#[test]
#[ignore = "requires a published target and draft model"]
fn sampling() -> Result<()> {
    let mut engine = engine()?;
    let mut configuration = engine.configuration()?;
    configuration.maximum_new_tokens = 16;
    ensure!(configuration.greedy(), "greedy baseline required");
    compare(&mut engine, configuration.clone(), 1, &[0, 1, 3, 5], 1)?;
    configuration.temperature = 0.7;
    configuration.seed = 3701;
    configuration.min_p = 0.03;
    configuration.top_p = 0.92;
    configuration.top_k = 20;
    configuration.presence_penalty = 0.25;
    configuration.frequency_penalty = 0.3;
    compare(&mut engine, configuration.clone(), 1, &[0, 5], 1)?;
    configuration.grammar = "[0-9]{12}".into();
    compare(&mut engine, configuration, 1, &[0, 5], 1)
}

#[test]
#[ignore = "requires an isolated published target and draft model"]
fn throughput() -> Result<()> {
    let mut engine = engine()?;
    let mut configuration = engine.configuration()?;
    configuration.maximum_new_tokens = 32;
    ensure!(configuration.greedy(), "greedy baseline required");
    for batch in [1, 4, 8] {
        compare(&mut engine, configuration.clone(), batch, &[0, 1, 3, 5], 4)?;
    }
    Ok(())
}
