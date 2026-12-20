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
    let directory = std::env::var("DEEPX_INFER_BENCHMARK_STORE")?;
    let mut engine = Engine::load(Store::open(Path::new(&directory))?)?;
    engine.readback = crate::storage::cuda_memory::Readback::RejectInference;
    Ok(engine)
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

#[test]
#[ignore = "requires a published target and draft model"]
fn mixed_requests() -> Result<()> {
    let mut engine = engine()?;
    let run = rand::random::<u64>();
    let mut prompts = Vec::new();
    let mut indices = Vec::new();
    let mut references = Vec::new();
    let mut sessions = Vec::new();
    let mut pending = Vec::new();
    for (index, (length, width)) in [(21, 5), (9, 3), (16, 1), (13, 5), (7, 0)]
        .into_iter()
        .enumerate()
    {
        let name = format!("mixed-{run}-{index}");
        let messages = [Message::user(format!(
            "从{}开始，按顺序写下五十个数字，逗号隔开。{}",
            11 + index,
            "不要解释。".repeat(index)
        ))];
        let mut configuration = engine.configuration()?;
        configuration.maximum_requests = 5;
        configuration.maximum_batch_tokens = 16;
        configuration.prefill_chunk = 8;
        configuration.matching_tokens = engine.plan.context;
        configuration.maximum_new_tokens = length;
        configuration.speculative_tokens = 0;
        configuration.reuse_prompt = false;
        if index == 3 {
            configuration.grammar = "[0-9]{12}".into();
            configuration.temperature = 0.7;
            configuration.seed = 3701;
        }
        let reference = engine.chat(&name, &messages, configuration.clone())?;
        references.push(engine.generate(reference, |_| Ok(()))?);
        configuration.speculative_tokens = width;
        configuration.reuse_prompt = index == 1;
        if !configuration.reuse_prompt {
            engine.release(&name)?;
        }
        let mut prompt = engine.chat(&name, &messages, configuration)?;
        sessions.push(name);
        if index < 3 {
            while prompt.first_sample.is_none() {
                engine.step(std::slice::from_mut(&mut prompt))?;
            }
            indices.push(index);
            prompts.push(prompt);
        } else {
            pending.push((index, prompt));
        }
    }
    let mut steps = 0;
    let mut peak = 0;
    let mut replayed = 0;
    let mut proposed = 0;
    let mut accepted = 0;
    while !prompts.is_empty() {
        if let Some((index, prompt)) = pending.pop() {
            indices.push(index);
            prompts.push(prompt);
        }
        prompts.rotate_left(1);
        indices.rotate_left(1);
        peak = peak.max(prompts.len());
        let positions = prompts
            .iter()
            .map(|prompt| prompt.session.position())
            .collect::<Vec<_>>();
        let decoding = prompts
            .iter()
            .map(|prompt| prompt.first_sample.is_some())
            .collect::<Vec<_>>();
        let started = Instant::now();
        engine.step(&mut prompts)?;
        let elapsed = started.elapsed().as_secs_f64();
        let mut advanced = 0;
        for (prompt, position) in prompts.iter().zip(&positions) {
            ensure!(
                prompt.session.position() > *position,
                "request stalled in mixed batch"
            );
            advanced += prompt.session.position() - position;
        }
        ensure!(advanced <= 16, "mixed batch exceeds row budget");
        println!(
            "mixed-step {}",
            serde_json::json!({
                "step":steps,"requests":indices,"decoding":decoding,"advanced":advanced,"seconds":elapsed
            })
        );
        steps += 1;
        for row in (0..prompts.len()).rev() {
            let prompt = &prompts[row];
            let index = indices[row];
            let expected = &references[index];
            ensure!(
                expected
                    .tokens
                    .starts_with(&prompt.history[prompt.prompt_tokens..]),
                "mixed output request={index} step={steps}"
            );
            if prompt.first_sample.is_some() {
                ensure!(
                    prompt.session.position() + 1 == prompt.history.len(),
                    "mixed cache request={index} step={steps}"
                );
            }
            if prompt.done() {
                indices.remove(row);
                let result = engine.finish(prompts.remove(row), false)?;
                engine.release(&sessions[index])?;
                ensure!(
                    result.tokens == expected.tokens
                        && result.text == expected.text
                        && result.stopped == expected.stopped,
                    "mixed completion request={index}"
                );
                let activity = result.decoding;
                match index {
                    1 => replayed = activity.session_proposals,
                    4 => ensure!(activity.proposed_tokens == 0, "disabled request drafted"),
                    _ => ensure!(
                        activity.model_proposals > 0,
                        "missing model proposals request={index}"
                    ),
                }
                proposed += activity.model_proposals;
                accepted += activity.model_accepted_tokens;
            }
        }
    }
    println!(
        "mixed requests peak={peak} steps={steps} replayed={replayed} proposed={proposed} accepted={accepted}"
    );
    ensure!(
        peak == 5 && replayed > 0 && proposed > accepted,
        "missing mixed verification coverage"
    );
    Ok(())
}
