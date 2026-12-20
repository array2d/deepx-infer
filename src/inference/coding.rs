use super::*;
use sha2::{Digest, Sha256};

const CONTEXT: usize = 32768;

fn tasks() -> [(String, usize); 4] {
    [
        (format!(
            "You are reviewing a real Rust inference scheduler. Here are the scheduler and its verification harness.\n\n{}\n\n{}\n\nTrace a mixed prefill and decode step through scheduling, proposal ranking, verification and cache rollback. Identify the invariants needed to replace Budget's full sort with an exact bounded selection. Give a concrete worked example with ties and a partially accepted prefix. Do not implement it yet.",
            include_str!("speculation.rs"), include_str!("speculation/verification.rs")
        ), 768),
        ("Implement that change as a complete standalone Rust 2024 module using only std. Provide pub fn allocate(conditional: &[&[f32]], available: usize) -> Result<Vec<usize>, &'static str>. Return additional row counts per request. Preserve f32 prefix multiplication, positive scores only, descending survival then ascending position then request index. Reject every non-finite or out-of-range probability. Avoid sorting the full candidate set. Include the integration patch for schedule separately.".into(), 2048),
        ("Review your implementation against the original ordering. Investigate available=0 with invalid input, NaN after a zero, subnormal underflow, empty rows, usize::MAX capacity, and repeated scores across positions. Trace [[1,1,0.5],[1,1],[1]] with 4 spare rows. Identify any faults and design deterministic differential tests. Do not assume your prior answer was correct.".into(), 1024),
        ("Ship the corrected self-contained Rust module, including the exact public signature, a full-sort reference in tests, the edge cases discussed, and a deterministic differential test that exercises varying budgets. No external crates, unsafe code, I/O or comments. Output only the complete source in a single Rust code block.".into(), 2048),
    ]
}

fn conversation(engine: &mut Engine, session: &str, width: usize, trial: usize) -> Result<()> {
    let mut configuration = engine.configuration()?;
    ensure!(configuration.greedy(), "coding requires greedy decoding");
    configuration.maximum_context_tokens = CONTEXT;
    configuration.maximum_requests = 1;
    configuration.maximum_batch_tokens = 32;
    configuration.prefill_chunk = 32;
    configuration.speculative_tokens = width;
    configuration.matching_tokens = CONTEXT;
    configuration.reuse_prompt = true;
    let mut messages = Vec::new();
    for (turn, (task, limit)) in tasks().into_iter().enumerate() {
        messages.push(Message::user(task));
        configuration.maximum_new_tokens = limit;
        let tokens = engine.chat_input(&messages, &configuration)?;
        let input = Sha256::digest(bytemuck::cast_slice(&tokens));
        let started = Instant::now();
        let mut prompt = engine.prepare_tokens(session, &tokens, configuration.clone(), started)?;
        let mut steps = Vec::new();
        while !prompt.done() {
            let decoding = prompt.first_sample.is_some();
            let step = Instant::now();
            engine.step(std::slice::from_mut(&mut prompt))?;
            if decoding {
                steps.push(step.elapsed().as_secs_f64() * 1000.);
            }
        }
        ensure!(
            prompt.session.position() + 1 == prompt.history.len(),
            "unverified tail"
        );
        let checkpoint = Instant::now();
        let result = engine.finish(prompt, false)?;
        let finished = Instant::now();
        steps.sort_unstable_by(f64::total_cmp);
        let report = serde_json::json!({
            "trial": trial, "turn": turn + 1, "width": width, "limit": limit,
            "input_sha256": input.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
            "wall_seconds": (finished - started).as_secs_f64(),
            "checkpoint_seconds": (finished - checkpoint).as_secs_f64(),
            "decode_steps": steps.len(),
            "step_p95_ms": steps.get((steps.len() * 95).div_ceil(100).saturating_sub(1)),
            "generation": result,
        });
        println!("coding-turn {report}");
        messages.push(Message::assistant(result.text));
    }
    Ok(())
}

#[test]
#[ignore = "requires a published model and a private benchmark plan"]
fn multi_turn() -> Result<()> {
    let width = std::env::var("DEEPX_INFER_BENCHMARK_DRAFT_WIDTH")?.parse()?;
    let mut store = Store::benchmark()?;
    let (catalog, tokenizer) = Catalog::load(&mut store)?;
    let decoder = catalog
        .architecture
        .load(&mut store, &catalog.weights, CONTEXT)?;
    let mut engine = Engine::from_decoder(
        InferenceStore::open(store)?,
        catalog.weights,
        tokenizer,
        decoder,
    )?;
    engine.readback = Readback::RejectInference;
    for trial in 0..4 {
        let session = format!("coding-{:016x}", rand::random::<u64>());
        let result = conversation(&mut engine, &session, width, trial);
        engine.release(&session)?;
        result?;
    }
    Ok(())
}
