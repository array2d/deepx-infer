mod pipeline;

use super::*;
use crate::inference::{
    Configuration, Generation,
    context::{benchmark_engine, inputs},
    speculation::calibration::{hexadecimal, window},
};
use anyhow::Context;
use std::{
    env,
    net::{IpAddr, SocketAddr, TcpListener},
};

fn open() -> Result<Connection> {
    let endpoint: SocketAddr = env::var("DEEPX_INFER_HANDOFF_PREFILL")?.parse()?;
    let peer: IpAddr = env::var("DEEPX_INFER_HANDOFF_DECODE")?.parse()?;
    ensure!(
        !endpoint.ip().is_unspecified() && endpoint.ip() != peer,
        "use two distinct endpoints"
    );
    let deadline = Duration::from_secs(180);
    let (control, prefill) = match env::var("DEEPX_INFER_HANDOFF_ROLE")?.as_str() {
        "prefill" => {
            let listener = TcpListener::bind(endpoint)?;
            println!("handoff-listening");
            let (stream, address) = listener.accept()?;
            ensure!(address.ip() == peer, "unexpected peer");
            (stream, true)
        }
        "decode" => (TcpStream::connect_timeout(&endpoint, deadline)?, false),
        _ => anyhow::bail!("invalid handoff role"),
    };
    let fingerprint = env::var("DEEPX_INFER_HANDOFF_MODEL")?;
    ensure!(
        fingerprint.len() == 64 && fingerprint.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid model fingerprint"
    );
    Connection::open(
        control,
        Sha256::digest(fingerprint.as_bytes()).into(),
        prefill,
        deadline,
    )
}

fn finish(engine: &mut Engine, mut prompt: Prompt) -> Result<Generation> {
    while !prompt.done() {
        engine.step(std::slice::from_mut(&mut prompt))?;
    }
    let generation = engine.finish(prompt, true)?;
    ensure!(
        generation.tokens.len() == 16 && !generation.stopped,
        "incomplete output"
    );
    Ok(generation)
}

fn fingerprint(tokens: &[u32]) -> String {
    hexadecimal(Sha256::new().chain_update(bytemuck::cast_slice(tokens)))
}

fn report(trial: usize, mode: &str, generation: &Generation, elapsed: Duration) {
    println!(
        "handoff-generation {}",
        serde_json::json!({
            "trial":trial,"mode":mode,"input":generation.prompt_tokens,
            "output":generation.tokens.len(),"tokens_sha256":fingerprint(&generation.tokens),
            "first_token_seconds":generation.first_token_seconds,
            "decode_tokens_per_second":generation.decode_tokens_per_second,
            "seconds":elapsed.as_secs_f64()
        })
    );
}

fn trial(
    link: &mut Connection,
    engine: &mut Engine,
    configuration: &Configuration,
    input: &[u32],
    name: &str,
    trial: usize,
) -> Result<()> {
    agree(&mut link.control, b"baseline")?;
    let started = Instant::now();
    let prompt = engine.prepare_tokens(name, input, configuration.clone(), started)?;
    let baseline = finish(engine, prompt)?;
    report(trial, "continuous", &baseline, started.elapsed());
    agree(&mut link.control, fingerprint(&baseline.tokens).as_bytes())?;
    let started = Instant::now();
    agree(&mut link.control, b"handoff")?;
    let prompt = engine.prepare_tokens(name, input, configuration.clone(), started)?;
    let request = trial as u64;
    let (prefill, measurement) = if link.rank == 0 {
        let (prefill, measurement) = link.send(request, engine, prompt)?;
        (Some(prefill.as_secs_f64()), measurement)
    } else {
        let (prompt, measurement) = link.receive(request, prompt)?;
        ensure!(
            prompt.session.position() + 1 == input.len(),
            "wrong decode position"
        );
        let decoded = finish(engine, prompt)?;
        report(trial, "split", &decoded, started.elapsed());
        ensure!(decoded.tokens == baseline.tokens, "split output changed");
        (None, measurement)
    };
    println!(
        "handoff-transfer {}",
        serde_json::json!({
            "trial":trial,"rank":link.rank,"bytes":measurement.bytes,"regions":measurement.regions,
            "devices":measurement.devices,"transfer_seconds":measurement.transfer.as_secs_f64(),
            "prefill_seconds":prefill
        })
    );
    agree(&mut link.control, b"validated")
}

fn setup() -> Result<(Connection, Engine, Configuration, usize)> {
    let length = env::var("DEEPX_INFER_BENCHMARK_LENGTH")?.parse::<usize>()?;
    ensure!(
        [100, 1000, 10000].contains(&length),
        "invalid handoff benchmark length"
    );
    let link = open()?;
    let mut engine = benchmark_engine(window(length, 16)?)?;
    let mut configuration = engine.benchmark_configuration()?;
    configuration.maximum_new_tokens = 16;
    configuration.speculative_tokens = 0;
    configuration.reuse_prompt = false;
    Ok((link, engine, configuration, length))
}

#[test]
#[ignore = "requires two isolated DeepSeek stores and GPU Direct RDMA between hosts"]
fn paired_generation() -> Result<()> {
    let (mut link, mut engine, configuration, length) = setup()?;
    let input = inputs(&engine, &configuration, length, 1, false)?.remove(0);
    ensure!(input.len() == length, "input length mismatch");
    println!(
        "handoff-config {}",
        serde_json::json!({
            "input":length,"input_sha256":fingerprint(&input),"sampling":configuration.sampling_report(),
            "chunk":configuration.prefill_chunk,"candidates":configuration.speculative_tokens,
            "rank":link.rank,"batch":1
        })
    );
    for number in 0..4 {
        let name = format!("paired-{:016x}", rand::random::<u64>());
        let result = trial(
            &mut link,
            &mut engine,
            &configuration,
            &input,
            &name,
            number,
        );
        engine.release_uncommitted(&name)?;
        result.with_context(|| format!("handoff trial {number}"))?;
    }
    let name = format!("cancel-{:016x}", rand::random::<u64>());
    let prepare = |engine: &mut Engine| {
        engine.prepare_tokens(&name, &input, configuration.clone(), Instant::now())
    };
    let prompt = prepare(&mut engine)?;
    let result = if link.rank == 0 {
        link.send(4, &mut engine, prompt).map(|_| ())
    } else {
        link.receive(5, prompt).map(|_| ())
    };
    let error = result.expect_err("accepted wrong request");
    ensure!(
        error.to_string() == "incompatible handoff",
        "unexpected cancellation error {error}"
    );
    let mut check = configuration;
    check.reuse_prompt = true;
    let fresh = engine.prepare_tokens(&name, &input, check, Instant::now())?;
    ensure!(
        fresh.session.position() == 0,
        "cancelled handoff became visible"
    );
    drop(fresh);
    engine.release_uncommitted(&name)?;
    println!("handoff-mismatch rejected=true reusable=true");
    Ok(())
}
