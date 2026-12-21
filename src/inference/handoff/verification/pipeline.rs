use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Continuous,
    Replicas,
    Pipeline,
}

struct Request<'a> {
    index: usize,
    name: String,
    tokens: &'a [u32],
}

fn run(
    link: &mut Connection,
    engine: &mut Engine,
    configuration: &Configuration,
    requests: &[Request<'_>],
    trial: usize,
    mode: Mode,
    reference: &mut [String],
) -> Result<()> {
    let mut records = Vec::with_capacity(requests.len());
    agree(&mut link.control, format!("{mode:?}").as_bytes())?;
    let started = Instant::now();
    for current in requests {
        let index = current.index;
        let queue = started.elapsed().as_secs_f64();
        let prompt = engine.prepare_tokens(
            &current.name,
            current.tokens,
            configuration.clone(),
            started,
        )?;
        let request = (trial * reference.len() + index) as u64;
        let mut transfer = None;
        let mut prefill = None;
        let mut bytes = None;
        let generation = match (mode, link.rank) {
            (Mode::Pipeline, 0) => {
                let (compute, measurement) = link.send(request, engine, prompt)?;
                transfer = Some(measurement.transfer.as_secs_f64());
                bytes = Some(measurement.bytes);
                prefill = Some(compute.as_secs_f64());
                None
            }
            (Mode::Pipeline, _) => {
                let (prompt, measurement) = link.receive(request, prompt)?;
                transfer = Some(measurement.transfer.as_secs_f64());
                bytes = Some(measurement.bytes);
                Some(finish(engine, prompt)?)
            }
            _ => Some(finish(engine, prompt)?),
        };
        let completed = started.elapsed().as_secs_f64();
        let output = generation
            .as_ref()
            .map(|generation| fingerprint(&generation.tokens));
        if let Some(digest) = &output {
            match mode {
                Mode::Continuous if trial == 0 => reference[index] = digest.clone(),
                _ => ensure!(
                    reference[index] == *digest,
                    "changed output at request {index}"
                ),
            }
        }
        records.push(serde_json::json!({
            "index":index, "queue_seconds":queue,"completion_seconds":completed,
            "first_token_seconds":generation.as_ref().map(|g|g.first_token_seconds),
            "decode_tokens_per_second":generation.as_ref().and_then(|g|g.decode_tokens_per_second),
            "tokens_sha256":output,"prefill_seconds":prefill,"transfer_seconds":transfer,"bytes":bytes
        }));
    }
    let local_seconds = started.elapsed().as_secs_f64();
    agree(&mut link.control, b"finished")?;
    let paired_seconds = started.elapsed().as_secs_f64();
    println!(
        "handoff-pipeline {}",
        serde_json::json!({
            "trial":trial,"rank":link.rank,"mode":format!("{mode:?}"), "requests":records,
            "local_seconds":local_seconds,"paired_seconds":paired_seconds
        })
    );
    Ok(())
}

#[test]
#[ignore = "requires two isolated DeepSeek stores and GPU Direct RDMA between hosts"]
fn bounded_pipeline() -> Result<()> {
    let (mut link, mut engine, configuration, length) = setup()?;
    let requests = inputs(&engine, &configuration, length, 4, false)?;
    let hashes: Vec<_> = requests.iter().map(|input| fingerprint(input)).collect();
    ensure!(
        hashes.iter().collect::<BTreeSet<_>>().len() == requests.len(),
        "duplicate prompt"
    );
    agree(&mut link.control, hashes.concat().as_bytes())?;
    println!(
        "handoff-workload {}",
        serde_json::json!({
            "length":length,"output":16,"input_sha256":hashes,"sampling":configuration.sampling_report(),
            "chunk":configuration.prefill_chunk,"candidates":0,"inflight_per_worker":1
        })
    );
    let mut reference = vec![String::new(); requests.len()];
    for trial in 0..4 {
        for mode in [Mode::Continuous, Mode::Replicas, Mode::Pipeline] {
            let local: Vec<_> = requests
                .iter()
                .enumerate()
                .filter(|(index, _)| mode != Mode::Replicas || index % 2 == link.rank as usize)
                .map(|(index, tokens)| Request {
                    index,
                    name: format!("pipeline-{:016x}", rand::random::<u64>()),
                    tokens,
                })
                .collect();
            let result = run(
                &mut link,
                &mut engine,
                &configuration,
                &local,
                trial,
                mode,
                &mut reference,
            );
            for request in local {
                engine.release_uncommitted(&request.name)?;
            }
            result?;
            agree(&mut link.control, reference.concat().as_bytes())?;
        }
    }
    agree(&mut link.control, b"interrupt")?;
    if link.rank == 0 {
        link.control.shutdown(Shutdown::Write)?;
        let mut digest = [0u8; 32];
        link.control.read_exact(&mut digest)?;
    } else {
        let name = format!("disconnect-{:016x}", rand::random::<u64>());
        let prepare = |engine: &mut Engine| {
            engine.prepare_tokens(&name, &requests[0], configuration.clone(), Instant::now())
        };
        let interrupted = link.receive(16, prepare(&mut engine)?);
        let error = interrupted
            .err()
            .context("unexpected decode after disconnect")?;
        ensure!(
            error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof),
            "unexpected peer failure {error}"
        );
        let prompt = prepare(&mut engine)?;
        ensure!(
            fingerprint(&finish(&mut engine, prompt)?.tokens) == reference[0],
            "local recovery changed output"
        );
        engine.release_uncommitted(&name)?;
        println!("handoff-disconnect discarded=true local_recovery=true");
    }
    Ok(())
}
