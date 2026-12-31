use crate::inference::{
    Engine, Generation, Prompt,
    chat::Message,
    configuration::{CacheBudget, CacheReservation, Configuration, InferenceStore},
};
use crate::storage::{Store, session::Layout};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{Read, Write},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tiny_http_dh::{Header, Method, Request, Response, Server};

const CONNECTIONS: usize = crate::inference::configuration::ACTIVE_LIMIT + 2;
const STREAM_CHUNK_BYTES: usize = 16 * 1024;
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn request_shutdown(_: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::Relaxed);
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    model: String,
    messages: Option<Vec<Message>>,
    prompt: Option<Vec<u32>>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_k: Option<i64>,
    top_p: Option<f64>,
    min_p: Option<f64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    grammar: Option<String>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    session: Option<String>,
    speculative_tokens: Option<usize>,
}

impl Completion {
    fn apply_sampling(&self, settings: &mut Configuration) {
        settings.top_p = self.top_p.unwrap_or(settings.top_p);
        if self.prompt.is_some() || settings.reasoning_effort == 0 {
            settings.temperature = self.temperature.unwrap_or(settings.temperature);
            if let Some(limit) = self.top_k {
                settings.top_k = if limit == -1 {
                    usize::MAX
                } else {
                    limit as usize
                };
            }
            settings.min_p = self.min_p.unwrap_or(settings.min_p);
            settings.repetition_penalty = self
                .repetition_penalty
                .unwrap_or(settings.repetition_penalty);
            settings.presence_penalty = self.presence_penalty.unwrap_or(settings.presence_penalty);
            settings.frequency_penalty =
                self.frequency_penalty.unwrap_or(settings.frequency_penalty);
        } else if settings.top_p > 0.0 {
            settings.top_p = settings.top_p.max(0.95);
        }
    }
}

fn assistant_message(text: &str, thinking: bool) -> Value {
    if thinking {
        let (reasoning, answer) = text.split_once("</think>").unwrap_or((text, ""));
        return json!({"role":"assistant","reasoning_content":reasoning,"content":answer});
    }
    json!({"role":"assistant","content":text})
}

fn respond(request: Request, status: u16, value: Value) -> Result<()> {
    request.respond(
        Response::from_string(value.to_string())
            .with_status_code(status)
            .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
    )?;
    Ok(())
}

fn event(writer: &mut dyn Write, data: &str) -> Result<()> {
    let payload = format!("data: {data}\n\n");
    write!(writer, "{:x}\r\n{payload}\r\n", payload.len())?;
    writer.flush()?;
    Ok(())
}

enum Reply {
    Start(Sender<()>),
    Text(String),
    Finish(Generation),
    Error(u16, String),
}

struct Submission {
    session: Option<String>,
    input: Vec<u32>,
    configuration: Configuration,
    reply: Sender<Reply>,
    started: Instant,
}

fn temporary_chunk(value: &str) -> Option<usize> {
    let chunk = value.parse::<usize>().ok()?;
    (chunk.is_power_of_two() && (128..=8192).contains(&chunk)).then_some(chunk)
}

fn serve_request(
    mut request: Request,
    submissions: &Sender<Submission>,
    configuration: impl Fn() -> Result<Configuration>,
    temporary_batch: Option<usize>,
    encode: &impl Fn(&[Message], &Configuration) -> Result<Vec<u32>>,
) -> Result<()> {
    if STOP_REQUESTED.load(Ordering::Relaxed) {
        return respond(
            request,
            503,
            json!({"error":{"message":"server shutting down"}}),
        );
    }
    let raw = match (request.method(), request.url()) {
        (&Method::Get, "/health") => return respond(request, 200, json!({"status":"ok"})),
        (&Method::Get, "/v1/models") => {
            return respond(
                request,
                200,
                json!({"object":"list","data":[{"id":configuration()?.model_name,"object":"model","owned_by":"local"}]}),
            );
        }
        (&Method::Post, "/v1/chat/completions") => false,
        (&Method::Post, "/v1/completions") => true,
        _ => {
            return respond(
                request,
                404,
                json!({"error":{"message":"unknown endpoint"}}),
            );
        }
    };
    let mut settings = configuration()?;
    let parsed = (|| -> Result<Completion> {
        let mut bytes = Vec::new();
        request
            .as_reader()
            .take(settings.maximum_request_bytes + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= settings.maximum_request_bytes,
            "request too large"
        );
        let body: Completion = serde_json::from_slice(&bytes)?;
        ensure!(body.model == settings.model_name, "unknown model");
        ensure!(body.top_k.is_none_or(|k| k == -1 || k > 0), "invalid top_k");
        ensure!(
            body.stream_options.is_none() || body.stream.unwrap_or(settings.stream),
            "stream_options requires stream"
        );
        Ok(body)
    })();
    let body = match parsed {
        Ok(body) => body,
        Err(error) => return respond(request, 400, json!({"error":{"message":error.to_string()}})),
    };
    let thinking = !raw && settings.reasoning_effort > 0;
    let include_usage = body
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    body.apply_sampling(&mut settings);
    settings.grammar = body.grammar.unwrap_or(settings.grammar);
    settings.seed = body.seed.unwrap_or(settings.seed);
    settings.maximum_new_tokens = body.max_tokens.unwrap_or(settings.maximum_new_tokens);
    settings.speculative_tokens = body
        .speculative_tokens
        .unwrap_or(settings.speculative_tokens);
    settings.stream = body.stream.unwrap_or(settings.stream);
    let temporary =
        body.session.is_none() && !settings.reuse_prompt && settings.speculative_tokens == 0;
    if temporary && let Some(limit) = temporary_batch {
        settings.maximum_requests = limit;
        settings.decode_rows = settings.decode_rows.max(limit);
        settings.maximum_batch_tokens = settings.maximum_batch_tokens.max(limit);
    }
    if temporary && let Some(value) = std::env::var_os("DEEPX_INFER_TEMPORARY_CHUNK") {
        let Some(chunk) = temporary_chunk(&value.to_string_lossy()) else {
            return respond(
                request,
                400,
                json!({"error":{"message":"invalid temporary chunk"}}),
            );
        };
        settings.prefill_chunk = chunk;
    }
    let started = Instant::now();
    let input = match settings
        .validate()
        .and_then(|()| match (raw, body.messages, body.prompt) {
            (true, None, Some(tokens)) if !tokens.is_empty() => Ok(tokens),
            (false, Some(messages), None) => encode(&messages, &settings),
            _ => anyhow::bail!(
                "expected messages for chat or a nonempty token array for completions"
            ),
        }) {
        Ok(input) => input,
        Err(error) => return respond(request, 400, json!({"error":{"message":error.to_string()}})),
    };
    if thinking && body.max_tokens.is_none() {
        settings.maximum_new_tokens = settings
            .maximum_new_tokens
            .min(settings.maximum_context_tokens.saturating_sub(input.len()));
    }
    let (reply, events) = mpsc::channel();
    submissions.send(Submission {
        session: body.session,
        input,
        configuration: settings,
        reply,
        started,
    })?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let identifier = format!(
        "{}-{}",
        if raw { "cmpl" } else { "chatcmpl" },
        now.as_nanos()
    );
    let model = body.model;
    let envelope = |choices: Value| json!({"id":identifier,"object":if raw {"text_completion"} else {"chat.completion.chunk"},"created":now.as_secs(),"model":model,"choices":choices});
    let chunk = |delta: Value, finish: Option<&str>| {
        let choice = if raw {
            json!({"index":0,"text":delta["content"].as_str().unwrap_or(""),"logprobs":null,"finish_reason":finish})
        } else {
            json!({"index":0,"delta":delta,"finish_reason":finish})
        };
        envelope(json!([choice])).to_string()
    };
    match events.recv()? {
        Reply::Error(status, message) => {
            respond(request, status, json!({"error":{"message":message}}))
        }
        Reply::Finish(generation) => {
            if raw {
                let mut response = envelope(
                    json!([{"index":0,"text":generation.text,"logprobs":null,"finish_reason":generation.finish_reason()}]),
                );
                response["usage"] = usage(&generation);
                return respond(request, 200, response);
            }
            let message = assistant_message(&generation.text, thinking);
            respond(
                request,
                200,
                json!({"id":identifier,"object":"chat.completion","created":now.as_secs(),"model":model,
                "choices":[{"index":0,"message":message,"finish_reason":generation.finish_reason()}],
                "usage":usage(&generation)}),
            )
        }
        Reply::Start(ready) => {
            let mut output = request.into_writer();
            write!(
                output,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"
            )?;
            stream_reply(
                &mut output,
                events,
                ready,
                thinking,
                raw,
                include_usage.then(|| envelope(json!([]))),
                chunk,
            )
        }
        Reply::Text(_) => unreachable!(),
    }
}

fn usage(generation: &Generation) -> Value {
    let generated = generation.tokens.len();
    json!({"prompt_tokens":generation.prompt_tokens,"completion_tokens":generated,"total_tokens":generation.prompt_tokens+generated,
        "decoding":generation.decoding,"prompt_tokens_details":{"cached_tokens":generation.cached,"key_value_cache":generation.key_value_cache}})
}

fn stream_reply(
    output: &mut dyn Write,
    events: Receiver<Reply>,
    ready: Sender<()>,
    mut thinking: bool,
    raw: bool,
    usage_event: Option<Value>,
    chunk: impl Fn(Value, Option<&str>) -> String,
) -> Result<()> {
    if !raw {
        event(output, &chunk(json!({"role":"assistant"}), None))?;
    }
    let mut pending = String::new();
    let mut send = |output: &mut dyn Write, piece: &str| -> Result<()> {
        if !thinking {
            return event(output, &chunk(json!({"content":piece}), None));
        }
        pending.push_str(piece);
        if let Some((reasoning, answer)) = pending.split_once("</think>") {
            if !reasoning.is_empty() {
                event(output, &chunk(json!({"reasoning_content":reasoning}), None))?;
            }
            if !answer.is_empty() {
                event(output, &chunk(json!({"content":answer}), None))?;
            }
            thinking = false;
            pending.clear();
        } else {
            let end = match pending.rfind('<') {
                Some(start) if "</think>".starts_with(&pending[start..]) => start,
                _ => pending.len(),
            };
            if end > 0 {
                event(
                    output,
                    &chunk(json!({"reasoning_content":&pending[..end]}), None),
                )?;
                pending.drain(..end);
            }
        }
        Ok(())
    };
    let mut delivered = 0;
    let _ = ready.send(());
    loop {
        match events.recv_timeout(Duration::from_secs(5)) {
            Ok(Reply::Text(text)) => {
                send(output, &text)?;
                delivered += text.len();
                let _ = ready.send(());
            }
            Ok(Reply::Finish(generation)) => {
                let mut tail = &generation.text[delivered..];
                while !tail.is_empty() {
                    let (piece, rest) = tail.split_at(tail.floor_char_boundary(STREAM_CHUNK_BYTES));
                    send(output, piece)?;
                    tail = rest;
                }
                if !pending.is_empty() {
                    event(output, &chunk(json!({"reasoning_content":pending}), None))?;
                }
                event(output, &chunk(json!({}), Some(generation.finish_reason())))?;
                if let Some(mut report) = usage_event {
                    report["usage"] = usage(&generation);
                    event(output, &report.to_string())?;
                }
                break;
            }
            Ok(Reply::Error(status, message)) => {
                event(
                    output,
                    &json!({"error":{"code":status,"message":message}}).to_string(),
                )?;
                break;
            }
            Ok(Reply::Start(_)) => unreachable!(),
            Err(RecvTimeoutError::Timeout) => {
                output.write_all(b"3\r\n:\n\n\r\n")?;
                output.flush()?;
            }
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("inference worker stopped"),
        }
    }
    event(output, "[DONE]")?;
    output.write_all(b"0\r\n\r\n")?;
    output.flush()?;
    Ok(())
}

struct Pending {
    slot: usize,
    layout: Layout,
    submission: Submission,
    reservation: CacheReservation,
    bypasses: usize,
}

fn next_request(
    waiting: &mut VecDeque<Pending>,
    active: usize,
    fits: impl Fn(CacheReservation) -> bool,
) -> Option<Pending> {
    let mut index = 0;
    while let Some(pending) = waiting.get(index) {
        let limit = pending.submission.configuration.maximum_requests;
        if active < limit && fits(pending.reservation) {
            for skipped in waiting.iter_mut().take(index) {
                skipped.bypasses += 1;
            }
            return waiting.remove(index);
        }
        if active == 0 {
            let rejected = waiting.pop_front().unwrap();
            let _ = rejected.submission.reply.send(Reply::Error(
                503,
                "insufficient device memory for request cache".into(),
            ));
            continue;
        }
        if pending.bypasses >= limit {
            break;
        }
        index += 1;
    }
    None
}

struct Progress {
    flushed: Receiver<()>,
    ready: bool,
    sent: usize,
}

impl Progress {
    fn open(reply: &Sender<Reply>) -> Self {
        let (ready, flushed) = mpsc::channel();
        let _ = reply.send(Reply::Start(ready));
        Self {
            flushed,
            ready: false,
            sent: 0,
        }
    }

    fn advance(&mut self, reply: &Sender<Reply>, text: &str) -> bool {
        match self.flushed.try_recv() {
            Ok(()) => self.ready = true,
            Err(TryRecvError::Disconnected) => return false,
            Err(TryRecvError::Empty) => (),
        }
        if self.ready && self.sent < text.len() {
            let end = text.floor_char_boundary(self.sent + STREAM_CHUNK_BYTES);
            let piece = text[self.sent..end].to_owned();
            self.sent = end;
            self.ready = false;
            return reply.send(Reply::Text(piece)).is_ok();
        }
        true
    }
}

struct Client {
    slot: usize,
    reservation: CacheReservation,
    name: String,
    progress: Option<Progress>,
    reply: Sender<Reply>,
    failure: Option<anyhow::Error>,
}

fn admit(
    engine: &mut Engine,
    nonce: u64,
    pending: Pending,
    clients: &mut Vec<Client>,
    prompts: &mut Vec<Prompt>,
) {
    let Submission {
        session,
        input,
        configuration,
        reply,
        started,
    } = pending.submission;
    let busy = |name: &str| clients.iter().any(|client| client.name == name);
    let temporary =
        session.is_none() && (!configuration.reuse_prompt || busy(&configuration.default_session));
    let name = if temporary {
        (0..)
            .map(|slot| format!("batch-{nonce}-{slot}"))
            .find(|name| !busy(name))
            .unwrap()
    } else {
        session.unwrap_or_else(|| configuration.default_session.clone())
    };
    if busy(&name) {
        let _ = reply.send(Reply::Error(409, "session already active".into()));
        return;
    }
    let streaming = configuration.stream;
    match engine.prepare_batch_tokens(&name, &input, configuration, started, pending.layout) {
        Ok(mut prompt) => {
            prompt.temporary = temporary;
            let progress = streaming.then(|| Progress::open(&reply));
            prompts.push(prompt);
            clients.push(Client {
                slot: pending.slot,
                reservation: pending.reservation,
                name,
                progress,
                reply,
                failure: None,
            });
        }
        Err(error) => {
            let status = if error.is::<std::fs::TryLockError>() {
                409
            } else {
                if let Err(failure) = engine.release_uncommitted(&name) {
                    eprintln!("release session {name}: {failure:#}");
                }
                400
            };
            let _ = reply.send(Reply::Error(status, error.to_string()));
        }
    }
}

fn enqueue(
    engine: &Engine,
    budget: &CacheBudget,
    waiting: &mut VecDeque<Pending>,
    clients: &[Client],
    submission: Submission,
) {
    if let Some(name) = &submission.session
        && (clients.iter().any(|client| &client.name == name)
            || waiting
                .iter()
                .any(|entry| entry.submission.session.as_ref() == Some(name)))
    {
        let _ = submission
            .reply
            .send(Reply::Error(409, "session already active".into()));
        return;
    }
    let occupied = clients
        .iter()
        .map(|client| client.slot)
        .chain(waiting.iter().map(|request| request.slot));
    match engine
        .request_capacity(&submission.input, &submission.configuration)
        .and_then(|capacity| {
            budget.for_submission(
                submission.configuration.prefill_chunk,
                capacity,
                submission.session.is_none() && !submission.configuration.reuse_prompt,
                occupied,
            )
        }) {
        Ok((slot, reservation, layout)) => waiting.push_back(Pending {
            layout,
            slot,
            submission,
            reservation,
            bypasses: 0,
        }),
        Err(error) => {
            let _ = submission.reply.send(Reply::Error(400, error.to_string()));
        }
    }
}

fn step_submissions(
    submissions: &Receiver<Submission>,
    idle: bool,
) -> Result<impl FnMut() -> Option<Submission> + '_> {
    let mut first = match idle.then(|| submissions.recv_timeout(Duration::from_millis(100))) {
        Some(Ok(submission)) => Some(submission),
        Some(Err(RecvTimeoutError::Disconnected)) => anyhow::bail!("submission channel closed"),
        _ => None,
    };
    let mut remaining = CONNECTIONS;
    Ok(move || {
        let next = remaining.checked_sub(1)?;
        let submission = first.take().or_else(|| submissions.try_recv().ok())?;
        remaining = next;
        Some(submission)
    })
}

fn listener(port: u16, connections: usize) -> Result<Server> {
    let mut pool = tiny_http_dh::PoolConfig::default();
    pool.max_threads = pool.max_threads.max(connections);
    Server::http_with_pool(("127.0.0.1", port), pool).map_err(anyhow::Error::from_boxed)
}

pub fn serve(directory: &std::path::Path, port: Option<u16>) -> Result<()> {
    for signal in [libc::SIGINT, libc::SIGTERM] {
        let previous =
            unsafe { libc::signal(signal, request_shutdown as *const () as libc::sighandler_t) };
        if previous == libc::SIG_ERR {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    let mut engine = Engine::load(Store::open(directory)?)?;
    let directory = directory.to_owned();
    let (read, requests) = mpsc::channel::<SyncSender<Result<Configuration>>>();
    std::thread::spawn(move || {
        let mut reader = Store::open(&directory).and_then(InferenceStore::open);
        for reply in requests {
            let configuration = match &mut reader {
                Ok(store) => store.load(),
                Err(error) => Err(anyhow::anyhow!("{error:#}")),
            };
            let _ = reply.send(configuration);
        }
    });
    let configuration = move || -> Result<Configuration> {
        let (sender, receiver) = mpsc::sync_channel(1);
        read.send(sender)?;
        receiver.recv()?
    };
    let port = port.unwrap_or(configuration()?.port);
    let cache_budget = engine.cache_budget()?;
    let encoder = Arc::new(engine.chat_encoder());
    let (sender, submissions) = mpsc::channel();
    let temporary_batch = engine.temporary_batch_limit();
    let connections = temporary_batch.unwrap_or(crate::inference::configuration::BATCH_LIMIT) + 2;
    let server = Arc::new(listener(port, connections)?);
    for _ in 0..connections {
        let server = server.clone();
        let sender = sender.clone();
        let encoder = encoder.clone();
        let configuration = configuration.clone();
        std::thread::spawn(move || {
            for request in server.incoming_requests() {
                if let Err(error) =
                    serve_request(request, &sender, &configuration, temporary_batch, &*encoder)
                {
                    eprintln!("{error:#}");
                }
            }
        });
    }
    drop(sender);
    let nonce = rand::random();
    let mut clients: Vec<Client> = Vec::new();
    let mut prompts: Vec<Prompt> = Vec::new();
    let mut waiting = VecDeque::new();
    let mut admission_changed = false;
    loop {
        let idle = prompts.is_empty() && waiting.is_empty();
        if idle && STOP_REQUESTED.load(Ordering::Relaxed) {
            return engine.shutdown();
        }
        let mut receive = step_submissions(&submissions, idle)?;
        while let Some(submission) = receive() {
            enqueue(&engine, &cache_budget, &mut waiting, &clients, submission);
            admission_changed = true;
        }
        if admission_changed && !waiting.is_empty() {
            let mut remaining = cache_budget.admission(
                prompts
                    .iter()
                    .zip(&clients)
                    .map(|(prompt, client)| (&prompt.session, client.reservation)),
            )?;
            while prompts
                .iter()
                .all(|prompt| prompts.len() < prompt.maximum_requests())
            {
                while let Some(submission) = receive() {
                    enqueue(&engine, &cache_budget, &mut waiting, &clients, submission);
                }
                let active = prompts.len();
                let Some(pending) =
                    next_request(&mut waiting, active, |request| remaining.fits(request))
                else {
                    break;
                };
                let reservation = pending.reservation;
                admit(&mut engine, nonce, pending, &mut clients, &mut prompts);
                if prompts.len() > active {
                    remaining.reserve(reservation);
                }
            }
        }
        admission_changed = false;
        if prompts.is_empty() {
            continue;
        }
        let result = engine.step_with_rejections(&mut prompts, |index, error| {
            clients[index].failure = Some(error);
            Ok(())
        });
        for index in (0..prompts.len()).rev() {
            let client = &mut clients[index];
            let prompt = &prompts[index];
            let error = result.as_ref().err().or(client.failure.as_ref());
            let disconnected = error.is_none()
                && client
                    .progress
                    .as_mut()
                    .is_some_and(|progress| !progress.advance(&client.reply, &prompt.text));
            if error.is_none() && !disconnected && !prompt.done() {
                continue;
            }
            let temporary = prompt.temporary;
            let mut reply = {
                let prompt = prompts.swap_remove(index);
                match error {
                    Some(error) => Reply::Error(500, error.to_string()),
                    None if disconnected => Reply::Error(499, "stream closed".into()),
                    None => match engine.finish(prompt, temporary) {
                        Ok(generation) => Reply::Finish(generation),
                        Err(error) => Reply::Error(500, error.to_string()),
                    },
                }
            };
            let client = clients.swap_remove(index);
            admission_changed = true;
            let cleanup = if matches!(reply, Reply::Error(..)) {
                engine.release_uncommitted(&client.name)
            } else if temporary {
                engine.release(&client.name)
            } else {
                Ok(())
            };
            if let Err(error) = cleanup {
                eprintln!("release session {}: {error:#}", client.name);
                if matches!(reply, Reply::Finish(_)) {
                    reply = Reply::Error(500, error.to_string());
                }
            }
            let _ = client.reply.send(reply);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_chunks_cover_power_of_two_batches() {
        for requests in [1, 2, 4, 8, 16, 32, 64] {
            let rows = 8192 / requests;
            assert_eq!(temporary_chunk(&rows.to_string()), Some(rows));
        }
        for invalid in ["", "0", "64", "129", "3072", "16384"] {
            assert_eq!(temporary_chunk(invalid), None);
        }
    }

    #[test]
    fn concurrent_connections_arrive_before_any_response() -> Result<()> {
        let server = listener(0, CONNECTIONS)?;
        let address = server.server_addr().to_ip().unwrap();
        let barrier = std::sync::Barrier::new(CONNECTIONS);
        let mut connections = std::thread::scope(|scope| {
            let workers = (0..CONNECTIONS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        std::net::TcpStream::connect(address)
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<std::io::Result<Vec<_>>>()
        })?;
        for connection in &mut connections {
            connection.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            )?;
        }
        let mut requests = Vec::new();
        for _ in 0..CONNECTIONS {
            requests.push(
                server
                    .recv_timeout(Duration::from_secs(2))?
                    .expect("connection blocked behind an outstanding response"),
            );
        }
        for request in requests {
            request.respond(Response::empty(204))?;
        }
        Ok(())
    }

    #[test]
    fn million_token_completion_fits_the_model_service_limit() -> Result<()> {
        let configuration = crate::modelloader::benchmark_defaults(1_048_576)?;
        let body = format!(
            r#"{{"model":"{}","prompt":[{}129279],"max_tokens":100}}"#,
            configuration.model_name,
            "129279, ".repeat(999_999)
        );
        assert!(body.len() as u64 <= configuration.maximum_request_bytes);
        let request: Completion = serde_json::from_str(&body)?;
        assert_eq!(request.prompt.unwrap().len(), 1_000_000);
        assert_eq!(request.max_tokens, Some(100));
        Ok(())
    }

    fn pending(bytes: usize) -> (Pending, Receiver<Reply>) {
        let (reply, events) = mpsc::channel();
        let mut reservation = CacheReservation::default();
        reservation[0] = bytes;
        (
            Pending {
                slot: 0,
                layout: Layout::DEEPSEEK_INDEXED,
                submission: Submission {
                    session: None,
                    input: vec![1],
                    configuration: Configuration {
                        maximum_requests: 2,
                        ..Configuration::default()
                    },
                    reply,
                    started: Instant::now(),
                },
                reservation,
                bypasses: 0,
            },
            events,
        )
    }

    #[test]
    fn submissions_during_admission_share_one_bounded_step() -> Result<()> {
        let (sender, receiver) = mpsc::channel();
        sender.send(pending(1).0.submission).unwrap();
        let mut receive = step_submissions(&receiver, true)?;
        assert!(receive().is_some());
        assert!(receive().is_none());
        for _ in 0..CONNECTIONS {
            sender.send(pending(1).0.submission).unwrap();
        }
        assert_eq!(std::iter::from_fn(&mut receive).count(), CONNECTIONS - 1);
        assert!(receive().is_none());
        let mut next = step_submissions(&receiver, false)?;
        assert!(next().is_some());
        assert!(next().is_none());
        Ok(())
    }

    #[test]
    fn blocked_request_yields_one_batch_then_gets_priority() -> Result<()> {
        let mut queue: VecDeque<_> = [4, 1, 1, 1].map(|bytes| pending(bytes).0).into();
        let fits = |reservation: CacheReservation| reservation[0] <= 3;
        for _ in 0..2 {
            assert_eq!(next_request(&mut queue, 1, fits).unwrap().reservation[0], 1);
        }
        assert!(next_request(&mut queue, 1, fits).is_none());
        assert_eq!(
            next_request(&mut queue, 0, |_| true).unwrap().reservation[0],
            4
        );
        assert_eq!(queue.len(), 1);
        Ok(())
    }

    #[test]
    fn exhausted_idle_device_rejects_only_the_oversized_request() -> Result<()> {
        let (large, events) = pending(4);
        let mut queue = VecDeque::from([large, pending(1).0]);
        let accepted = next_request(&mut queue, 0, |reservation| reservation[0] < 4);
        assert_eq!(accepted.unwrap().reservation[0], 1);
        assert!(matches!(events.try_recv()?, Reply::Error(503, _)));
        assert!(queue.is_empty());
        Ok(())
    }

    #[test]
    fn completion_accepts_token_ids_and_unrestricted_sampling() -> Result<()> {
        let body: Completion = serde_json::from_str(
            r#"{"model":"deepseek-v41-flash","prompt":[16,17,18],"max_tokens":128,"temperature":1.0,"top_p":1.0,"top_k":-1,"frequency_penalty":0,"presence_penalty":0,"seed":0,"stream":true,"stream_options":{"include_usage":true}}"#,
        )?;
        let mut settings = crate::modelloader::benchmark_defaults(10128)?;
        settings.top_k = 5;
        body.apply_sampling(&mut settings);
        assert!(settings.flash_sampling());
        assert!(body.stream_options.unwrap().include_usage);
        assert_eq!(body.prompt.unwrap(), [16, 17, 18]);
        Ok(())
    }

    #[test]
    fn flash_thinking_keeps_its_sampling_and_separates_streamed_answers() -> Result<()> {
        let body: Completion = serde_json::from_str(
            r#"{"messages":[],"model":"deepseek-flash","temperature":0,"top_k":1,"top_p":0.5,"frequency_penalty":1,"presence_penalty":1}"#,
        )?;
        let mut settings = crate::modelloader::benchmark_defaults(1_048_576)?;
        body.apply_sampling(&mut settings);
        assert_eq!(settings.top_p, 0.95);
        assert_eq!(settings.top_k, usize::MAX);
        assert_eq!(
            (
                settings.temperature,
                settings.presence_penalty,
                settings.frequency_penalty
            ),
            (1., 0., 0.)
        );
        assert_eq!(
            assistant_message("a</think>bc", true),
            json!({"role":"assistant","reasoning_content":"a","content":"bc"})
        );
        assert_eq!(assistant_message("a", true)["content"], "");
        assert_eq!(assistant_message("a", false)["content"], "a");
        let (sender, events) = mpsc::channel();
        let (ready, _receiver) = mpsc::channel();
        sender.send(Reply::Text("a</th".into()))?;
        sender.send(Reply::Text("ink>b".into()))?;
        sender.send(Reply::Finish(Generation {
            tokens: Vec::new(),
            text: "a</think>bc".into(),
            prompt_tokens: 1,
            cached: 0,
            stopped: true,
            decoding: Default::default(),
            key_value_cache: Default::default(),
            first_token_seconds: 0.,
            decode_tokens_per_second: None,
        }))?;
        let mut output = Vec::new();
        stream_reply(
            &mut output,
            events,
            ready,
            true,
            false,
            Some(json!({})),
            |delta, _| delta.to_string(),
        )?;
        let output = String::from_utf8(output)?;
        assert!(output.contains(r#"{"reasoning_content":"a"}"#));
        assert!(output.contains(r#"{"content":"b"}"#));
        assert!(output.contains(r#"{"content":"c"}"#));
        assert!(output.contains(r#""first_sample_batch_positions":0"#));
        assert!(output.contains(r#""mixed_decode_iterations":0"#));
        Ok(())
    }

    #[test]
    fn stalled_stream_keeps_one_chunk_and_delivers_the_complete_tail() -> Result<()> {
        let (reply, events) = mpsc::channel();
        let mut progress = Progress::open(&reply);
        let Reply::Start(ready) = events.recv()? else {
            unreachable!()
        };
        let text = "月".repeat(384 * 1024);
        ready.send(())?;
        for end in (3..=text.len()).step_by(3) {
            assert!(progress.advance(&reply, &text[..end]));
        }
        assert_eq!(progress.sent, 3);
        drop(progress);
        reply.send(Reply::Finish(Generation {
            tokens: Vec::new(),
            text: text.clone(),
            prompt_tokens: 1,
            cached: 0,
            stopped: false,
            decoding: Default::default(),
            key_value_cache: Default::default(),
            first_token_seconds: 0.,
            decode_tokens_per_second: None,
        }))?;
        let mut output = Vec::new();
        stream_reply(
            &mut output,
            events,
            ready,
            false,
            false,
            None,
            |delta, finish| json!({"delta":delta,"finish":finish}).to_string(),
        )?;
        let response = String::from_utf8(output)?;
        let mut frames = response
            .lines()
            .filter_map(|line| line.strip_prefix("data: "));
        let mut received = String::new();
        let mut terminal = 0;
        for frame in frames.by_ref().take_while(|frame| *frame != "[DONE]") {
            let event: Value = serde_json::from_str(frame)?;
            if let Some(piece) = event["delta"]["content"].as_str() {
                assert!(piece.len() <= STREAM_CHUNK_BYTES);
                received.push_str(piece);
            }
            terminal += usize::from(event["finish"] == "length");
        }
        assert_eq!(received, text);
        assert_eq!(terminal, 1);
        assert!(response.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"));
        assert!(frames.next().is_none());
        Ok(())
    }

    #[test]
    fn disconnect_during_prefill_and_stream_errors_are_explicit() -> Result<()> {
        let (reply, events) = mpsc::channel();
        let mut progress = Progress::open(&reply);
        let Reply::Start(ready) = events.recv()? else {
            unreachable!()
        };
        drop(ready);
        assert!(!progress.advance(&reply, ""));
        let (ready, _) = mpsc::channel();
        reply.send(Reply::Error(500, "device failed".into()))?;
        let mut output = Vec::new();
        stream_reply(&mut output, events, ready, false, false, None, |_, _| {
            String::new()
        })?;
        let response = String::from_utf8(output)?;
        assert!(response.contains(r#"data: {"error":{"code":500,"message":"device failed"}}"#));
        assert!(response.contains("data: [DONE]"));
        Ok(())
    }
}
