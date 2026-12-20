use crate::inference::{
    Engine, Generation, Prompt,
    chat::Message,
    configuration::{CacheBudget, Configuration},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{Read, Write},
    sync::{
        Arc,
        mpsc::{self, Sender, SyncSender},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Method, Request, Response, Server};

const CONNECTIONS: usize = crate::inference::configuration::BATCH_LIMIT + 2;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    model: String,
    messages: Vec<Message>,
    max_tokens: Option<usize>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_k: Option<usize>,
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
    Start,
    Text(String),
    Finish(Generation),
    Error(u16, String),
}

struct Submission {
    session: Option<String>,
    messages: Vec<Message>,
    configuration: Configuration,
    reply: SyncSender<Reply>,
}

enum Command {
    Configuration(SyncSender<Configuration>),
    Generate(Box<Submission>),
}

fn serve_request(mut request: Request, commands: &Sender<Command>) -> Result<()> {
    let configuration = || -> Result<Configuration> {
        let (sender, receiver) = mpsc::sync_channel(1);
        commands.send(Command::Configuration(sender))?;
        Ok(receiver.recv()?)
    };
    match (request.method(), request.url()) {
        (&Method::Get, "/health") => return respond(request, 200, json!({"status":"ok"})),
        (&Method::Get, "/v1/models") => {
            return respond(
                request,
                200,
                json!({"object":"list","data":[{"id":configuration()?.model_name,"object":"model","owned_by":"local"}]}),
            );
        }
        (&Method::Post, "/v1/chat/completions") => (),
        _ => {
            return respond(
                request,
                404,
                json!({"error":{"message":"unknown endpoint"}}),
            );
        }
    }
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
        Ok(body)
    })();
    let body = match parsed {
        Ok(body) => body,
        Err(error) => return respond(request, 400, json!({"error":{"message":error.to_string()}})),
    };
    settings.temperature = body.temperature.unwrap_or(settings.temperature);
    settings.top_k = body.top_k.unwrap_or(settings.top_k);
    settings.top_p = body.top_p.unwrap_or(settings.top_p);
    settings.min_p = body.min_p.unwrap_or(settings.min_p);
    settings.presence_penalty = body.presence_penalty.unwrap_or(settings.presence_penalty);
    settings.frequency_penalty = body.frequency_penalty.unwrap_or(settings.frequency_penalty);
    settings.grammar = body.grammar.unwrap_or(settings.grammar);
    settings.repetition_penalty = body
        .repetition_penalty
        .unwrap_or(settings.repetition_penalty);
    settings.seed = body.seed.unwrap_or(settings.seed);
    settings.maximum_new_tokens = body.max_tokens.unwrap_or(settings.maximum_new_tokens);
    settings.speculative_tokens = body
        .speculative_tokens
        .unwrap_or(settings.speculative_tokens);
    settings.stream = body.stream.unwrap_or(settings.stream);
    let (reply, events) = mpsc::sync_channel(64);
    commands.send(Command::Generate(Box::new(Submission {
        session: body.session,
        messages: body.messages,
        configuration: settings,
        reply,
    })))?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let identifier = format!("chatcmpl-{}", now.as_nanos());
    let model = body.model;
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id":identifier,"object":"chat.completion.chunk","created":now.as_secs(),"model":model,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}).to_string()
    };
    match events.recv()? {
        Reply::Error(status, message) => {
            respond(request, status, json!({"error":{"message":message}}))
        }
        Reply::Finish(generation) => {
            let generated = generation.tokens.len();
            respond(
                request,
                200,
                json!({"id":identifier,"object":"chat.completion","created":now.as_secs(),"model":model,
                "choices":[{"index":0,"message":{"role":"assistant","content":generation.text},"finish_reason":generation.finish_reason()}],
                "usage":{"prompt_tokens":generation.prompt_tokens,"completion_tokens":generated,"total_tokens":generation.prompt_tokens+generated,
                "decoding":generation.decoding,"prompt_tokens_details":{"cached_tokens":generation.cached,"key_value_cache":generation.key_value_cache}}}),
            )
        }
        Reply::Start => {
            let mut output = request.into_writer();
            write!(
                output,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"
            )?;
            event(&mut output, &chunk(json!({"role":"assistant"}), None))?;
            loop {
                match events.recv()? {
                    Reply::Text(text) => event(&mut output, &chunk(json!({"content":text}), None))?,
                    Reply::Finish(generation) => {
                        event(
                            &mut output,
                            &chunk(json!({}), Some(generation.finish_reason())),
                        )?;
                        event(&mut output, "[DONE]")?;
                        output.write_all(b"0\r\n\r\n")?;
                        return Ok(());
                    }
                    Reply::Error(_, message) => anyhow::bail!(message),
                    Reply::Start => unreachable!(),
                }
            }
        }
        Reply::Text(_) => unreachable!(),
    }
}

struct Pending {
    submission: Submission,
    input: Vec<u32>,
    cache_bytes: usize,
    started: Instant,
}

impl Pending {
    fn prepare(engine: &Engine, submission: Submission, budget: &CacheBudget) -> Result<Self> {
        let started = Instant::now();
        let input = engine.chat_input(&submission.messages, &submission.configuration)?;
        let capacity = engine.request_capacity(&input, &submission.configuration)?;
        let cache_bytes = budget.reservation(capacity)?;
        Ok(Self {
            submission,
            input,
            cache_bytes,
            started,
        })
    }
}

struct Client {
    cache_bytes: usize,
    name: String,
    temporary: bool,
    streaming: bool,
    sent: usize,
    reply: SyncSender<Reply>,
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
        configuration,
        reply,
        ..
    } = pending.submission;
    let busy = |name: &str| clients.iter().any(|client| client.name == name);
    let temporary = session.is_none() && busy(&configuration.default_session);
    let name = if temporary {
        (0..)
            .map(|slot| format!("batch-{nonce}-{slot}"))
            .find(|name| !busy(name))
            .unwrap()
    } else {
        session.unwrap_or_else(|| configuration.default_session.clone())
    };
    if busy(&name) {
        let _ = reply.try_send(Reply::Error(409, "session already active".into()));
        return;
    }
    let streaming = configuration.stream;
    match engine.prepare_tokens(&name, &pending.input, configuration, pending.started) {
        Ok(prompt) => {
            if streaming {
                let _ = reply.try_send(Reply::Start);
            }
            prompts.push(prompt);
            clients.push(Client {
                cache_bytes: pending.cache_bytes,
                name,
                temporary,
                streaming,
                sent: 0,
                reply,
            });
        }
        Err(error) => {
            let status = if error.is::<std::fs::TryLockError>() {
                409
            } else {
                400
            };
            let _ = reply.try_send(Reply::Error(status, error.to_string()));
        }
    }
}

pub fn serve(mut engine: Engine, port: u16) -> Result<()> {
    let cache_budget = engine.cache_budget()?;
    let server = Arc::new(Server::http(("127.0.0.1", port)).map_err(anyhow::Error::from_boxed)?);
    let (sender, commands) = mpsc::channel();
    for _ in 0..CONNECTIONS {
        let server = server.clone();
        let sender = sender.clone();
        std::thread::spawn(move || {
            for request in server.incoming_requests() {
                if let Err(error) = serve_request(request, &sender) {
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
    let mut waiting_for_memory = false;
    loop {
        let first = if prompts.is_empty() && waiting.is_empty() {
            Some(commands.recv()?)
        } else {
            None
        };
        for command in first
            .into_iter()
            .chain(commands.try_iter())
            .take(CONNECTIONS)
        {
            match command {
                Command::Configuration(reply) => {
                    let _ = reply.try_send(engine.configuration()?);
                }
                Command::Generate(submission) => {
                    let reply = submission.reply.clone();
                    match Pending::prepare(&engine, *submission, &cache_budget) {
                        Ok(pending) => waiting.push_back(pending),
                        Err(error) => {
                            let _ = reply.try_send(Reply::Error(400, error.to_string()));
                        }
                    }
                }
            }
        }
        while !waiting_for_memory
            && waiting.front().is_some_and(|pending| {
                prompts.len() < pending.submission.configuration.maximum_requests
                    && cache_budget.can_admit(
                        clients.iter().map(|client| client.cache_bytes),
                        pending.cache_bytes,
                    )
            })
            && prompts
                .iter()
                .all(|prompt| prompts.len() < prompt.maximum_requests())
        {
            let pending = waiting.pop_front().unwrap();
            if !cache_budget.can_allocate(
                prompts.iter().map(|prompt| &prompt.session),
                pending.cache_bytes,
            )? {
                if clients.is_empty() {
                    let _ = pending.submission.reply.try_send(Reply::Error(
                        503,
                        "insufficient device memory for request cache".into(),
                    ));
                } else {
                    waiting.push_front(pending);
                    waiting_for_memory = true;
                }
                continue;
            }
            admit(&mut engine, nonce, pending, &mut clients, &mut prompts);
        }
        if prompts.is_empty() {
            continue;
        }
        let result = engine.step(&mut prompts);
        for index in (0..prompts.len()).rev() {
            let client = &mut clients[index];
            let prompt = &prompts[index];
            let mut disconnected = false;
            if result.is_ok() && client.streaming && client.sent < prompt.text.len() {
                disconnected = client
                    .reply
                    .try_send(Reply::Text(prompt.text[client.sent..].into()))
                    .is_err();
                client.sent = prompt.text.len();
            }
            if result.is_ok() && !disconnected && !prompt.done() {
                continue;
            }
            let client = clients.swap_remove(index);
            waiting_for_memory = false;
            let reply = {
                let prompt = prompts.swap_remove(index);
                match &result {
                    Err(error) => Reply::Error(500, error.to_string()),
                    Ok(()) if disconnected => Reply::Error(499, "stream closed".into()),
                    Ok(()) => match engine.finish(prompt, client.temporary) {
                        Ok(generation) => Reply::Finish(generation),
                        Err(error) => Reply::Error(500, error.to_string()),
                    },
                }
            };
            let _ = client.reply.try_send(reply);
            if client.temporary {
                engine.release(&client.name)?;
            }
        }
    }
}
