use crate::{inference::Engine, model::chat::Message};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    time::{SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Method, Request, Response, Server};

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
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    session: Option<String>,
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

fn complete(mut request: Request, model: &mut Engine) -> Result<()> {
    let body = (|| -> Result<_> {
        let mut settings = model.configuration()?;
        let mut bytes = Vec::new();
        request
            .as_reader()
            .take(settings.maximum_request_bytes + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= settings.maximum_request_bytes,
            "request too large"
        );
        let completion: Completion = serde_json::from_slice(&bytes)?;

        ensure!(completion.model == settings.model_name, "unknown model");
        settings.temperature = completion.temperature.unwrap_or(settings.temperature);
        settings.top_k = completion.top_k.unwrap_or(settings.top_k);
        settings.top_p = completion.top_p.unwrap_or(settings.top_p);
        settings.repetition_penalty = completion
            .repetition_penalty
            .unwrap_or(settings.repetition_penalty);
        settings.seed = completion.seed.unwrap_or(settings.seed);
        settings.maximum_new_tokens = completion.max_tokens.unwrap_or(settings.maximum_new_tokens);
        let stream = completion.stream.unwrap_or(settings.stream);
        let session = completion
            .session
            .unwrap_or_else(|| settings.default_session.clone());
        let prompt = model.chat(&session, &completion.messages, settings)?;
        Ok((stream, prompt, completion.model))
    })();
    let (streaming, prompt, model_name) = match body {
        Ok(data) => data,
        Err(error) => return respond(request, 400, json!({"error":{"message":error.to_string()}})),
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let identifier = format!("chatcmpl-{}", now.as_nanos());
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id":identifier,"object":"chat.completion.chunk","created":now.as_secs(),"model":model_name,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}).to_string()
    };

    if streaming {
        let mut output = request.into_writer();
        write!(
            output,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"
        )?;
        event(&mut output, &chunk(json!({"role":"assistant"}), None))?;
        let generation = model.generate(prompt, |text| {
            event(&mut output, &chunk(json!({"content":text}), None))
        })?;
        let finish = generation.finish_reason();
        event(&mut output, &chunk(json!({}), Some(finish)))?;
        event(&mut output, "[DONE]")?;
        output.write_all(b"0\r\n\r\n")?;
        return Ok(());
    }

    let generation = model.generate(prompt, |_| Ok(()))?;
    let finish = generation.finish_reason();
    let generated = generation.tokens.len();
    respond(
        request,
        200,
        json!({"id":identifier,"object":"chat.completion","created":now.as_secs(),"model":model_name,"choices":[{"index":0,"message":{"role":"assistant","content":generation.text},"finish_reason":finish}],"usage":{"prompt_tokens":generation.prompt_tokens,"completion_tokens":generated,"total_tokens":generated+generation.prompt_tokens,"prompt_tokens_details":{"cached_tokens":generation.cached,"key_value_cache":generation.key_value_cache}}}),
    )
}

pub fn serve(mut model: Engine, port: u16) -> Result<()> {
    let server = Server::http(("127.0.0.1", port)).map_err(anyhow::Error::from_boxed)?;
    for request in server.incoming_requests() {
        let result = match (request.method(), request.url()) {
            (&Method::Get, "/health") => respond(request, 200, json!({"status":"ok"})),
            (&Method::Get, "/v1/models") => respond(
                request,
                200,
                json!({"object":"list","data":[{"id":model.configuration()?.model_name,"object":"model","owned_by":"local","created":0}]}),
            ),
            (&Method::Post, "/v1/chat/completions") => complete(request, &mut model),
            _ => respond(
                request,
                404,
                json!({"error":{"message":"unknown endpoint"}}),
            ),
        };
        if let Err(error) = result {
            eprintln!("{error:#}");
        }
    }
    Ok(())
}
