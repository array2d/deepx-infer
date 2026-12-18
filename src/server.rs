use crate::{model::Model, sampling::Sampler};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    time::{SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Method, Request, Response, Server};

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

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
    seed: Option<u64>,
    session: Option<String>,
}

impl Completion {
    fn prompt(&self, hybrid: bool) -> Result<String> {
        ensure!(self.model == "qwen", "use model qwen");
        ensure!(!self.messages.is_empty(), "missing messages");
        let mut prompt = String::new();
        if hybrid {
            prompt.push_str("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
        } else if self.messages[0].role != "system" {
            prompt.push_str("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n");
        }
        for message in &self.messages {
            ensure!(
                matches!(message.role.as_str(), "user" | "assistant" | "system"),
                "unsupported role"
            );
            ensure!(
                !message.content.contains("<|im_start|>")
                    && !message.content.contains("<|im_end|>"),
                "reserved chat delimiter"
            );
            prompt.push_str(&format!("<|im_start|>{}\n", message.role));
            if hybrid && message.role == "assistant" {
                prompt.push_str("<think></think>");
            }
            prompt.push_str(&message.content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
        if hybrid {
            prompt.push_str("<think></think>");
        }
        Ok(prompt)
    }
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

fn complete(mut request: Request, model: &mut Model) -> Result<()> {
    let body = (|| -> Result<_> {
        let mut bytes = Vec::new();
        request
            .as_reader()
            .take(1_048_577)
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 1_048_576, "request too large");
        let completion: Completion = serde_json::from_slice(&bytes)?;
        let prompt = completion.prompt(model.hybrid())?;
        let sampler = Sampler::new(
            completion.temperature.unwrap_or(0.0),
            completion.top_k.unwrap_or(usize::MAX),
            completion.top_p.unwrap_or(1.0),
            completion.seed.unwrap_or(0),
        )?;
        Ok((completion, prompt, sampler))
    })();
    let (completion, prompt, sampler) = match body {
        Ok(data) => data,
        Err(error) => return respond(request, 400, json!({"error":{"message":error.to_string()}})),
    };
    let session = completion.session.as_deref().unwrap_or("default");
    let count = completion.max_tokens.unwrap_or(128);
    let streaming = completion.stream.unwrap_or(false);
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let identifier = format!("chatcmpl-{}", now.as_nanos());
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id":identifier,"object":"chat.completion.chunk","created":now.as_secs(),"model":"qwen","choices":[{"index":0,"delta":delta,"finish_reason":finish}]}).to_string()
    };
    let mut request = Some(request);
    let mut writer = None;
    let result = model.generate(session, &prompt, count, sampler, |text| {
        if streaming {
            if writer.is_none() {
                let mut output=request.take().unwrap().into_writer();
                write!(output,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
                event(&mut output,&chunk(json!({"role":"assistant"}),None))?;
                writer=Some(output);
            }
            event(writer.as_mut().unwrap(),&chunk(json!({"content":text}),None))?;
        }
        Ok(())
    });
    let generation = match result {
        Ok(generation) => generation,
        Err(error) => match request {
            Some(request) => {
                return respond(request, 400, json!({"error":{"message":error.to_string()}}));
            }
            None => return Err(error),
        },
    };
    let finish = if generation.stopped { "stop" } else { "length" };
    if let Some(mut output) = writer {
        event(&mut output, &chunk(json!({}), Some(finish)))?;
        event(&mut output, "[DONE]")?;
        output.write_all(b"0\r\n\r\n")?;
        return Ok(());
    }
    let generated = generation.tokens.len();
    respond(
        request.unwrap(),
        200,
        json!({"id":identifier,"object":"chat.completion","created":now.as_secs(),"model":"qwen","choices":[{"index":0,"message":{"role":"assistant","content":generation.text},"finish_reason":finish}],"usage":{"prompt_tokens":generation.prompt_tokens,"completion_tokens":generated,"total_tokens":generated+generation.prompt_tokens,"prompt_tokens_details":{"cached_tokens":generation.cached}}}),
    )
}

pub fn serve(mut model: Model, port: u16) -> Result<()> {
    let server = Server::http(("127.0.0.1", port)).map_err(anyhow::Error::from_boxed)?;
    for request in server.incoming_requests() {
        let result = match (request.method(), request.url()) {
            (&Method::Get, "/health") => respond(request, 200, json!({"status":"ok"})),
            (&Method::Get, "/v1/models") => respond(
                request,
                200,
                json!({"object":"list","data":[{"id":"qwen","object":"model","owned_by":"local","created":0}]}),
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
