mod catalog;
mod computation;
mod inference;
mod model;
mod service;
mod storage;
mod weight;

use anyhow::Result;
use inference::{Engine, configuration::InferenceStore};
use model::deepseek;
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::{env, path::Path};
use storage::{Store, session};

fn main() -> Result<()> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    match arguments.as_slice() {
        [command, path] if command == "configuration" => {
            let configuration = InferenceStore::open(Store::open(Path::new(path))?)?.load()?;
            println!("{}", serde_json::to_string_pretty(&configuration)?);
            Ok(())
        }
        [command, path, key, value] if command == "configure" => {
            InferenceStore::open(Store::open(Path::new(path))?)?.set(key, value)
        }
        [command, path, directory] if command == "publish-engram" => {
            deepseek::publish(&mut Store::open(Path::new(path))?, Path::new(directory))
        }
        [command, path, tokens] if command == "lookup-engram" => {
            let tokens: Vec<u32> = serde_json::from_str(tokens)?;
            let mut store = Store::open(Path::new(path))?;
            let mut memory = deepseek::Engram::load(&mut store)?;
            for token in tokens {
                for (layer, rows) in deepseek::engram::LAYERS
                    .into_iter()
                    .zip(memory.advance(token)?)
                {
                    let values = memory.lookup(&mut store, layer, &rows)?;
                    let mut digest = Sha256::new();
                    for value in values {
                        digest.update(value.to_le_bytes());
                    }
                    let mut checksum = String::with_capacity(64);
                    for byte in digest.finalize() {
                        write!(checksum, "{byte:02x}")?;
                    }
                    println!(
                        "{}",
                        serde_json::json!({"layer": layer, "rows": rows, "sha256": checksum})
                    );
                }
            }
            Ok(())
        }
        [command, tokenizer, tokens] if command == "engram-rows" => {
            let mapping = deepseek::engram::token_map(Path::new(tokenizer))?;
            let tokens: Vec<u32> = serde_json::from_str(tokens)?;
            println!(
                "{}",
                serde_json::to_string(&deepseek::engram::rows(&mapping, &tokens)?)?
            );
            Ok(())
        }
        [command, path, source, destination] if command == "fork-session" => {
            session::fork(&mut Store::open(Path::new(path))?, source, destination)
        }
        [command, path, name] if command == "release-session" => {
            session::release(&mut Store::open(Path::new(path))?, name)
        }
        [command, path, port @ ..] if command == "serve" && port.len() <= 1 => {
            let mut engine = Engine::load(Store::open(Path::new(path))?)?;
            let port = match port.first() {
                Some(value) => value.parse()?,
                None => engine.configuration()?.port,
            };
            service::serve(engine, port)
        }
        [command, path, tokenizer, first, second] if command == "publish-jade" => {
            catalog::publish_qwen4(
                &mut Store::open(Path::new(path))?,
                Path::new(tokenizer),
                first,
                second,
            )
        }
        [command, path, directory] if command == "publish" => {
            catalog::publish_qwen2(&mut Store::open(Path::new(path))?, Path::new(directory))
        }
        [command, path, name, count @ .., prompt] if command == "generate" && count.len() <= 1 => {
            let mut model = Engine::load(Store::open(Path::new(path))?)?;
            let mut configuration = model.configuration()?;
            if let Some(count) = count.first() {
                configuration.maximum_new_tokens = count.parse()?;
            }
            let prompt = model.prepare(name, prompt, configuration)?;
            let result = model.generate(prompt, |_| Ok(()))?;
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        _ => anyhow::bail!(
            "publish-engram STORE MODEL_DIRECTORY | lookup-engram STORE TOKENS_JSON | engram-rows TOKENIZER_JSON TOKENS_JSON | publish STORE MODEL_DIRECTORY | publish-jade STORE TOKENIZER FIRST SECOND | configuration STORE | configure STORE PATH VALUE | generate STORE SESSION [COUNT] PROMPT | serve STORE [PORT] | fork-session STORE SOURCE DESTINATION | release-session STORE SESSION"
        ),
    }
}
