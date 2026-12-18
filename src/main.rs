mod catalog;
mod computation;
mod inference;
mod model;
mod service;
mod storage;
mod weight;

use anyhow::Result;
use inference::{Engine, sampling::Sampler};
use std::{env, path::Path};
use storage::{Store, session};

fn main() -> Result<()> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    match arguments.as_slice() {
        [command, path, source, destination] if command == "fork-session" => {
            session::fork(&mut Store::open(Path::new(path))?, source, destination)
        }
        [command, path, name] if command == "release-session" => {
            session::release(&mut Store::open(Path::new(path))?, name)
        }
        [command, path, port] if command == "serve" => {
            service::serve(Engine::load(Store::open(Path::new(path))?)?, port.parse()?)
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
        [command, path, name, count, prompt] if command == "generate" => {
            let mut model = Engine::load(Store::open(Path::new(path))?)?;
            let prompt = model.prepare(name, prompt, count.parse()?)?;
            let result = model.generate(prompt, Sampler::new(0.0, 1, 1.0, 0)?, |_| Ok(()))?;
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        _ => anyhow::bail!(
            "publish STORE MODEL_DIRECTORY | publish-jade STORE TOKENIZER FIRST SECOND | generate STORE SESSION COUNT PROMPT | serve STORE PORT | fork-session STORE SOURCE DESTINATION | release-session STORE SESSION"
        ),
    }
}
