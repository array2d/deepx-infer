mod cache;
mod gguf;
mod kernels;
mod model;
mod qwen4;
mod sampling;
mod server;
mod shared_memory;
mod weights;

use anyhow::Result;
use model::Model;
use shared_memory::Store;
use std::{env, path::Path};

fn main() -> Result<()> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    match arguments.as_slice() {
        [command, path, name] if command == "release-session" => {
            Store::open(Path::new(path))?.release_session(name)
        }
        [command, path, port] if command == "serve" => {
            server::serve(Model::load(Store::open(Path::new(path))?)?, port.parse()?)
        }
        [command, path, tokenizer, first, second] if command == "publish-jade" => gguf::publish(
            &mut Store::open(Path::new(path))?,
            Path::new(tokenizer),
            first,
            second,
        ),
        [command, path, directory] if command == "publish" => {
            weights::publish(&mut Store::open(Path::new(path))?, Path::new(directory))
        }
        [command, path, name, count, prompt] if command == "generate" => {
            let mut model = Model::load(Store::open(Path::new(path))?)?;
            let result = model.generate(
                name,
                prompt,
                count.parse()?,
                sampling::Sampler::new(0.0, 1, 1.0, 0)?,
                |_| Ok(()),
            )?;
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        _ => anyhow::bail!(
            "publish STORE MODEL_DIRECTORY | publish-jade STORE TOKENIZER FIRST SECOND | generate STORE SESSION COUNT PROMPT | serve STORE PORT | release-session STORE SESSION"
        ),
    }
}
