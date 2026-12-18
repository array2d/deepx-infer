use anyhow::Result;
use inkstone::{catalog, model::deepseek, storage::Store};
use std::{
    env,
    io::{self, Write},
    path::Path,
};

fn main() -> Result<()> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    match arguments.as_slice() {
        [model, path, directory] if model == "deepseek" || model == "deepseek-experts" => {
            let count = deepseek::structure::publish(
                &mut Store::open(Path::new(path))?,
                Path::new(directory),
                model == "deepseek",
            )?;
            println!("{}", serde_json::json!({"tensors":count}));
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
        [model, path, layer @ ..] if model == "resident" && layer.len() <= 1 => {
            let mut store = Store::open(Path::new(path))?;
            let resident = deepseek::loader::resident(
                &mut store,
                layer.first().map(|value| value.parse()).transpose()?,
            )?;
            println!("{resident}");
            io::stdout().flush()?;
            io::stdin().read_line(&mut String::new())?;
            Ok(())
        }
        [model, path, directory] if model == "engram" => {
            deepseek::publish(&mut Store::open(Path::new(path))?, Path::new(directory))
        }
        [model, path, directory] if model == "qwen2" => {
            catalog::publish_qwen2(&mut Store::open(Path::new(path))?, Path::new(directory))
        }
        [model, path, tokenizer, first, second] if model == "qwen4" => catalog::publish_qwen4(
            &mut Store::open(Path::new(path))?,
            Path::new(tokenizer),
            first,
            second,
        ),
        _ => anyhow::bail!(
            "modelloader deepseek|deepseek-experts|engram|qwen2 STORE MODEL_DIRECTORY | qwen4 STORE TOKENIZER FIRST SECOND | engram-rows TOKENIZER_JSON TOKENS_JSON | resident STORE [LAYER]"
        ),
    }
}
