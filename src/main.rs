use anyhow::Result;
use deepx_infer::inference::{
    Engine,
    configuration::{Configuration, InferenceStore, PAGE_LIMIT, PrefillPlan},
};
use deepx_infer::nn::linear::float8;
use deepx_infer::storage::{Store, session};
use deepx_infer::{nn::modules::transformer::deepseek, service};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::{env, path::Path};

fn main() -> Result<()> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    match arguments.as_slice() {
        [command, path, source] if command == "merge-cluster" => {
            anyhow::ensure!(
                Path::new(source).join("storage").is_file(),
                "missing cluster inventory"
            );
            deepx_infer::storage::cluster::merge(
                &mut Store::open(Path::new(path))?,
                &mut Store::open(Path::new(source))?,
            )
        }
        [command, path] if command == "record-cluster" => {
            let mut store = Store::open(Path::new(path))?;
            println!("{}", deepx_infer::storage::cluster::record(&mut store)?);
            Ok(())
        }
        [command, path, directory] if command == "record-context-benchmark" => {
            deepx_infer::inference::record_context_benchmark(
                &mut Store::open(Path::new(path))?,
                Path::new(directory),
            )
        }
        [command, path] if command == "record-expert-load" => {
            use std::io::Read;
            let mut data = Vec::new();
            std::io::stdin()
                .take(40 * 384 * 4 + 1)
                .read_to_end(&mut data)?;
            deepseek::experts::record(&mut Store::open(Path::new(path))?, &data)
        }
        [command, path] if command == "record-projection-benchmark" => {
            let data = std::io::read_to_string(std::io::stdin())?;
            float8::record_benchmark(&mut Store::open(Path::new(path))?, data.as_bytes())
        }
        [command, path, total, rows, requests] if command == "configure-prefill" => {
            PrefillPlan::configure(
                &mut Store::open(Path::new(path))?,
                total.parse()?,
                rows.parse()?,
                requests.parse()?,
            )
        }
        [command, path] if command == "kernel-plan" => {
            let mut store = Store::open(Path::new(path))?;
            let mut plan = float8::snapshot(&mut store)?;
            deepseek::experts::snapshot(&mut store, &mut plan)?;
            PrefillPlan::snapshot(&mut store, &mut plan)?;
            if store.contains(deepseek::HISTORY_HEADS_PLAN)? {
                plan[deepseek::HISTORY_HEADS_PLAN] =
                    serde_json::json!(store.read(deepseek::HISTORY_HEADS_PLAN)?);
            }
            for key in [
                deepseek::SHARED_HISTORY_PLAN,
                deepseek::REPLAY_ROWS,
                deepseek::SINGLE_SCORE_ROWS,
                deepseek::INDEX_PARALLEL_PLAN,
                deepseek::INDEX_MATRIX_PLAN,
                deepseek::OWNER_HISTORY_PLAN,
                deepseek::REPLICATED_HISTORY_PLAN,
                deepseek::REQUEST_HISTORY_PLAN,
                deepseek::PRIMARY_HISTORY_PLAN,
                deepseek::HISTORY_MATRIX_PLAN,
            ] {
                if store.contains(key)? {
                    plan[key] = store.scalar::<u32>(key)?.into();
                }
            }
            println!("{}", serde_json::to_string_pretty(&plan)?);
            Ok(())
        }
        [command, path] if command == "initialize-decoding" => {
            Configuration::initialize_decoding(&mut Store::open(Path::new(path))?)
        }
        [command, path] if command == "configuration" => {
            let mut store = Store::open(Path::new(path))?;
            let placement = if store.contains(deepseek::READY)? {
                let _guard = store.lock("inference")?;
                Some((
                    deepseek::experts::devices(&mut store)?,
                    float8::policy(&mut store)?,
                    deepseek::reduction_order(&mut store)?,
                    deepseek::shared_history_minimum(&mut store)?,
                    store
                        .contains(deepseek::HISTORY_HEADS)?
                        .then(|| store.read(deepseek::HISTORY_HEADS).map(<[u8]>::to_vec))
                        .transpose()?,
                    deepseek::experts::settings(&mut store)?,
                ))
            } else {
                None
            };
            let limit = InferenceStore::page_limit(&mut store)?;
            let reject = InferenceStore::reject_downloads(&mut store)?;
            let draft_limits = InferenceStore::draft_limits(&mut store)?;
            let mut settings = if placement.is_some() && !store.contains("/model/published")? {
                serde_json::json!({})
            } else {
                InferenceStore::open(store)?.settings()?
            };
            settings[deepx_infer::inference::configuration::DRAFT_LIMITS] =
                serde_json::json!(draft_limits);
            settings[deepx_infer::inference::configuration::REJECT_DOWNLOADS] = reject.into();
            if let Some(limit) = limit {
                settings[PAGE_LIMIT] = serde_json::json!(limit);
            }
            if let Some((devices, minimum, reduction, history, heads, experts)) = placement {
                settings.as_object_mut().unwrap().extend(experts);
                settings[float8::MINIMUM] = minimum;
                settings[deepseek::SHARED_HISTORY_MINIMUM] = serde_json::json!(history);
                settings[deepseek::REDUCTION_ORDER] = serde_json::json!(reduction);
                if let Some(heads) = heads {
                    settings[deepseek::HISTORY_HEADS] = serde_json::json!(heads);
                }
                settings[deepseek::PLACEMENT] = serde_json::json!(devices);
            }
            println!("{}", serde_json::to_string_pretty(&settings)?);
            Ok(())
        }
        [command, path, key, value] if command == "configure" => {
            let mut store = Store::open(Path::new(path))?;
            if matches!(
                key.as_str(),
                float8::MINIMUM
                    | deepseek::BOUNDED_REPLAY
                    | deepseek::INDEX_PARALLEL_MINIMUM
                    | deepseek::INDEX_MATRIX_MINIMUM
                    | deepseek::OWNER_HISTORY_MINIMUM
                    | deepseek::REPLICATED_HISTORY_MAXIMUM
                    | deepseek::REQUEST_HISTORY_MINIMUM
                    | deepseek::PRIMARY_HISTORY_MINIMUM
                    | deepseek::HISTORY_MATRIX_MINIMUM
                    | deepseek::HISTORY_HEADS
                    | deepseek::PARALLEL_VOCABULARY
                    | deepseek::experts::RELOCATE
                    | deepseek::experts::REPLICAS
                    | deepseek::experts::INTERVAL
                    | deepseek::experts::ROUTED_MINIMUM
                    | deepseek::experts::ROUTED_WIDE_MINIMUM
                    | deepseek::experts::SHARED_MINIMUM
            ) || (matches!(
                key.as_str(),
                deepseek::PLACEMENT | deepseek::SHARED_HISTORY_MINIMUM | deepseek::REDUCTION_ORDER
            ) && store.contains(deepseek::READY)?)
            {
                return deepseek::configure(&mut store, key, value);
            }
            InferenceStore::open(store)?.set(key, value)
        }
        [command, path, frame] if command == "expert-frame" => {
            println!(
                "{}",
                deepseek::execution::snapshot(&mut Store::open(Path::new(path))?, frame)?
            );
            Ok(())
        }
        [command, path, key] if command == "model-tree" => {
            println!(
                "{}",
                deepseek::structure::inspect(&mut Store::open(Path::new(path))?, key)?
            );
            Ok(())
        }
        [command, path, layer @ ..] if command == "deepseek-experts" && layer.len() <= 1 => {
            deepseek::execution::run(
                &mut Store::open(Path::new(path))?,
                layer.first().map(|value| value.parse()).transpose()?,
            )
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
        [command, path, source, destination] if command == "fork-session" => {
            session::fork(&mut Store::open(Path::new(path))?, source, destination)
        }
        [command, path, name] if command == "release-session" => {
            session::release(&mut Store::open(Path::new(path))?, name)
        }
        [command, path, port @ ..] if command == "serve" && port.len() <= 1 => service::serve(
            Path::new(path),
            port.first().map(|value| value.parse()).transpose()?,
        ),
        [command, path, name, count @ .., prompt] if command == "generate" && count.len() <= 1 => {
            let mut model = Engine::load(Store::open(Path::new(path))?)?;
            let mut configuration = model.configuration()?;
            if let Some(count) = count.first() {
                configuration.maximum_new_tokens = count.parse()?;
            }
            let input;
            let prompt = match prompt.as_str() {
                "--stdin" => {
                    input = std::io::read_to_string(std::io::stdin())?;
                    &input
                }
                value => value,
            };
            let prompt = model.prepare(name, prompt, configuration)?;
            let result = model.generate(prompt, |_| Ok(()))?;
            println!("{}", serde_json::to_string(&result)?);
            model.shutdown()
        }
        _ => anyhow::bail!(
            "expert-frame STORE FRAME | model-tree STORE PATH | deepseek-experts STORE [LAYER] | lookup-engram STORE TOKENS_JSON | record-projection-benchmark STORE | record-context-benchmark STORE DIRECTORY | record-expert-load STORE | kernel-plan STORE | initialize-decoding STORE | configuration STORE | configure STORE PATH VALUE | generate STORE SESSION [COUNT] (PROMPT | --stdin) | serve STORE [PORT] | fork-session STORE SOURCE DESTINATION | release-session STORE SESSION"
        ),
    }
}
