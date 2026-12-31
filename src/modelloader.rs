use crate::{
    catalog::{Catalog, map},
    inference::configuration::Configuration,
    nn::modules::transformer::{Architecture, deepseek, dense_qwen, qwen4},
    storage::{Store, session::PAGE_ROWS},
    weight::{Source, gguf, safe_tensors},
};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    ffi::{CStr, CString, c_char},
    path::PathBuf,
};

pub(crate) const HIGH_EFFORT: u8 = 75;

pub(crate) fn deepseek_defaults() -> Configuration {
    Configuration {
        temperature: 1.0,
        top_p: 1.0,
        reasoning_effort: HIGH_EFFORT,
        maximum_new_tokens: 65_536,
        maximum_batch_tokens: 2 * PAGE_ROWS,
        prefill_rows: 2 * PAGE_ROWS,
        prefill_chunk: PAGE_ROWS,
        decode_rows: 32,
        model_name: "DeepSeek-V4.1-Flash".into(),
        system_prompt: String::new(),
        ..Configuration::default()
    }
}

#[cfg(test)]
pub(crate) fn benchmark_defaults(context: usize) -> Result<Configuration> {
    use crate::inference::configuration::{Deployment, InferenceStore};
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    Deployment::default()
        .limits(context as u64)?
        .publish(&mut store)?;
    Configuration::publish(&mut store, &Architecture::DeepSeekV41)?;
    InferenceStore::open(store)?.load()
}

#[derive(Deserialize)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
enum DenseWeights {
    Safetensors {
        path: PathBuf,
    },
    Quantized8 {
        path: PathBuf,
        names: BTreeMap<String, String>,
        draft: Option<PathBuf>,
    },
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    DenseQwen {
        store: PathBuf,
        parameters: Box<dense_qwen::Parameters>,
        weights: DenseWeights,
        tokenizer: PathBuf,
    },
    GgufMetadata {
        shards: Vec<PathBuf>,
    },
    Qwen4 {
        parameters: Box<qwen4::Parameters>,
        store: PathBuf,
        tokenizer: PathBuf,
        shards: Vec<PathBuf>,
    },
    #[serde(rename = "deepseek_v41")]
    DeepSeekV41 {
        store: PathBuf,
        directory: PathBuf,
        parameters: Value,
        limits: Option<crate::inference::configuration::Deployment>,
        weightbit: Option<u8>,
        activitebit: Option<u8>,
    },
    Engram {
        store: PathBuf,
        directory: PathBuf,
    },
    EngramRows {
        tokenizer: PathBuf,
        tokens: Vec<u32>,
    },
    Attention {
        store: PathBuf,
    },
    #[serde(rename = "dspark")]
    DSpark {
        store: PathBuf,
        directory: PathBuf,
    },
    Indexer {
        store: PathBuf,
    },
    Resident {
        store: PathBuf,
        layer: Option<usize>,
    },
}

impl Request {
    fn execute(self) -> Result<(Value, Option<Store>)> {
        match self {
            Self::DenseQwen {
                store,
                parameters,
                weights,
                tokenizer,
            } => {
                let mapping;
                let draft_mapping;
                let source = match weights {
                    DenseWeights::Safetensors { path } => {
                        mapping = map(&path)?;
                        safe_tensors::parse(&mapping)?
                    }
                    DenseWeights::Quantized8 { path, names, draft } => {
                        mapping = map(&path)?;
                        let mut source = Source::default();
                        gguf::parse(&mapping, &mut source, &mut BTreeMap::new())?;
                        let mut source = source.rename_quantized(names)?;
                        if let Some(path) = draft {
                            draft_mapping = map(&path)?;
                            source.insert_dense(&draft_mapping, "draft.")?;
                        }
                        source
                    }
                };
                parameters.validate(&source)?;
                Catalog::publish(
                    &mut Store::open(&store)?,
                    Architecture::DenseQwen(*parameters),
                    source,
                    &tokenizer,
                )?;
            }
            Self::GgufMetadata { shards } => {
                let mut metadata = BTreeMap::new();
                for shard in shards {
                    gguf::parse(&map(&shard)?, &mut Source::default(), &mut metadata)?;
                }
                metadata.retain(|key, values| !key.starts_with("tokenizer.") && !values.is_empty());
                return Ok((serde_json::to_value(metadata)?, None));
            }
            Self::Qwen4 {
                parameters,
                store,
                tokenizer,
                shards,
            } => {
                let mappings = shards
                    .iter()
                    .map(|path| map(path))
                    .collect::<Result<Vec<_>>>()?;
                let mut metadata = BTreeMap::new();
                let mut source = Source::default();
                for mapping in &mappings {
                    gguf::parse(mapping, &mut source, &mut metadata)?;
                }
                parameters.validate(&source)?;
                Catalog::publish(
                    &mut Store::open(&store)?,
                    Architecture::Qwen4(parameters),
                    source,
                    &tokenizer,
                )?;
            }
            Self::DeepSeekV41 {
                store,
                directory,
                parameters,
                limits,
                weightbit,
                activitebit,
            } => {
                let precision = deepseek::structure::RoutedPrecision::new(weightbit, activitebit)?;
                let count = deepseek::structure::publish(
                    &mut Store::open(&store)?,
                    &directory,
                    &parameters,
                    limits,
                    precision,
                )?;
                return Ok((json!({"tensors":count}), None));
            }
            Self::Engram { store, directory } => {
                deepseek::publish(&mut Store::open(&store)?, &directory)?
            }
            Self::EngramRows { tokenizer, tokens } => {
                let mapping = deepseek::engram::token_map(&tokenizer)?;
                return Ok((
                    serde_json::to_value(deepseek::engram::rows(&mapping, &tokens)?)?,
                    None,
                ));
            }
            Self::Attention { store } => {
                let mut store = Store::open(&store)?;
                let report = deepseek::loader::attention(&mut store)?;
                return Ok((report, Some(store)));
            }
            Self::DSpark { store, directory } => {
                let mut store = Store::open(&store)?;
                let report = deepseek::dspark::publish(&mut store, &directory)?;
                return Ok((report, Some(store)));
            }
            Self::Indexer { store } => {
                let mut store = Store::open(&store)?;
                let report = deepseek::loader::indexer(&mut store)?;
                return Ok((report, Some(store)));
            }
            Self::Resident { store, layer } => {
                let mut store = Store::open(&store)?;
                let report = deepseek::loader::resident(&mut store, layer)?;
                return Ok((report, Some(store)));
            }
        }
        Ok((json!({"published":true}), None))
    }
}

struct Publication {
    response: CString,
    owner: Option<Store>,
}

#[unsafe(no_mangle)]
unsafe extern "C" fn deepx_infer_model_load(
    request: *const c_char,
    response: *mut *const c_char,
) -> *mut Publication {
    let result = std::panic::catch_unwind(|| -> Result<_> {
        let bytes = unsafe { CStr::from_ptr(request) }.to_bytes();
        serde_json::from_slice::<Request>(bytes)?.execute()
    });
    let (body, owner) = match result {
        Ok(Ok((value, owner))) => (json!({"result":value}), owner),
        Ok(Err(error)) => (json!({"error":format!("{error:#}")}), None),
        Err(_) => (json!({"error":"model loader panicked"}), None),
    };
    let publication = Box::new(Publication {
        response: CString::new(body.to_string()).unwrap(),
        owner,
    });
    unsafe { *response = publication.response.as_ptr() };
    Box::into_raw(publication)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn deepx_infer_model_close(publication: *mut Publication) {
    let mut publication = unsafe { Box::from_raw(publication) };
    if let Some(owner) = &mut publication.owner
        && let Err(error) = owner.drain_publications()
    {
        eprintln!("close model publications: {error:#}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_loader_accepts_legacy_and_paired_bit_widths() -> Result<()> {
        let mut request =
            json!({"operation":"deepseek_v41","store":"s","directory":"d","parameters":{}});
        for expected in [None, Some((4, 16))] {
            if let Some((weight, activation)) = expected {
                request["weightbit"] = weight.into();
                request["activitebit"] = activation.into();
            }
            let Request::DeepSeekV41 {
                weightbit,
                activitebit,
                ..
            } = serde_json::from_value(request.clone())?
            else {
                unreachable!()
            };
            assert_eq!((weightbit, activitebit), expected.unzip());
        }
        request["weightbit"] = 256.into();
        assert!(serde_json::from_value::<Request>(request).is_err());
        Ok(())
    }
}
