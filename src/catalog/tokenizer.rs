use super::fields;
use crate::storage::Store;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tokenizers::Tokenizer;

const SETTINGS: &str = "/model/tokenizer/settings";
const TERMS: &str = "/model/tokenizer/vocabulary/terms";
const IDENTIFIERS: &str = "/model/tokenizer/vocabulary/identifiers";
const MERGES: &str = "/model/tokenizer/merges";
const PAIRS: &str = "/model/tokenizer/paired_merges";

fn strings<'a>(store: &mut Store, path: &str, values: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut text = String::new();
    let mut offsets = vec![0u64];
    for value in values {
        text.push_str(value);
        offsets.push(text.len() as u64);
    }
    store.put_text(path, &text)?;
    store.put_slice(&format!("{path}/offsets"), &offsets)
}

fn load_strings(store: &mut Store, path: &str) -> Result<Vec<String>> {
    let offsets = store.array::<u64>(&format!("{path}/offsets"))?.to_vec();
    let text = store.text(path)?;
    offsets
        .windows(2)
        .map(|pair| {
            Ok(text
                .get(pair[0] as usize..pair[1] as usize)
                .context("tokenizer string range")?
                .to_owned())
        })
        .collect()
}

pub(super) fn publish(store: &mut Store, source: &std::path::Path) -> Result<()> {
    let mut settings: Value =
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(source)?))?;
    let model = settings["model"]
        .as_object_mut()
        .context("missing tokenizer model")?;
    if model.get("vocab").is_some_and(Value::is_object) {
        let vocabulary = model.remove("vocab").unwrap();
        let entries = vocabulary.as_object().unwrap();
        strings(store, TERMS, entries.keys().map(String::as_str))?;
        let identifiers = entries
            .values()
            .map(|id| {
                Ok(u32::try_from(
                    id.as_u64().context("invalid token identifier")?,
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        store.put_slice(IDENTIFIERS, &identifiers)?;
    }
    if let Some(merges) = model.remove("merges") {
        let rows = merges.as_array().context("invalid merge table")?;
        let paired = rows.first().is_some_and(Value::is_array);
        let mut values = Vec::with_capacity(rows.len() * (1 + usize::from(paired)));
        for row in rows {
            let terms = if paired {
                let pair = row.as_array().context("expected merge pair")?;
                ensure!(pair.len() == 2, "expected merge pair");
                pair.as_slice()
            } else {
                std::slice::from_ref(row)
            };
            for term in terms {
                values.push(term.as_str().context("expected merge string")?);
            }
        }
        strings(store, MERGES, values.into_iter())?;
        store.put(PAIRS, paired)?;
    }
    fields::publish(store, SETTINGS, &settings)?;
    load(store)?;
    Ok(())
}

pub(super) fn load(store: &mut Store) -> Result<Tokenizer> {
    let mut settings = fields::read(store, SETTINGS)?;
    let model = settings["model"]
        .as_object_mut()
        .context("missing tokenizer model")?;
    if store.contains(IDENTIFIERS)? {
        let terms = load_strings(store, TERMS)?;
        let identifiers = store.array::<u32>(IDENTIFIERS)?;
        ensure!(terms.len() == identifiers.len(), "invalid vocabulary");
        model.insert(
            "vocab".into(),
            Value::Object(
                terms
                    .into_iter()
                    .zip(identifiers.iter().copied().map(Value::from))
                    .collect(),
            ),
        );
    }
    if store.contains(PAIRS)? {
        let terms = load_strings(store, MERGES)?;
        let merges = if store.scalar::<bool>(PAIRS)? {
            ensure!(terms.len().is_multiple_of(2), "unpaired merge");
            let mut terms = terms.into_iter();
            let mut rows = Vec::with_capacity(terms.len() / 2);
            while let Some(left) = terms.next() {
                rows.push(Value::Array(vec![
                    left.into(),
                    terms.next().unwrap().into(),
                ]));
            }
            rows
        } else {
            terms.into_iter().map(Value::from).collect()
        };
        model.insert("merges".into(), Value::Array(merges));
    }
    Ok(serde_json::from_value(settings)?)
}

#[test]
#[ignore = "requires the source tokenizer file"]
fn published_vocabulary_matches_source() -> Result<()> {
    let source = std::path::PathBuf::from(std::env::var("DEEPX_INFER_TOKENIZER")?);
    let directory = tempfile::tempdir()?;
    publish(&mut Store::open(directory.path())?, &source)?;
    let mut store = Store::open(directory.path())?;
    let actual = load(&mut store)?;
    let expected = Tokenizer::from_file(source).map_err(anyhow::Error::from_boxed)?;
    assert_eq!(actual.get_vocab(true), expected.get_vocab(true));
    for text in [
        "Hello, world!",
        "深度学习，推理。",
        "a/b%\0🪶",
        "<|im_start|>user\n17 + 25",
    ] {
        let encode = |tokenizer: &Tokenizer| {
            tokenizer
                .encode(text, true)
                .map_err(anyhow::Error::from_boxed)
        };
        assert_eq!(encode(&actual)?.get_ids(), encode(&expected)?.get_ids());
    }
    Ok(())
}
