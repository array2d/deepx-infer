use crate::storage::Store;
use anyhow::{Context, Result, ensure};
use serde_json::Value;

fn field(name: &str) -> String {
    name.replace('%', "%25")
        .replace('/', "%2F")
        .replace('@', "%40")
        .replace('\0', "%00")
}

pub(crate) fn publish(store: &mut Store, path: &str, value: &Value) -> Result<()> {
    match value {
        Value::String(text) => store.put_text(path, text),
        Value::Bool(value) => store.put(path, *value),
        Value::Number(number) if number.is_u64() => store.put(path, number.as_u64().unwrap()),
        Value::Number(number) if number.is_i64() => store.put(path, number.as_i64().unwrap()),
        Value::Number(number) => store.put(path, number.as_f64().unwrap()),
        Value::Array(values) if values.iter().all(Value::is_u64) => store.put_slice(
            path,
            &values
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect::<Vec<_>>(),
        ),
        Value::Array(values) if values.iter().all(Value::is_i64) => store.put_slice(
            path,
            &values
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect::<Vec<_>>(),
        ),
        Value::Array(values) if values.iter().all(Value::is_f64) => store.put_slice(
            path,
            &values
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect::<Vec<_>>(),
        ),
        Value::Array(values) if values.iter().all(Value::is_boolean) => store.put_slice(
            path,
            &values
                .iter()
                .map(|v| v.as_bool().unwrap())
                .collect::<Vec<_>>(),
        ),
        Value::Array(values) => {
            for (index, child) in values.iter().enumerate() {
                publish(store, &format!("{path}/{index}"), child)?;
            }
            store.put(&format!("{path}/@length"), values.len())?;
            store.write_typed(path, &[], "lib")
        }
        Value::Object(fields) => {
            for (name, child) in fields {
                ensure!(!name.is_empty(), "empty field at {path}");
                publish(store, &format!("{path}/{}", field(name)), child)?;
            }
            store.write_typed(path, &[], "lib")
        }
        Value::Null => {
            store.put(&format!("{path}/@present"), false)?;
            store.write_typed(path, &[], "lib")
        }
    }
}

pub(crate) fn read(store: &mut Store, path: &str) -> Result<Value> {
    let kind = store.langtype(path)?.to_owned();
    Ok(match kind.as_str() {
        "lib" => {
            let root = format!("{path}/");
            let mut children = store.children(&root)?;
            children.retain(|key| !key.ends_with('/'));
            if children.iter().any(|key| key.ends_with("/@length")) {
                let count = store.scalar::<usize>(&format!("{root}@length"))?;
                Value::Array(
                    (0..count)
                        .map(|index| read(store, &format!("{root}{index}")))
                        .collect::<Result<_>>()?,
                )
            } else if children.iter().any(|key| key.ends_with("/@present")) {
                Value::Null
            } else {
                let mut fields = serde_json::Map::new();
                for key in children {
                    let name = key[root.len()..]
                        .replace("%00", "\0")
                        .replace("%40", "@")
                        .replace("%2F", "/")
                        .replace("%25", "%");
                    fields.insert(name, read(store, &key)?);
                }
                Value::Object(fields)
            }
        }
        "[]char/utf8" => std::str::from_utf8(store.read(path)?)?.into(),
        "bool" => store.scalar::<bool>(path)?.into(),
        "int64" => store.scalar::<i64>(path)?.into(),
        "uint64" => store.scalar::<u64>(path)?.into(),
        "float64" => store.scalar::<f64>(path)?.into(),
        array => match array.split_once(']').context("expected array")?.1 {
            "uint64" => serde_json::to_value(store.array::<u64>(path)?)?,
            "int64" => serde_json::to_value(store.array::<i64>(path)?)?,
            "float64" => serde_json::to_value(store.array::<f64>(path)?)?,
            "bool" => serde_json::to_value(store.array::<bool>(path)?)?,
            _ => anyhow::bail!("unsupported field type {kind} at {path}"),
        },
    })
}

#[test]
fn fields_keep_native_types_and_names() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let value = serde_json::json!({"layers":[1,2,3], "nested":{"x/y":false, "@length":null}, "text":"\u{0}特殊", "mixed":[1, true, -2, 0.5, [], {}]});
    publish(&mut store, "/model/config", &value)?;
    assert_eq!(store.langtype("/model/config/layers")?, "[3]uint64");
    assert_eq!(store.langtype("/model/config/nested/x%2Fy")?, "bool");
    assert_eq!(read(&mut store, "/model/config")?, value);
    Ok(())
}
