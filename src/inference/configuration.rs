use crate::{nn::modules::transformer::Architecture, storage::Store};
use anyhow::{Result, bail, ensure};
use serde::Serialize;
use std::ptr::NonNull;

pub(crate) const BATCH_LIMIT: usize = 32;

trait Parameter: Sized {
    const LANGTYPE: &'static str;
    type Binding;
    fn publish(&self, store: &mut Store, path: &str) -> Result<()> {
        let bytes = self.bytes();
        store
            .allocate_typed(path, bytes.len(), Self::LANGTYPE)?
            .copy_from_slice(bytes);
        Ok(())
    }
    fn bind(store: &mut Store, path: &'static str) -> Result<Self::Binding>;
    fn read(store: &mut Store, binding: &Self::Binding) -> Result<Self>;
    fn update(&self, store: &mut Store, binding: &mut Self::Binding) -> Result<()>;
    fn bytes(&self) -> &[u8];
}

macro_rules! numbers {
    ($($kind:ty => $langtype:literal),+) => {$(
        impl Parameter for $kind {
            const LANGTYPE: &'static str = $langtype;
            type Binding = NonNull<[u8]>;

            fn bind(store: &mut Store, path: &'static str) -> Result<Self::Binding> {
                store.bind_body(path)
            }

            fn read(_: &mut Store, binding: &Self::Binding) -> Result<Self> {
                bytemuck::checked::try_from_bytes::<Self>(unsafe { binding.as_ref() })
                    .copied().map_err(|error| anyhow::anyhow!("invalid parameter: {error:?}"))
            }

            fn update(&self, _: &mut Store, binding: &mut Self::Binding) -> Result<()> {
                unsafe { binding.as_mut() }.copy_from_slice(self.bytes());
                Ok(())
            }

            fn bytes(&self) -> &[u8] {
                bytemuck::bytes_of(self)
            }
        }
    )+};
}

numbers!(
    usize => "uint64", u64 => "uint64", u16 => "uint16",
    f32 => "float32", f64 => "float64", bool => "bool"
);

impl Parameter for String {
    const LANGTYPE: &'static str = "[]char/utf8";
    type Binding = &'static str;

    fn bind(_: &mut Store, path: &'static str) -> Result<Self::Binding> {
        Ok(path)
    }

    fn read(store: &mut Store, path: &Self::Binding) -> Result<Self> {
        Ok(std::str::from_utf8(store.read(path)?)?.to_owned())
    }

    fn update(&self, store: &mut Store, path: &mut Self::Binding) -> Result<()> {
        self.publish(store, path)
    }

    fn bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

macro_rules! parameters {
    ($($field:ident: $kind:ty = $default:expr => $path:literal),+ $(,)?) => {
        #[derive(Clone, Serialize)]
        pub struct Configuration {
            $(#[serde(rename = $path)] pub $field: $kind,)+
        }

        impl Default for Configuration {
            fn default() -> Self {
                Self { $($field: $default,)+ }
            }
        }

        impl Configuration {
            fn write(&self, store: &mut Store) -> Result<()> {
                $(self.$field.publish(store,$path)?;)+
                Ok(())
            }
        }

        pub struct InferenceStore {
            $( $field: <$kind as Parameter>::Binding, )+
            store: Store,
        }

        impl InferenceStore {
            pub fn open(mut store: Store) -> Result<Self> {
                let _guard = store.lock("inference")?;
                Ok(Self { $($field: <$kind>::bind(&mut store, $path)?,)+ store })
            }

            pub(super) fn storage(&mut self) -> &mut Store {
                &mut self.store
            }

            fn snapshot(&mut self) -> Result<Configuration> {
                Ok(Configuration { $($field: <$kind>::read(&mut self.store, &self.$field)?,)+ })
            }

            pub fn load(&mut self) -> Result<Configuration> {
                let _guard = self.store.lock("inference")?;
                let configuration = self.snapshot()?;
                configuration.validate()?;
                Ok(configuration)
            }

            pub fn set(&mut self, path: &str, input: &str) -> Result<()> {
                let _guard = self.store.lock("inference")?;
                let mut next = self.snapshot()?;
                match path {
                    $($path => {
                        next.$field = input.parse::<$kind>()?;
                        next.validate()?;
                        next.$field.update(&mut self.store, &mut self.$field)
                    },)+
                    _ => bail!("unknown inference parameter {path}"),
                }
            }
        }
    }
}

parameters! {
    maximum_requests: usize = 4 => "/inference/batch/maximum_requests",
    maximum_batch_tokens: usize = 32 => "/inference/batch/maximum_tokens",
    prefill_chunk: usize = 8 => "/inference/batch/prefill_tokens",
    speculative_tokens: usize = 0 => "/inference/decoding/speculative_tokens",
    matching_tokens: usize = 3 => "/inference/decoding/matching_tokens",
    temperature: f32 = 0.0 => "/inference/decoding/temperature",
    top_k: usize = usize::MAX => "/inference/decoding/top_k",
    top_p: f64 = 1.0 => "/inference/decoding/top_p",
    repetition_penalty: f32 = 1.0 => "/inference/decoding/repetition_penalty",
    seed: u64 = 0 => "/inference/decoding/seed",
    maximum_new_tokens: usize = 128 => "/inference/generation/maximum_new_tokens",
    maximum_context_tokens: usize = usize::MAX => "/inference/generation/maximum_context_tokens",
    reuse_prompt: bool = true => "/inference/cache/reuse_prompt",
    projection_rows: usize = 4096 => "/inference/device/projections/rows_per_block",
    retained_blocks: usize = 8 => "/inference/device/projections/retained_blocks",
    model_name: String = "qwen".into() => "/inference/service/model_name",
    default_session: String = "default".into() => "/inference/service/default_session",
    stream: bool = false => "/inference/service/stream",
    port: u16 = 8080 => "/inference/service/port",
    maximum_request_bytes: u64 = 1_048_576 => "/inference/service/maximum_request_bytes",
    system_prompt: String = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.".into() => "/inference/chat/system_prompt",
    assistant_prefix: String = String::new() => "/inference/chat/assistant_prefix",
}

impl Configuration {
    pub fn publish(store: &mut Store, architecture: &Architecture) -> Result<()> {
        let _guard = store.lock("inference")?;
        let mut configuration = Self::default();
        match architecture {
            Architecture::DeepSeekV41 => {
                configuration.maximum_context_tokens = 512;
                configuration.prefill_chunk = 1;
                configuration.model_name = "DeepSeek-V4.1-Flash".into();
                configuration.system_prompt.clear();
                configuration.assistant_prefix = "</think>".into();
            }
            Architecture::DenseQwen(parameters) => {
                configuration.maximum_context_tokens = parameters.maximum_positions;
                configuration
                    .system_prompt
                    .clone_from(&parameters.system_prompt);
                configuration
                    .assistant_prefix
                    .clone_from(&parameters.assistant_prefix);
            }
            Architecture::Qwen4(_) => {
                configuration.maximum_context_tokens = 1_048_576;
                configuration.prefill_chunk = 1;
                configuration.system_prompt = "Reasoning effort is set to off.".into();
                configuration.assistant_prefix = "<think></think>".into();
            }
        }
        configuration.write(store)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=BATCH_LIMIT).contains(&self.maximum_requests)
                && self.maximum_batch_tokens >= self.maximum_requests
                && (1..=32).contains(&self.prefill_chunk)
                && self.speculative_tokens <= 8
                && self.matching_tokens > 0,
            "invalid batch or speculation limits"
        );
        ensure!(
            self.temperature.is_finite()
                && self.temperature >= 0.0
                && self.top_k > 0
                && self.top_p > 0.0
                && self.top_p <= 1.0
                && self.repetition_penalty.is_finite()
                && self.repetition_penalty > 0.0,
            "invalid decoding parameters"
        );
        ensure!(
            self.maximum_new_tokens > 0 && self.maximum_context_tokens > 0,
            "invalid token limit"
        );
        ensure!(
            (1..=16384).contains(&self.projection_rows) && self.retained_blocks > 0,
            "invalid projection limits"
        );
        ensure!(
            self.port > 0
                && self.maximum_request_bytes > 0
                && self.maximum_request_bytes < u64::MAX,
            "invalid service limits"
        );
        ensure!(
            !self.model_name.is_empty()
                && (1..=100).contains(&self.default_session.len())
                && self
                    .default_session
                    .as_str()
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
            "invalid service names"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readers_keep_their_snapshot_until_the_next_request() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut writer = Store::open(directory.path())?;
        Configuration::default().write(&mut writer)?;
        let mut writer = InferenceStore::open(writer)?;
        let mut reader = InferenceStore::open(Store::open(directory.path())?)?;
        let bound = reader.repetition_penalty;
        let first = reader.load()?;
        let budget = "/inference/batch/maximum_tokens";
        assert!(writer.set(budget, "3").is_err());
        writer.set(budget, "8")?;
        assert!(
            writer
                .set("/inference/batch/maximum_requests", "9")
                .is_err()
        );
        assert_eq!(reader.load()?.maximum_batch_tokens, 8);
        let key = "/inference/decoding/repetition_penalty";
        writer.set(key, "1.1")?;
        let longer = "简洁回答".repeat(256);
        writer.set("/inference/chat/system_prompt", &longer)?;
        writer.set("/inference/service/stream", "true")?;
        assert!(writer.set(key, "0").is_err());
        assert!(writer.set("/model/config", "1").is_err());
        assert!(
            writer
                .set("/inference/device/projections/retained_blocks", "0")
                .is_err()
        );
        assert_eq!(reader.storage().read(key)?, &1.1f32.to_ne_bytes());
        let second = reader.load()?;
        assert!(std::ptr::eq(
            bound.as_ptr(),
            reader.store.bind_body(key)?.as_ptr()
        ));
        assert_eq!(first.repetition_penalty, 1.0);
        assert!(!first.stream);
        assert!(second.stream);
        assert_eq!(second.repetition_penalty, 1.1);
        assert_eq!(second.system_prompt, longer);
        Ok(())
    }
}
