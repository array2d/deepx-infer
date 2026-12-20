use crate::{
    nn::modules::transformer::Architecture,
    storage::{
        Store, cuda_memory,
        session::{Layout, Restoration, Session},
    },
};
use anyhow::{Result, bail, ensure};
use serde::Serialize;
use std::ptr::NonNull;

pub(crate) const BATCH_LIMIT: usize = 32;
pub(super) const PROPOSAL_LIMIT: usize = 8;
pub const DRAFT_LIMITS: &str = "/inference/decoding/draft_limit_by_batch";
pub const REJECT_DOWNLOADS: &str = "/inference/device/transfers/reject_inference_downloads";
pub const PAGE_LIMIT: &str = "/inference/cache/maximum_device_pages";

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
            pub fn initialize_decoding(store: &mut Store) -> Result<()> {
                let _guard = store.lock("inference")?;
                ensure!(store.contains("/model/published")?, "model has not been published");
                let defaults = Self::default();
                $(if $path.starts_with("/inference/decoding/") && !store.contains($path)? {
                    defaults.$field.publish(store, $path)?;
                })+
                Ok(())
            }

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
                if path == DRAFT_LIMITS {
                    let limits = input.split(',').map(str::parse::<u8>).collect::<Result<Vec<_>,_>>()?;
                    ensure!(limits.len() == BATCH_LIMIT && limits.iter().all(|&limit| usize::from(limit) <= PROPOSAL_LIMIT), "expected 32 draft limits in 0..=8");
                    self.store.allocate_typed(path, BATCH_LIMIT, "[32]uint8")?.copy_from_slice(&limits);
                    return Ok(());
                }
                if path == REJECT_DOWNLOADS {
                    return input.parse::<bool>()?.publish(&mut self.store, path);
                }
                if path == PAGE_LIMIT {
                    if input == "auto" {
                        return self.store.invalidate(PAGE_LIMIT);
                    }
                    let limit = input.parse::<usize>()?;
                    ensure!(limit > 0, "expected a positive device page limit");
                    return limit.publish(&mut self.store, PAGE_LIMIT);
                }
                if path == "/inference/decoding/grammar" {
                    super::grammar::validate(input)?;
                }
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

pub(crate) struct CacheBudget {
    layout: Layout,
    granularity: usize,
    bytes: usize,
}

impl CacheBudget {
    pub(crate) fn reservation(&self, capacity: usize) -> Result<usize> {
        let bytes = self.layout.cache_bytes(capacity, self.granularity);
        ensure!(bytes <= self.bytes, "request exceeds device page budget");
        Ok(bytes)
    }

    pub(crate) fn can_admit(&self, active: impl Iterator<Item = usize>, request: usize) -> bool {
        active.sum::<usize>() <= self.bytes - request
    }

    fn available_bytes() -> Result<usize> {
        Ok(cuda_memory::available_bytes()? * 9 / 10)
    }

    pub(crate) fn can_allocate<'a>(
        &self,
        active: impl Iterator<Item = &'a Session>,
        request: usize,
    ) -> Result<bool> {
        if matches!(self.layout.restoration, Restoration::CommonPrefix) {
            return Ok(true);
        }
        let growth = active
            .map(|session| session.remaining_cache_bytes(self.granularity))
            .sum::<usize>();
        Ok(growth + request <= Self::available_bytes()?)
    }
}

impl InferenceStore {
    pub fn draft_limits(store: &mut Store) -> Result<[u8; BATCH_LIMIT]> {
        let _guard = store.lock("inference")?;
        if store.contains(DRAFT_LIMITS)? {
            return Ok(store.read(DRAFT_LIMITS)?.try_into()?);
        }
        Ok([PROPOSAL_LIMIT as u8; BATCH_LIMIT])
    }

    pub fn reject_downloads(store: &mut Store) -> Result<bool> {
        let _guard = store.lock("inference")?;
        Ok(store.contains(REJECT_DOWNLOADS)?
            && *bytemuck::checked::try_from_bytes::<bool>(store.read(REJECT_DOWNLOADS)?)
                .map_err(|_| anyhow::anyhow!("invalid download policy"))?)
    }

    pub fn page_limit(store: &mut Store) -> Result<Option<usize>> {
        let _guard = store.lock("inference")?;
        store
            .contains(PAGE_LIMIT)?
            .then(|| {
                let binding = usize::bind(store, PAGE_LIMIT)?;
                usize::read(store, &binding)
            })
            .transpose()
    }

    pub(super) fn cache_budget(&mut self, layout: Layout) -> Result<CacheBudget> {
        let identity = cuda_memory::identity(cuda_memory::current_device()?)?;
        let directory = format!("/device/cuda/{identity}/cache");
        let granularity = match layout.restoration {
            Restoration::CommonPrefix => 1,
            Restoration::Checkpoint { .. } | Restoration::Indexed { .. } => {
                let mut granularity = 0;
                cuda_memory::check(unsafe {
                    crate::rwkernel::device_allocation_granularity(&mut granularity)
                })?;
                granularity
            }
        };
        let bytes = layout.page_bytes(granularity);
        let available = CacheBudget::available_bytes()? / bytes;
        let limit = Self::page_limit(&mut self.store)?
            .unwrap_or(available)
            .min(available);
        let _guard = self.store.lock("inference")?;
        ensure!(limit > 0, "insufficient device memory for a cache page");
        bytes.publish(&mut self.store, &format!("{directory}/page_bytes"))?;
        limit.publish(&mut self.store, &format!("{directory}/maximum_pages"))?;
        Ok(CacheBudget {
            layout,
            granularity,
            bytes: bytes * limit,
        })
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
    min_p: f64 = 0.0 => "/inference/decoding/min_p",
    presence_penalty: f32 = 0.0 => "/inference/decoding/presence_penalty",
    frequency_penalty: f32 = 0.0 => "/inference/decoding/frequency_penalty",
    grammar: String = String::new() => "/inference/decoding/grammar",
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

    pub(crate) fn greedy(&self) -> bool {
        self.temperature == 0.0
            && self.repetition_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.grammar.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=BATCH_LIMIT).contains(&self.maximum_requests)
                && self.maximum_batch_tokens >= self.maximum_requests
                && (1..=32).contains(&self.prefill_chunk)
                && self.speculative_tokens <= PROPOSAL_LIMIT
                && self.matching_tokens > 0,
            "invalid batch or speculation limits"
        );
        ensure!(
            self.temperature.is_finite()
                && self.temperature >= 0.0
                && self.top_k > 0
                && self.top_p > 0.0
                && self.top_p <= 1.0
                && (0.0..=1.0).contains(&self.min_p)
                && (-2.0..=2.0).contains(&self.presence_penalty)
                && (-2.0..=2.0).contains(&self.frequency_penalty)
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
    fn dense_admission_keeps_the_last_sample_out_of_cache() -> Result<()> {
        let layout = Layout {
            layers: 1,
            stride: 128,
            restoration: Restoration::CommonPrefix,
        };
        let page = 128 * 128 * size_of::<f32>();
        let budget = CacheBudget {
            layout,
            granularity: 1,
            bytes: 2 * page,
        };
        assert_eq!(budget.reservation(129)?, page);
        assert_eq!(budget.reservation(130)?, 2 * page);
        assert!(budget.reservation(258).is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_reserves_window_and_paired_rows_until_release() -> Result<()> {
        let layout = Layout {
            layers: 44,
            stride: 512,
            restoration: Restoration::Checkpoint {
                resident_rows: 512,
                paired_width: 3072,
            },
        };
        let granularity = 2 * 1024 * 1024;
        let page = 6 * granularity + size_of::<u64>();
        let paired = 3072 * size_of::<f32>();
        let budget = CacheBudget {
            layout,
            granularity,
            bytes: 4 * page + 64 * paired,
        };
        let small = budget.reservation(3)?;
        let large = budget.reservation(512)?;
        assert_eq!(small, page + 4 * paired);
        assert_eq!(budget.reservation(129)?, 2 * page + 64 * paired);
        assert_eq!(large, budget.bytes);
        assert_eq!(budget.reservation(1024)?, large);
        assert!(!budget.can_admit([small].into_iter(), large));
        assert!(budget.can_admit(std::iter::empty(), large));
        Ok(())
    }

    #[test]
    fn indexed_reservation_rounds_each_mapping_separately() -> Result<()> {
        let granularity = 2 * 1024 * 1024;
        let metadata = 64 * 3072 * size_of::<f32>() + 260 * size_of::<u64>();
        let window = 10 * granularity;
        let limit = 80 * 34 * granularity + window + metadata;
        let budget = CacheBudget {
            layout: Layout::DEEPSEEK_INDEXED,
            granularity,
            bytes: limit,
        };
        assert_eq!(
            budget.reservation(129)?,
            8 * granularity + window + metadata
        );
        assert_eq!(
            budget.reservation(32769)? - budget.reservation(32768)?,
            2 * granularity
        );
        assert_eq!(budget.reservation(1_048_576)?, limit);
        let tighter = CacheBudget {
            bytes: limit - 1,
            ..budget
        };
        assert!(tighter.reservation(1_048_576).is_err());
        Ok(())
    }

    #[test]
    fn draft_limit_table_is_indexed_by_active_requests() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        Configuration::default().write(&mut store)?;
        assert_eq!(InferenceStore::draft_limits(&mut store)?, [8; 32]);
        let mut writer = InferenceStore::open(store)?;
        let values = (1..=32)
            .map(|batch| (32 / batch - 1).min(5).to_string())
            .collect::<Vec<_>>();
        writer.set(DRAFT_LIMITS, &values.join(","))?;
        assert!(writer.set(DRAFT_LIMITS, "5,3").is_err());
        assert!(writer.set(DRAFT_LIMITS, &["9"; 32].join(",")).is_err());
        let limits = InferenceStore::draft_limits(writer.storage())?;
        assert_eq!([limits[0], limits[7], limits[15], limits[31]], [5, 3, 1, 0]);
        Ok(())
    }

    #[test]
    fn decoding_parameters_are_typed_and_initialized_once() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        Configuration::default().write(&mut store)?;
        assert!(Configuration::initialize_decoding(&mut store).is_err());
        store.write("/model/published", &[1])?;
        store.invalidate("/inference/decoding/min_p")?;
        0.75f32.publish(&mut store, "/inference/decoding/temperature")?;
        Configuration::initialize_decoding(&mut store)?;
        let mut writer = InferenceStore::open(store)?;
        assert_eq!(writer.load()?.temperature, 0.75);
        for (key, value) in [
            ("min_p", "1.1"),
            ("presence_penalty", "-2.1"),
            ("frequency_penalty", "NaN"),
            ("grammar", "["),
        ] {
            assert!(
                writer
                    .set(&format!("/inference/decoding/{key}"), value)
                    .is_err()
            );
        }
        writer.set("/inference/decoding/min_p", "0.25")?;
        writer.set("/inference/decoding/grammar", "北京|上海")?;
        Configuration::initialize_decoding(writer.storage())?;
        assert_eq!(
            writer.storage().read("/inference/decoding/min_p")?,
            0.25f64.to_ne_bytes()
        );
        assert_eq!(writer.load()?.grammar, "北京|上海");
        Ok(())
    }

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
