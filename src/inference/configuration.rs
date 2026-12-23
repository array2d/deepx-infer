pub(crate) use crate::storage::session::CacheReservation;
use crate::{
    nn::modules::transformer::Architecture,
    storage::{
        Store, cuda_memory,
        session::{Layout, MAXIMUM_PREFILL, PAGE_ROWS, Restoration, Session},
    },
};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::ptr::NonNull;

// Persisted draft-limit tables have 32 entries. The scheduler can also
// service a wider group of independent requests without draft tokens.
pub(crate) const BATCH_LIMIT: usize = 32;
pub(crate) const ACTIVE_LIMIT: usize = u64::BITS as usize;
pub(super) const PROPOSAL_LIMIT: usize = 8;
pub const DRAFT_LIMITS: &str = "/inference/decoding/draft_limit_by_batch";
pub const REJECT_DOWNLOADS: &str = "/inference/device/transfers/reject_inference_downloads";
pub const PAGE_LIMIT: &str = "/inference/cache/maximum_device_pages";

const MAXIMUM_CONTEXT_TOKENS: &str = "/model/limits/maximum_context_tokens";
const MAXIMUM_OUTPUT_TOKENS: &str = "/model/limits/maximum_output_tokens";

#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Deployment {
    maximum_context_tokens: Option<usize>,
    maximum_output_tokens: Option<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct TokenLimits {
    maximum_context_tokens: usize,
    maximum_output_tokens: usize,
}

impl Deployment {
    pub(crate) fn limits(self, positions: u64) -> Result<TokenLimits> {
        use crate::nn::modules::transformer::deepseek::index;
        let context = self.maximum_context_tokens.unwrap_or(positions.try_into()?);
        ensure!(
            (2..=index::CONTEXT_TOKENS).contains(&context) && (context as u64) <= positions,
            "invalid model context limit"
        );
        let output = index::MAXIMUM_OUTPUT_TOKENS.min(context - 1);
        let maximum_output_tokens = self.maximum_output_tokens.unwrap_or(output);
        ensure!(
            (1..=output).contains(&maximum_output_tokens),
            "invalid model output limit"
        );
        Ok(TokenLimits {
            maximum_context_tokens: context,
            maximum_output_tokens,
        })
    }
}

impl TokenLimits {
    pub(crate) fn publish(self, store: &mut Store) -> Result<()> {
        store.put(MAXIMUM_CONTEXT_TOKENS, self.maximum_context_tokens)?;
        store.put(MAXIMUM_OUTPUT_TOKENS, self.maximum_output_tokens)
    }

    fn load(store: &mut Store) -> Result<Option<Self>> {
        if store.children("/model/limits/")?.is_empty() {
            return Ok(None);
        }
        let limits = Self {
            maximum_context_tokens: store.scalar(MAXIMUM_CONTEXT_TOKENS)?,
            maximum_output_tokens: store.scalar(MAXIMUM_OUTPUT_TOKENS)?,
        };
        Ok(Some(limits))
    }
}

trait Parameter: Sized {
    type Binding;
    fn publish(&self, store: &mut Store, path: &str) -> Result<()>;
    fn bind(store: &mut Store, path: &'static str) -> Result<Self::Binding>;
    fn read(store: &mut Store, binding: &Self::Binding) -> Result<Self>;
    fn update(&self, store: &mut Store, binding: &mut Self::Binding) -> Result<()>;
}

impl<T: crate::storage::Scalar> Parameter for T {
    type Binding = NonNull<[u8]>;

    fn publish(&self, store: &mut Store, path: &str) -> Result<()> {
        store.put(path, *self)
    }

    fn bind(store: &mut Store, path: &'static str) -> Result<Self::Binding> {
        ensure!(
            store.langtype(path)? == T::KIND,
            "invalid parameter type at {path}"
        );
        store.bind_body(path)
    }

    fn read(_: &mut Store, binding: &Self::Binding) -> Result<Self> {
        bytemuck::checked::try_from_bytes::<Self>(unsafe { binding.as_ref() })
            .copied()
            .map_err(|error| anyhow::anyhow!("invalid parameter: {error:?}"))
    }

    fn update(&self, _: &mut Store, binding: &mut Self::Binding) -> Result<()> {
        unsafe { binding.as_mut() }.copy_from_slice(bytemuck::bytes_of(self));
        Ok(())
    }
}

impl Parameter for String {
    type Binding = &'static str;

    fn publish(&self, store: &mut Store, path: &str) -> Result<()> {
        store.put_text(path, self)
    }

    fn bind(_: &mut Store, path: &'static str) -> Result<Self::Binding> {
        Ok(path)
    }

    fn read(store: &mut Store, path: &Self::Binding) -> Result<Self> {
        Ok(store.text(path)?.to_owned())
    }

    fn update(&self, store: &mut Store, path: &mut Self::Binding) -> Result<()> {
        self.publish(store, path)
    }
}

macro_rules! parameters {
    (overrides { $($option:ident: $scalar:ty = $initial:expr => $key:literal),+ $(,)? }
     $($field:ident: $kind:ty = $default:expr => $path:literal),+ $(,)?) => {
        #[derive(Clone, Serialize)]
        pub struct Configuration {
            $(#[serde(rename = $key)] pub $option: $scalar,)+
            $(#[serde(rename = $path)] pub $field: $kind,)+
        }

        impl Default for Configuration {
            fn default() -> Self {
                Self { $($option: $initial,)+ $($field: $default,)+ }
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
                $(self.$option.publish(store, $key)?;)+
                $(self.$field.publish(store,$path)?;)+
                Ok(())
            }
        }

        pub struct InferenceStore {
            $($option: Option<<$scalar as Parameter>::Binding>,)+
            $( $field: <$kind as Parameter>::Binding, )+
            limits: Option<TokenLimits>,
            store: Store,
        }

        impl InferenceStore {
            pub fn open(mut store: Store) -> Result<Self> {
                let _guard = store.lock("inference")?;
                Ok(Self {
                    $($option: store.contains($key)?.then(|| <$scalar>::bind(&mut store, $key)).transpose()?,)+
                    $($field: <$kind>::bind(&mut store, $path)?,)+
                    limits: TokenLimits::load(&mut store)?, store
                })
            }

            pub(super) fn storage(&mut self) -> &mut Store {
                &mut self.store
            }

            fn snapshot(&mut self) -> Result<Configuration> {
                Ok(Configuration {
                    $($option: self.$option.as_ref().map(|binding| <$scalar>::read(&mut self.store, binding)).transpose()?.unwrap_or($initial),)+
                    $($field: <$kind>::read(&mut self.store, &self.$field)?,)+
                })
            }

            pub fn load(&mut self) -> Result<Configuration> {
                let _guard = self.store.lock("inference")?;
                let configuration = self.snapshot()?;
                self.validate_limits(&configuration)?;
                Ok(configuration)
            }

            pub fn set(&mut self, path: &str, input: &str) -> Result<()> {
                let _guard = self.store.lock("inference")?;
                let mut next = self.snapshot()?;
                if path == DRAFT_LIMITS {
                    let limits = input.split(',').map(str::parse::<u8>).collect::<Result<Vec<_>,_>>()?;
                    ensure!(limits.len() == BATCH_LIMIT && limits.iter().all(|&limit| usize::from(limit) <= PROPOSAL_LIMIT), "expected 32 draft limits in 0..=8");
                    self.store.put_slice(path, &limits)?;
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
                    $($key => {
                        next.$option = input.parse::<$scalar>()?;
                        self.validate_limits(&next)?;
                        match self.$option.as_mut() {
                            Some(binding) => next.$option.update(&mut self.store, binding),
                            None => {
                                next.$option.publish(&mut self.store, $key)?;
                                self.$option = Some(<$scalar>::bind(&mut self.store, $key)?);
                                Ok(())
                            }
                        }
                    },)+
                    $($path => {
                        next.$field = input.parse::<$kind>()?;
                        self.validate_limits(&next)?;
                        next.$field.update(&mut self.store, &mut self.$field)
                    },)+
                    _ => bail!("unknown inference parameter {path}"),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillPlan {
    pub(super) maximum_tokens: usize,
    pub(super) rows: usize,
    pub(super) group_requests: usize,
}

impl PrefillPlan {
    const TOTAL: &str = "/inference/batch/maximum_tokens";
    const ROWS: &str = "/inference/batch/prefill_rows";
    const GROUP: &str = "/inference/batch/prefill_group_requests";

    fn new(maximum_tokens: usize, rows: usize, group_requests: usize) -> Result<Self> {
        ensure!(
            maximum_tokens >= BATCH_LIMIT
                && (1..=maximum_tokens).contains(&rows)
                && (1..=ACTIVE_LIMIT.min(maximum_tokens)).contains(&group_requests),
            "invalid prefill plan"
        );
        Ok(Self {
            maximum_tokens,
            rows,
            group_requests,
        })
    }

    pub fn configure(
        store: &mut Store,
        maximum_tokens: usize,
        rows: usize,
        group_requests: usize,
    ) -> Result<()> {
        let _guard = store.lock("inference")?;
        ensure!(
            !store.contains("/model/published")?
                && !store.contains("/inference/batch/maximum_requests")?,
            "prefill plan requires isolated storage"
        );
        Self::new(maximum_tokens, rows, group_requests)?;
        store.put(Self::TOTAL, maximum_tokens)?;
        store.put(Self::ROWS, rows)?;
        store.put(Self::GROUP, group_requests)
    }

    pub(super) fn load(model: &Store) -> Result<Option<Self>> {
        let Some(mut store) = model.private_plan()? else {
            return Ok(None);
        };
        let _guard = store.lock("inference")?;
        if !store.contains(Self::GROUP)? {
            return Ok(None);
        }
        let plan = Self::new(
            store.scalar(Self::TOTAL)?,
            store.scalar(Self::ROWS)?,
            store.scalar(Self::GROUP)?,
        )?;
        eprintln!(
            "strategy batch/maximum_tokens={} batch/prefill_rows={} batch/prefill_group_requests={}",
            plan.maximum_tokens, plan.rows, plan.group_requests
        );
        Ok(Some(plan))
    }

    pub fn snapshot(store: &mut Store, result: &mut serde_json::Value) -> Result<()> {
        let _guard = store.lock("inference")?;
        if store.contains(Self::GROUP)? {
            for key in [Self::TOTAL, Self::ROWS, Self::GROUP] {
                result[key] = store.scalar::<usize>(key)?.into();
            }
        }
        Ok(())
    }
}

pub(crate) struct CacheBudget {
    layout: Layout,
    granularity: usize,
    bytes: CacheReservation,
}

impl CacheBudget {
    pub(crate) fn for_submission(
        &self,
        rows: usize,
        capacity: usize,
        temporary: bool,
        occupied: impl IntoIterator<Item = usize>,
    ) -> Result<(usize, CacheReservation, Layout)> {
        let mut layout = self.layout.with_prefill(rows)?;
        if temporary {
            layout = layout.for_temporary_request(capacity);
        }
        Self { layout, ..*self }.reservation(capacity, occupied)
    }

    fn reservation(
        &self,
        capacity: usize,
        occupied: impl IntoIterator<Item = usize>,
    ) -> Result<(usize, CacheReservation, Layout)> {
        let mut counts = [0; 8];
        for rank in occupied {
            counts[rank] += 1;
        }
        (0..self.bytes.len())
            .filter(|&rank| self.bytes[rank] > 0)
            .map(|rank| {
                let layout = self.layout.for_request(rank);
                (rank, layout.cache_bytes(capacity, self.granularity), layout)
            })
            .filter(|(_, bytes, _)| self.fits(*bytes))
            .min_by_key(|&(rank, ..)| counts[rank])
            .context("request exceeds device page budget")
    }

    pub(crate) fn fits(&self, request: CacheReservation) -> bool {
        request
            .into_iter()
            .zip(self.bytes)
            .all(|(bytes, limit)| bytes <= limit)
    }

    pub(crate) fn reserve(&mut self, request: CacheReservation) {
        for (free, bytes) in self.bytes.iter_mut().zip(request) {
            *free -= bytes;
        }
    }

    fn available_bytes() -> Result<usize> {
        Ok(cuda_memory::available_bytes()? * 9 / 10)
    }

    pub(crate) fn admission<'a>(
        &self,
        active: impl Iterator<Item = (&'a Session, CacheReservation)>,
    ) -> Result<Self> {
        let mut remaining = Self { ..*self };
        let mut growth = CacheReservation::default();
        for (session, reservation) in active {
            remaining.reserve(reservation);
            for (total, bytes) in growth
                .iter_mut()
                .zip(session.remaining_cache_bytes(self.granularity))
            {
                *total += bytes;
            }
        }
        if !matches!(self.layout.restoration, Restoration::CommonPrefix) {
            for ((free, pending), &device) in remaining
                .bytes
                .iter_mut()
                .zip(growth)
                .zip(self.layout.cache_devices()?.ranks())
            {
                let available = cuda_memory::on_device(device, Self::available_bytes)?;
                *free = (*free).min(available.saturating_sub(pending));
            }
        }
        Ok(remaining)
    }
}

impl InferenceStore {
    #[cfg(test)]
    pub(super) fn flash_benchmark(&mut self, context: usize) -> Result<Configuration> {
        match self.reasoning_effort {
            Some(_) => self.load(),
            None => crate::modelloader::benchmark_defaults(context),
        }
    }

    pub fn settings(&mut self) -> Result<serde_json::Value> {
        let mut settings = serde_json::to_value(self.load()?)?;
        if let Some(limits) = self.limits {
            settings[MAXIMUM_CONTEXT_TOKENS] = limits.maximum_context_tokens.into();
            settings[MAXIMUM_OUTPUT_TOKENS] = limits.maximum_output_tokens.into();
        }
        Ok(settings)
    }

    fn validate_limits(&self, configuration: &Configuration) -> Result<()> {
        configuration.validate()?;
        // Wide batches require a private indexed prefill plan. Keep the
        // published service limits and draft table compatible with old readers.
        ensure!(
            configuration.maximum_requests <= BATCH_LIMIT,
            "wide batches require an isolated plan"
        );
        ensure!(
            self.limits.is_some() || configuration.prefill_chunk <= PAGE_ROWS,
            "prefill exceeds page"
        );
        if let Some(limits) = self.limits {
            ensure!(
                configuration.maximum_context_tokens <= limits.maximum_context_tokens
                    && configuration.maximum_new_tokens <= limits.maximum_output_tokens,
                "generation exceeds published model limits"
            );
        }
        Ok(())
    }

    pub(super) fn request_capacity(
        &self,
        input: usize,
        output: usize,
        context: usize,
    ) -> Result<usize> {
        let context = if let Some(limits) = self.limits {
            ensure!(
                output <= limits.maximum_output_tokens,
                "requested tokens exceed model output limit"
            );
            context.min(limits.maximum_context_tokens)
        } else {
            context
        };
        let total = input
            .checked_add(output)
            .ok_or_else(|| anyhow::anyhow!("context overflow"))?;
        ensure!(
            input > 0 && output > 0 && total <= context,
            "invalid prompt or context length"
        );
        Ok(total)
    }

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
        let maximum = Self::page_limit(&mut self.store)?.unwrap_or(usize::MAX);
        let mut bytes = CacheReservation::default();
        let mut granularity = 0;
        let _guard = self.store.lock("inference")?;
        for (&device, budget) in layout.cache_devices()?.ranks().iter().zip(&mut bytes) {
            let (unit, available) = cuda_memory::on_device(device, || {
                let mut unit = 1;
                if !matches!(layout.restoration, Restoration::CommonPrefix) {
                    cuda_memory::check(unsafe {
                        crate::rwkernel::device_allocation_granularity(&mut unit)
                    })?;
                }
                Ok((unit, CacheBudget::available_bytes()?))
            })?;
            ensure!(
                granularity == 0 || granularity == unit,
                "mixed cache allocation granularity"
            );
            granularity = unit;
            let page = layout.page_bytes(unit);
            let limit = maximum.min(available / page);
            ensure!(limit > 0, "insufficient cache memory on GPU {device}");
            let directory = format!("/device/cuda/{}/cache", cuda_memory::identity(device)?);
            page.publish(&mut self.store, &format!("{directory}/page_bytes"))?;
            limit.publish(&mut self.store, &format!("{directory}/maximum_pages"))?;
            *budget = page * limit;
        }
        Ok(CacheBudget {
            layout,
            granularity,
            bytes,
        })
    }
}

parameters! {
    overrides {
        prefill_rows: usize = 32 => "/inference/batch/prefill_rows",
        decode_rows: usize = usize::MAX => "/inference/batch/decode_rows",
        reasoning_effort: u8 = 0 => "/inference/chat/reasoning_effort",
        enumeration: bool = false => "/inference/decoding/use_enumeration_plan",
    }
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
                let limits = TokenLimits::load(store)?
                    .ok_or_else(|| anyhow::anyhow!("missing DeepSeek limits"))?;
                configuration = crate::modelloader::deepseek_defaults();
                configuration.maximum_context_tokens = limits.maximum_context_tokens;
                configuration.maximum_request_bytes += 8 * limits.maximum_context_tokens as u64;
                configuration.maximum_new_tokens = configuration
                    .maximum_new_tokens
                    .min(limits.maximum_output_tokens);
            }
            Architecture::DenseQwen(parameters) => {
                if parameters.flash_attention() {
                    configuration.maximum_batch_tokens = PAGE_ROWS;
                    configuration.prefill_rows = PAGE_ROWS;
                    configuration.prefill_chunk = PAGE_ROWS;
                }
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

    pub(crate) fn flash_sampling(&self) -> bool {
        self.reasoning_effort == crate::modelloader::HIGH_EFFORT
            && self.temperature == 1.0
            && self.top_p == 1.0
            && self.top_k == usize::MAX
            && self.min_p == 0.0
            && self.unconstrained()
    }

    pub(crate) fn greedy(&self) -> bool {
        self.temperature == 0.0 && self.unconstrained()
    }

    fn unconstrained(&self) -> bool {
        self.repetition_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.grammar.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=ACTIVE_LIMIT).contains(&self.maximum_requests)
                && (self.maximum_requests <= BATCH_LIMIT
                    || (self.speculative_tokens == 0 && !self.reuse_prompt))
                && self.maximum_batch_tokens >= self.maximum_requests
                && self.prefill_rows > 0
                && self.decode_rows >= self.maximum_requests
                && (1..=MAXIMUM_PREFILL).contains(&self.prefill_chunk)
                && self.speculative_tokens <= PROPOSAL_LIMIT
                && self.matching_tokens > 0,
            "invalid batch or speculation limits"
        );
        ensure!(
            self.reasoning_effort <= 100
                && self.temperature.is_finite()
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
    fn wide_plans_require_capacity_and_independent_sampling() -> Result<()> {
        assert!(PrefillPlan::new(63, 63, 64).is_err());
        assert!(PrefillPlan::new(8192, 8192, 65).is_err());
        assert_eq!(PrefillPlan::new(8192, 8192, 64)?.group_requests, 64);
        let mut config = Configuration {
            maximum_requests: 64,
            maximum_batch_tokens: 64,
            decode_rows: 64,
            reuse_prompt: false,
            ..Configuration::default()
        };
        config.validate()?;
        config.speculative_tokens = 1;
        assert!(config.validate().is_err());
        config.speculative_tokens = 0;
        config.reuse_prompt = true;
        assert!(config.validate().is_err());
        config.reuse_prompt = false;
        config.decode_rows = 63;
        assert!(config.validate().is_err());
        Ok(())
    }

    #[test]
    fn prefill_plan_is_typed_isolated_and_bound_at_load() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut model = Store::isolated_benchmark(directory.path())?;
        Configuration::default().write(&mut model)?;
        assert!(PrefillPlan::configure(&mut model, 2048, 2048, 4).is_err());
        let mut plan = model.private_plan()?.unwrap();
        assert_eq!(PrefillPlan::load(&model)?, None);
        for (total, rows, group) in [
            (31, 31, 1),
            (32, 33, 1),
            (32, 0, 1),
            (32, 32, 0),
            (32, 32, 33),
        ] {
            assert!(PrefillPlan::configure(&mut plan, total, rows, group).is_err());
        }
        PrefillPlan::configure(&mut plan, 2048, 2048, 4)?;
        let loaded = PrefillPlan::load(&model)?.unwrap();
        for key in [PrefillPlan::TOTAL, PrefillPlan::ROWS, PrefillPlan::GROUP] {
            assert_eq!(plan.langtype(key)?, "uint64");
        }
        PrefillPlan::configure(&mut plan, 4096, 3072, 8)?;
        assert_eq!(
            (loaded.maximum_tokens, loaded.rows, loaded.group_requests),
            (2048, 2048, 4)
        );
        assert_eq!(PrefillPlan::load(&model)?.unwrap().rows, 3072);
        assert_eq!(model.scalar::<usize>(PrefillPlan::TOTAL)?, 32);
        assert!(!model.contains(PrefillPlan::GROUP)?);
        Ok(())
    }

    #[test]
    fn rendered_input_and_output_share_the_published_context() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let limits = |maximum_context_tokens, maximum_output_tokens| {
            Deployment {
                maximum_context_tokens: Some(maximum_context_tokens),
                maximum_output_tokens,
            }
            .limits(1_048_576)
        };
        Deployment::default()
            .limits(1_048_576)?
            .publish(&mut store)?;
        Configuration::publish(&mut store, &Architecture::DeepSeekV41)?;
        drop(store);
        let mut reader = InferenceStore::open(Store::open(directory.path())?)?;
        let settings = reader.settings()?;
        assert_eq!(settings[MAXIMUM_CONTEXT_TOKENS], 1_048_576);
        assert_eq!(settings[MAXIMUM_OUTPUT_TOKENS], 393_216);
        let configuration = reader.load()?;
        let context = configuration.maximum_context_tokens;
        assert_eq!(context, 1_048_576);
        assert_eq!(configuration.maximum_new_tokens, 65_536);
        assert_eq!(configuration.maximum_batch_tokens, 2 * PAGE_ROWS);
        assert_eq!(configuration.prefill_chunk, PAGE_ROWS);
        assert_eq!(configuration.prefill_rows, 2 * PAGE_ROWS);
        reader.set(
            "/inference/batch/prefill_tokens",
            &MAXIMUM_PREFILL.to_string(),
        )?;
        assert_eq!(reader.load()?.prefill_chunk, MAXIMUM_PREFILL);
        assert!(
            reader
                .set(
                    "/inference/batch/prefill_tokens",
                    &(MAXIMUM_PREFILL + 1).to_string()
                )
                .is_err()
        );
        reader.set("/inference/batch/prefill_tokens", "128")?;
        assert_eq!(configuration.decode_rows, 32);
        assert_eq!(reader.flash_benchmark(context)?.maximum_new_tokens, 65_536);
        reader.set("/inference/chat/reasoning_effort", "50")?;
        assert_eq!(reader.flash_benchmark(context)?.reasoning_effort, 50);
        reader.set("/inference/chat/reasoning_effort", "75")?;
        assert!(configuration.flash_sampling());
        assert!(!configuration.greedy());
        assert_eq!(settings["/inference/chat/reasoning_effort"], 75);
        assert_eq!(settings["/inference/decoding/top_p"], 1.0);
        assert_eq!(settings["/inference/decoding/temperature"], 1.0);
        assert!(
            reader
                .set("/inference/chat/reasoning_effort", "101")
                .is_err()
        );
        for (input, output) in [(655_360, 393_216), (1_000_000, 48_576), (1_048_575, 1)] {
            assert_eq!(reader.request_capacity(input, output, context)?, context);
            assert!(reader.request_capacity(input + 1, output, context).is_err());
            assert!(reader.request_capacity(input, output, context - 1).is_err());
        }
        assert!(
            reader
                .request_capacity(1_000_000, 393_216, usize::MAX)
                .is_err()
        );
        assert!(reader.request_capacity(1, 393_217, context).is_err());
        assert!(reader.request_capacity(usize::MAX, 1, context).is_err());
        assert!(reader.set(MAXIMUM_CONTEXT_TOKENS, "1").is_err());
        assert!(
            reader
                .set("/inference/generation/maximum_new_tokens", "393217")
                .is_err()
        );
        assert!(
            reader
                .set("/inference/generation/maximum_context_tokens", "1048577")
                .is_err()
        );
        assert_eq!(limits(512, None)?.maximum_output_tokens, 511);
        assert_eq!(limits(8192, Some(256))?.maximum_output_tokens, 256);
        for (context, output) in [
            (0, 1),
            (1, 1),
            (512, 0),
            (512, 512),
            (1_048_577, 1),
            (1_048_576, 393_217),
        ] {
            assert!(limits(context, Some(output)).is_err());
        }
        Ok(())
    }

    #[test]
    fn resident_benchmark_publishes_defaults_only_in_isolated_storage() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        Configuration::default().write(&mut store)?;
        store.invalidate("/inference/chat/reasoning_effort")?;
        let mut reader = InferenceStore::open(store)?;
        assert!(reader.flash_benchmark(512)?.flash_sampling());
        assert_eq!(reader.flash_benchmark(512)?.maximum_new_tokens, 511);
        assert!(reader.load()?.greedy());
        assert!(
            !reader
                .storage()
                .contains("/inference/chat/reasoning_effort")?
        );
        Ok(())
    }

    #[test]
    fn dense_admission_keeps_the_last_sample_out_of_cache() -> Result<()> {
        let layout = Layout {
            layers: 1,
            stride: 128,
            element: crate::storage::session::CacheElement::Float32E8M23,
            restoration: Restoration::CommonPrefix,
        };
        let page = 128 * 128 * size_of::<f32>();
        let budget = CacheBudget {
            layout,
            granularity: 1,
            bytes: [2 * page; 8],
        };
        assert_eq!(budget.reservation(129, [])?.1[0], page);
        assert_eq!(budget.reservation(130, [])?.1[0], 2 * page);
        assert!(budget.reservation(258, []).is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_reserves_window_and_paired_rows_until_release() -> Result<()> {
        let layout = Layout {
            layers: 44,
            stride: 512,
            element: crate::storage::session::CacheElement::Float32E8M23,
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
            bytes: [4 * page + 130 * paired; 8],
        };
        let small = budget.reservation(3, [])?.1;
        let large = budget.reservation(512, [])?.1;
        assert_eq!(small[0], page + 4 * paired);
        assert_eq!(budget.reservation(129, [])?.1[0], 2 * page + 130 * paired);
        assert_eq!(large[0], budget.bytes[0]);
        assert_eq!(budget.reservation(1024, [])?.1, large);
        assert!(budget.fits(large));
        let mut remaining = budget;
        remaining.reserve(small);
        assert!(!remaining.fits(large));
        Ok(())
    }

    #[test]
    fn indexed_reservation_rounds_each_mapping_separately() -> Result<()> {
        use crate::nn::modules::transformer::deepseek::index::{CONTEXT_TOKENS, TABLE_SIZE};
        let granularity = 2 * 1024 * 1024;
        let metadata = 130 * 3072 * size_of::<f32>() + TABLE_SIZE * size_of::<u64>();
        let window = 2 * 3 * granularity;
        let limit = 80 * 18 * granularity + window + metadata;
        let budget = CacheBudget {
            layout: Layout::DEEPSEEK_INDEXED,
            granularity,
            bytes: [limit; 8],
        };
        assert_eq!(
            budget.reservation(129, [])?.1[0],
            8 * granularity + window + metadata
        );
        assert_eq!(
            budget.reservation(32769, [])?.1[0] - budget.reservation(32768, [])?.1[0],
            2 * granularity
        );
        assert_eq!(
            budget.reservation(655_360, [])?.1[0],
            50 * 18 * granularity + window + metadata
        );
        assert_eq!(budget.reservation(CONTEXT_TOKENS, [])?.1[0], limit);
        let larger = CacheBudget {
            bytes: [usize::MAX; 8],
            ..budget
        };
        assert_eq!(
            larger.for_submission(512, CONTEXT_TOKENS, false, [])?.1[0] - limit,
            6 * 3 * granularity + 384 * 3072 * size_of::<f32>()
        );
        let tighter = CacheBudget {
            bytes: [limit - 1; 8],
            ..budget
        };
        assert!(tighter.reservation(CONTEXT_TOKENS, []).is_err());
        Ok(())
    }

    #[test]
    fn temporary_history_reserves_the_same_layout_it_executes() -> Result<()> {
        let mut devices = crate::storage::session::CacheDevices::new(&[7, 1, 3, 4, 0, 5, 6, 2]);
        devices.history_owner_minimum = 128;
        devices.request_history_minimum = 32768;
        let granularity = 2 << 20;
        let mut budget = CacheBudget {
            layout: Layout::indexed_on(devices),
            granularity,
            bytes: [usize::MAX; 8],
        };
        for capacity in [32767, 32768, 65537, 131172, 1048576] {
            let (rank, shared, _) = budget.for_submission(1024, capacity, false, 0..3)?;
            let (local, bytes, layout) = budget.for_submission(1024, capacity, true, 0..3)?;
            assert_eq!((rank, local), (3, 3));
            assert_eq!(layout.cache_bytes(capacity, granularity), bytes);
            assert_eq!(bytes.iter().sum::<usize>(), shared.iter().sum::<usize>());
            assert_eq!(bytes == shared, capacity < 32768);
            if capacity >= 32768 {
                budget.bytes[3] = bytes[3] - 1;
                assert_eq!(budget.for_submission(1024, capacity, true, 0..3)?.0, 4);
                budget.bytes[3] = usize::MAX;
            }
        }
        Ok(())
    }

    #[test]
    fn indexed_reservation_requires_room_on_every_device() -> Result<()> {
        use crate::nn::modules::transformer::deepseek::index::CONTEXT_TOKENS;
        let granularity = 2 * 1024 * 1024;
        let layout = Layout::indexed_on(crate::storage::session::CacheDevices::new(&[
            7, 1, 3, 4, 0, 5, 6, 2,
        ]));
        let request = layout.cache_bytes(CONTEXT_TOKENS, granularity);
        let local = Layout::DEEPSEEK_INDEXED.cache_bytes(CONTEXT_TOKENS, granularity);
        assert_eq!(request.iter().sum::<usize>(), local[0]);
        assert!(
            request
                .iter()
                .all(|bytes| *bytes >= 10 * 18 * granularity && *bytes < 11 * 18 * granularity)
        );
        let mut budget = CacheBudget {
            layout,
            granularity,
            bytes: request.map(|bytes| 2 * bytes),
        };
        let mut remaining = CacheBudget { ..budget };
        remaining.reserve(request);
        assert!(remaining.fits(request));
        budget.bytes[6] -= 1;
        let mut remaining = CacheBudget { ..budget };
        remaining.reserve(request);
        assert!(!remaining.fits(request));
        let mut occupied = Vec::new();
        for slot in 0..32 {
            let (rank, bytes, _) = budget.reservation(1016, occupied.iter().copied())?;
            assert_eq!(rank, slot % 8);
            occupied.push(rank);
            let mut expected = layout.cache_bytes(1016, granularity);
            let segments = 8 * granularity;
            expected[0] -= segments;
            expected[slot % 8] += segments;
            assert_eq!(bytes, expected);
            assert_eq!(
                layout
                    .for_request(slot)
                    .cache_bytes(CONTEXT_TOKENS, granularity),
                request
            );
        }
        occupied.swap_remove(5);
        assert_eq!(budget.reservation(1016, occupied)?.0, 5);
        let mut limited = budget;
        limited.bytes[3] = 8 * granularity - 1;
        assert_eq!(limited.reservation(1016, 0..3)?.0, 4);
        limited.bytes[0] = 1;
        assert!(limited.reservation(1016, []).is_err());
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
        store.put("/model/published", true)?;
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
        assert!(
            writer
                .set("/inference/batch/prefill_tokens", "129")
                .is_err()
        );
        writer.set("/inference/batch/prefill_tokens", "128")?;
        assert_eq!(writer.load()?.prefill_chunk, 128);
        assert!(writer.set("/inference/batch/prefill_rows", "0").is_err());
        writer.set("/inference/batch/prefill_rows", "12")?;
        assert!(writer.set("/inference/batch/decode_rows", "3").is_err());
        writer.set("/inference/batch/decode_rows", "16")?;
        writer.set("/inference/decoding/use_enumeration_plan", "true")?;
        let plan = reader.load()?;
        assert_eq!(
            (plan.prefill_rows, plan.decode_rows, plan.enumeration),
            (12, 16, true)
        );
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
