mod attention;
pub(crate) use attention::{HEAD, PAIRED_WIDTH};
pub(crate) use projection::SOURCES;
mod computation;
pub mod dspark;
pub mod engram;
pub mod execution;
pub mod experts;
pub(crate) mod index;
mod indexer;
#[cfg(test)]
pub(crate) use {
    attention::cache_attention_input,
    indexer::{IndexSearch, select_index_history},
};
pub mod loader;
mod mixing;
mod parallel;
#[cfg(feature = "prefill-cublas")]
mod prefill;
mod projection;
pub mod structure;
pub(super) mod text;
mod vocabulary;

use crate::{
    storage::{Store, session::CacheDevices},
    weight::{ScaledEmbedding, Source, Weights},
};
use anyhow::Result;
use half::bf16 as Float16E8M7;
use safetensors::Dtype;
use std::path::Path;

pub const READY: &str = "/model/deepseek/ready";
pub const PLACEMENT: &str = "/inference/device/expert_placement";
pub const SINGLE_WINDOW_REPLAY: &str = "/inference/device/attention/history/single_window_replay";
pub const BOUNDED_REPLAY: &str = "/inference/device/attention/history/bounded_replay";
pub const REPLAY_ROWS: &str = "/execution/graphs/attention/history/replay_rows";
const LAST_SOURCE: usize = SOURCES[SOURCES.len() - 1];
const DECODER_LAYERS: usize = experts::LAYERS - LAST_SOURCE - 1;
const REPLAY_TAIL: usize = DECODER_LAYERS * (index::PAGE_ROWS - 1) + index::PAGE_ROWS + 1;
pub const INDEX_PARALLEL_MINIMUM: &str =
    "/inference/device/attention/indexer/parallel/minimum_batch";
pub const INDEX_PARALLEL_PLAN: &str = "/execution/graphs/attention/indexer/parallel/minimum_batch";
pub const INDEX_MATRIX_MINIMUM: &str =
    "/inference/device/attention/indexer/float16/e8m7/tensor_core/minimum_batch";
pub const REPLICATED_HISTORY_MAXIMUM: &str =
    "/inference/device/attention/history/replicated/maximum_capacity";
pub const REPLICATED_HISTORY_PLAN: &str =
    "/execution/graphs/attention/history/replicated/maximum_capacity";
pub const REQUEST_HISTORY_MINIMUM: &str =
    "/inference/device/attention/history/request_local/minimum_capacity";
pub const REQUEST_HISTORY_PLAN: &str =
    "/execution/graphs/attention/history/request_local/minimum_capacity";
pub const OWNER_HISTORY_MINIMUM: &str = "/inference/device/attention/history/owner/minimum_batch";
pub const OWNER_HISTORY_PLAN: &str = "/execution/graphs/attention/history/owner/minimum_batch";
pub const PRIMARY_HISTORY_MINIMUM: &str =
    "/inference/device/attention/history/primary/minimum_batch";
pub const PRIMARY_HISTORY_PLAN: &str = "/execution/graphs/attention/history/primary/minimum_batch";
pub const HISTORY_MATRIX_MINIMUM: &str =
    "/inference/device/attention/history/float16/e8m7/tensor_core/minimum_batch";
pub const INDEX_MATRIX_PLAN: &str =
    "/execution/graphs/attention/indexer/float16/e8m7/tensor_core/minimum_batch";
pub const HISTORY_MATRIX_PLAN: &str =
    "/execution/graphs/attention/history/float16/e8m7/tensor_core/minimum_batch";
pub const HISTORY_HEADS: &str = "/inference/device/attention/history/heads_per_block_by_batch";
pub const HISTORY_HEADS_PLAN: &str = "/execution/graphs/attention/history/heads_per_block_by_batch";
pub const SHARED_HISTORY_PLAN: &str = "/execution/graphs/attention/history/shared/minimum_batch";
pub const SHARED_HISTORY_MINIMUM: &str = "/inference/device/attention/history/shared/minimum_batch";
pub const REDUCTION_ORDER: &str = "/inference/device/reductions/float32/e8m23/order";

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionOrder {
    Ordered,
    Parallel,
}

pub fn shared_history_minimum(store: &mut Store) -> Result<std::num::NonZeroU32> {
    if !store.contains(SHARED_HISTORY_MINIMUM)? {
        store.put(SHARED_HISTORY_MINIMUM, 4u32)?;
    }
    Ok(store.scalar::<u32>(SHARED_HISTORY_MINIMUM)?.try_into()?)
}

impl ReductionOrder {
    fn name(self) -> &'static str {
        match self {
            Self::Ordered => "ordered",
            Self::Parallel => "parallel",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "ordered" => Ok(Self::Ordered),
            "parallel" => Ok(Self::Parallel),
            _ => anyhow::bail!("invalid reduction order"),
        }
    }
}

pub fn reduction_order(store: &mut Store) -> Result<ReductionOrder> {
    if !store.contains(REDUCTION_ORDER)? {
        store.put_text(REDUCTION_ORDER, ReductionOrder::Ordered.name())?;
    }
    ReductionOrder::parse(store.text(REDUCTION_ORDER)?)
}

pub const PARALLEL_VOCABULARY: &str = "/inference/device/projections/vocabulary/parallel";

fn graph_setting<Setting, Plan>(
    store: &mut Store,
    read: fn(&mut Store) -> Result<Setting>,
    publish: impl FnOnce(&mut Store, Setting) -> Result<Plan>,
) -> Result<Plan> {
    let mut private = store.private_plan()?;
    let value = {
        let _guard = store.lock("inference")?;
        read(store)?
    };
    let plan = private.as_mut().unwrap_or(store);
    let _guard = plan.lock("inference")?;
    publish(plan, value)
}

struct HistoryPlan {
    devices: CacheDevices,
    heads: [u8; 8],
    bounded_replay: bool,
    single_window: bool,
    index_matrix: usize,
    history_matrix: usize,
    primary_minimum: usize,
    minimum: usize,
}

impl HistoryPlan {
    fn replay_start(&self, transient_prompt: Option<usize>) -> usize {
        match transient_prompt {
            Some(tokens) if self.single_window => tokens.saturating_sub(index::PAGE_ROWS),
            Some(tokens) if self.bounded_replay => tokens.saturating_sub(REPLAY_TAIL),
            _ => 0,
        }
    }

    fn window_floor(&self, block: &super::TokenBlock<'_>) -> usize {
        self.replay_start(block.transient_prompt)
            .min(block.session.position())
    }

    fn layers(&self, mut requests: impl Iterator<Item = (Option<usize>, usize)>) -> usize {
        if requests.all(|(prompt, end)| end <= self.replay_start(prompt)) {
            LAST_SOURCE
        } else {
            experts::LAYERS
        }
    }

    // The final 129 rows are retained for sampling and the next window.
    // Moving backwards by one decoder layer adds at most 127 predecessors.
    // Always populate the four compressed sources in full.
    #[cfg(feature = "parallel-residual")]
    fn replay_depth(&self, prompt: Option<usize>, end: usize) -> usize {
        if self.single_window {
            return self.layers([(prompt, end)].into_iter());
        }
        let Some(tokens) = prompt.filter(|_| self.bounded_replay) else {
            return experts::LAYERS;
        };
        // Count backwards from the final prompt token. Saturating the
        // first layer's start at zero would lose the offset for short prompts.
        let needed = (end + REPLAY_TAIL).saturating_sub(tokens);
        if needed == 0 {
            return LAST_SOURCE;
        }
        (LAST_SOURCE + 1 + needed.div_ceil(index::PAGE_ROWS - 1)).min(experts::LAYERS)
    }

    fn matrices(&self, batch: usize) -> (bool, bool) {
        (
            self.index_matrix > 0 && batch >= self.index_matrix,
            self.history_matrix > 0 && batch >= self.history_matrix,
        )
    }

    fn group(&self, batch: usize) -> usize {
        if self.matrices(batch).1 {
            return 8;
        }
        match self.heads.get(batch - 1) {
            Some(&heads) => heads as usize,
            None if batch >= self.minimum => 8,
            None => 1,
        }
    }
}

fn history_heads(values: &[u8]) -> Result<[u8; 8]> {
    anyhow::ensure!(
        values.iter().all(|n| matches!(n, 1 | 2 | 4 | 8)),
        "invalid history head group"
    );
    Ok(values.try_into()?)
}

fn history_plan(store: &mut Store, devices: &[i32]) -> Result<HistoryPlan> {
    graph_setting(store, shared_history_minimum, |plan, minimum| {
        let minimum = minimum.get();
        let heads = if plan.contains(HISTORY_HEADS)? {
            anyhow::ensure!(
                plan.langtype(HISTORY_HEADS)? == "[8]uint8",
                "invalid history plan shape"
            );
            history_heads(plan.read(HISTORY_HEADS)?)?
        } else {
            std::array::from_fn(|i| if i + 1 >= minimum as usize { 8 } else { 1 })
        };
        let automatic = if crate::rwkernel::attention_supports_bfloat16(devices)? {
            128
        } else {
            0
        };
        let mut threshold = |key| -> Result<Option<u32>> {
            plan.contains(key)?.then(|| plan.scalar(key)).transpose()
        };
        let index_parallel = threshold(INDEX_PARALLEL_MINIMUM)?.unwrap_or(0);
        let index_matrix = threshold(INDEX_MATRIX_MINIMUM)?.unwrap_or(automatic);
        let owner_minimum = threshold(OWNER_HISTORY_MINIMUM)?.unwrap_or(0);
        let request_minimum = threshold(REQUEST_HISTORY_MINIMUM)?.unwrap_or(0);
        let replicated = threshold(REPLICATED_HISTORY_MAXIMUM)?.unwrap_or(0);
        anyhow::ensure!(
            replicated == 0 || (devices.len() == 8 && replicated as usize <= index::CONTEXT_TOKENS),
            "replicated attention requires eight devices and a valid capacity"
        );
        anyhow::ensure!(
            request_minimum == 0 || owner_minimum > 0,
            "request-local history requires owner routing"
        );
        let history = threshold(HISTORY_MATRIX_MINIMUM)?;
        let primary_minimum =
            threshold(PRIMARY_HISTORY_MINIMUM)?.unwrap_or(match (history, owner_minimum) {
                (None, 0) => automatic,
                _ => 0,
            });
        let history_matrix = history.unwrap_or(automatic);
        anyhow::ensure!(
            owner_minimum == 0 || (history_matrix > 0 && owner_minimum >= history_matrix),
            "owner routing requires float16/e8m7 history matrices"
        );
        if index_parallel > 0 || index_matrix > 0 || history_matrix > 0 || primary_minimum > 0 {
            crate::rwkernel::prepare_attention_kernels(
                devices,
                index_matrix > 0,
                history_matrix > 0,
            )?;
        }
        let mut placement = CacheDevices::new(devices);
        placement.index_parallel_minimum = index_parallel as usize;
        placement.history_owner_minimum = owner_minimum as usize;
        placement.replicated_history_maximum = replicated as usize;
        placement.request_history_minimum = request_minimum as usize;
        plan.put(INDEX_PARALLEL_PLAN, index_parallel)?;
        plan.put(INDEX_MATRIX_PLAN, index_matrix)?;
        plan.put(REPLICATED_HISTORY_PLAN, replicated)?;
        plan.put(REQUEST_HISTORY_PLAN, request_minimum)?;
        plan.put(OWNER_HISTORY_PLAN, owner_minimum)?;
        plan.put(PRIMARY_HISTORY_PLAN, primary_minimum)?;
        plan.put(HISTORY_MATRIX_PLAN, history_matrix)?;
        plan.put(SHARED_HISTORY_PLAN, minimum)?;
        plan.put_slice(HISTORY_HEADS_PLAN, &heads)?;
        let bounded_replay =
            plan.contains(BOUNDED_REPLAY)? && plan.scalar::<bool>(BOUNDED_REPLAY)?;
        let single_window =
            plan.contains(SINGLE_WINDOW_REPLAY)? && plan.scalar::<bool>(SINGLE_WINDOW_REPLAY)?;
        anyhow::ensure!(
            !single_window || bounded_replay,
            "single-window replay requires bounded replay"
        );
        plan.put(
            REPLAY_ROWS,
            if single_window {
                index::PAGE_ROWS as u32
            } else if bounded_replay {
                REPLAY_TAIL as u32
            } else {
                0
            },
        )?;
        Ok(HistoryPlan {
            devices: placement,
            bounded_replay,
            single_window,
            index_matrix: index_matrix as usize,
            history_matrix: history_matrix as usize,
            primary_minimum: primary_minimum as usize,
            heads,
            minimum: minimum as usize,
        })
    })
}

pub(super) fn parallel_vocabulary(store: &mut Store) -> Result<bool> {
    let mut private = store.private_plan()?;
    let store = private.as_mut().unwrap_or(store);
    let _guard = store.lock("inference")?;
    Ok(store.contains(PARALLEL_VOCABULARY)? && store.scalar::<bool>(PARALLEL_VOCABULARY)?)
}

pub fn configure(store: &mut Store, path: &str, value: &str) -> Result<()> {
    let _guard = store.lock("inference")?;
    match path {
        BOUNDED_REPLAY | SINGLE_WINDOW_REPLAY | PARALLEL_VOCABULARY | experts::RELOCATE => {
            store.put(path, value.parse::<bool>()?)
        }
        experts::REPLICAS
        | experts::INTERVAL
        | experts::ROUTED_MINIMUM
        | experts::ROUTED_WIDE_MINIMUM
        | experts::SHARED_MINIMUM => experts::configure(store, path, value),
        HISTORY_HEADS => {
            let groups = value
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<u8>, _>>()?;
            store.put_slice(path, &history_heads(&groups)?)
        }
        INDEX_PARALLEL_MINIMUM
        | INDEX_MATRIX_MINIMUM
        | REPLICATED_HISTORY_MAXIMUM
        | REQUEST_HISTORY_MINIMUM
        | OWNER_HISTORY_MINIMUM
        | PRIMARY_HISTORY_MINIMUM
        | HISTORY_MATRIX_MINIMUM => store.put(path, value.parse::<u32>()?),
        SHARED_HISTORY_MINIMUM => store.put(path, value.parse::<std::num::NonZeroU32>()?.get()),
        REDUCTION_ORDER => store.put_text(path, ReductionOrder::parse(value)?.name()),
        PLACEMENT => store.put_slice(path, &experts::placement(value.as_bytes())?),
        crate::nn::linear::float8::MINIMUM => crate::nn::linear::float8::configure(store, value),
        _ => anyhow::bail!("unknown DeepSeek setting {path}"),
    }
}

pub const CATALOG: &str = "/model/engram/weights";
const TOKEN_MAP: &str = "/model/engram/token_map";

pub fn publish(store: &mut Store, directory: &Path) -> Result<()> {
    let _guard = crate::catalog::publishing(store)?;
    structure::index_tensors(store, directory, false, |name| {
        name.starts_with("layers.") && name.contains(".engram.")
    })?;
    publish_tables(store, directory)
}

fn publish_tables(store: &mut Store, directory: &Path) -> Result<()> {
    let mapping = engram::token_map(&directory.join("tokenizer.json"))?;
    let mut shards = Vec::new();
    for layer in engram::LAYERS {
        let file = structure::Tensor::read(
            store,
            &format!("/model/deepseek/layers/{layer}/engram/embed/weight"),
        )?
        .shard;
        let mapping = crate::catalog::map(&directory.join(&file))?;
        shards.push((file, mapping));
    }
    let mut source = Source::default();
    for ((layer, rows), (file, shard)) in engram::LAYERS.into_iter().zip(engram::ROWS).zip(&shards)
    {
        for (name, path, shape, dtype) in [
            (
                "embed.weight",
                "embedding/weight",
                [rows, 256],
                Dtype::F8_E4M3,
            ),
            ("embed.scale", "embedding/scale", [rows, 8], Dtype::F8_E8M0),
            (
                "wkv.weight",
                "projection/weight",
                [25600, 6144],
                Dtype::F8_E4M3,
            ),
            ("wkv.scale", "projection/scale", [800, 192], Dtype::F8_E8M0),
            ("q_weight", "gate/query", [4, 5120], Dtype::BF16),
            ("k_weight", "gate/key", [4, 5120], Dtype::BF16),
        ] {
            let key = format!(
                "/model/deepseek/layers/{layer}/engram/{}",
                name.replace('.', "/")
            );
            let tensor = structure::Tensor::read(store, &key)?;
            source.import_matrix(
                tensor.data(file, shard, dtype, &shape)?,
                &format!("layers/{layer}/engram/{path}"),
                shape,
                dtype,
            )?;
        }
    }
    let weights = source.publish(store)?;
    store.put_slice(TOKEN_MAP, &mapping)?;
    weights.publish_catalog(store, CATALOG)
}

pub struct Engram {
    weights: Weights,
    embeddings: Vec<ScaledEmbedding>,
    mapping: Vec<u32>,
    history: engram::History,
}

impl Engram {
    pub fn load(store: &mut Store) -> Result<Self> {
        let _guard = store.lock("catalog")?;
        let weights = Weights::load_catalog(store, CATALOG)?;
        let mapping = store.array::<u32>(TOKEN_MAP)?.to_vec();
        let history = engram::History::new(&mapping);
        let embeddings = engram::LAYERS
            .into_iter()
            .map(|layer| weights.scaled_embedding(&format!("layers/{layer}/engram/embedding")))
            .collect::<Result<_>>()?;
        Ok(Self {
            weights,
            embeddings,
            mapping,
            history,
        })
    }

    pub fn advance(&mut self, token: u32) -> Result<engram::RowNumbers> {
        self.history.advance(&self.mapping, token)
    }

    pub fn lookup(
        &self,
        store: &mut Store,
        layer: usize,
        rows: &[usize; 24],
    ) -> Result<Vec<Float16E8M7>> {
        let index = engram::LAYERS
            .binary_search(&layer)
            .map_err(|_| anyhow::anyhow!("invalid Engram layer {layer}"))?;
        self.embeddings[index].gather(store, rows)
    }
}

#[test]
fn replay_covers_every_decoder_dependency() {
    let mut plan = HistoryPlan {
        devices: CacheDevices::new(&[0]),
        heads: [8; 8],
        minimum: 4,
        bounded_replay: true,
        single_window: false,
        index_matrix: 0,
        history_matrix: 0,
        primary_minimum: 0,
    };
    for prompt in [
        1,
        128,
        129,
        256,
        512,
        1024,
        2048,
        REPLAY_TAIL - 1,
        REPLAY_TAIL,
        REPLAY_TAIL + 1,
        10_000,
        100_000,
        1_000_000,
    ] {
        let start = plan.replay_start(Some(prompt));
        let mut earliest = prompt.saturating_sub(index::PAGE_ROWS + 1);
        for _ in LAST_SOURCE + 1..experts::LAYERS {
            earliest = earliest.saturating_sub(index::PAGE_ROWS - 1);
        }
        assert_eq!(earliest, start);
        #[cfg(feature = "parallel-residual")]
        {
            for end in start.max(1)..=prompt {
                let depth = plan.replay_depth(Some(prompt), end);
                // For every key row inside the dependency interval, its
                // producing layer must be present even on a chunk boundary.
                for layer in LAST_SOURCE + 1..experts::LAYERS {
                    let first_key = prompt.saturating_sub(
                        index::PAGE_ROWS + 1 + (experts::LAYERS - layer) * (index::PAGE_ROWS - 1),
                    );
                    assert_eq!(depth > layer, end > first_key);
                }
                if end > start {
                    assert!(depth > LAST_SOURCE);
                }
            }
            assert_eq!(plan.replay_depth(None, prompt), experts::LAYERS);
        }
        for chunk in [1, 127, 128, 129, 256, 1024, 1920] {
            let skipped = start / chunk * chunk;
            let request = |end| (Some(prompt), end);
            if skipped > 0 {
                assert_eq!(plan.layers([request(skipped)].into_iter()), LAST_SOURCE);
                assert_eq!(
                    plan.layers([request(skipped), (None, 1)].into_iter()),
                    experts::LAYERS
                );
                assert_eq!(
                    plan.layers([request(skipped), request(prompt)].into_iter()),
                    experts::LAYERS
                );
            }
            assert_eq!(
                plan.layers([request(skipped + chunk)].into_iter()),
                experts::LAYERS
            );
            assert!(skipped <= earliest);
        }
    }
    assert_eq!(plan.replay_start(None), 0);
    plan.bounded_replay = false;
    #[cfg(feature = "parallel-residual")]
    assert_eq!(plan.replay_depth(Some(2048), 128), experts::LAYERS);
    assert_eq!(
        plan.layers([(Some(1_000_000), 1024)].into_iter()),
        experts::LAYERS
    );
}

#[test]
fn benchmark_keeps_device_and_graph_plans_private() -> Result<()> {
    use crate::nn::linear::float8;
    let directory = tempfile::tempdir()?;
    let mut model = Store::isolated_benchmark(directory.path())?;
    configure(&mut model, SHARED_HISTORY_MINIMUM, "9")?;
    model.put(SHARED_HISTORY_PLAN, 4u32)?;
    model.put_text("/execution/devices", "resident")?;
    float8::bind(&mut model, &[0], 0)?;
    let default = history_plan(&mut model, &[0])?;
    let supported = crate::rwkernel::KernelPlan::bind("deepseek_v41", 0)?.supports_bfloat16();
    assert_eq!(default.matrices(127), (false, false));
    assert_eq!(default.matrices(128), (supported, supported));
    assert_eq!(default.matrices(1024), (supported, supported));
    assert_eq!(default.group(8), 1);
    assert_eq!(default.group(9), 8);
    let mut plan = model.private_plan()?.unwrap();
    for key in [INDEX_MATRIX_PLAN, HISTORY_MATRIX_PLAN, PRIMARY_HISTORY_PLAN] {
        assert_eq!(plan.scalar::<u32>(key)?, if supported { 128 } else { 0 });
        assert_eq!(plan.langtype(key)?, "uint32");
        assert!(!model.contains(key)?);
    }
    configure(&mut plan, HISTORY_MATRIX_MINIMUM, "0")?;
    let index_only = history_plan(&mut model, &[0])?;
    assert_eq!(index_only.matrices(128), (supported, false));
    assert_eq!(index_only.primary_minimum, 0);
    configure(&mut plan, INDEX_MATRIX_MINIMUM, "0")?;
    assert_eq!(
        history_plan(&mut model, &[0])?.matrices(1024),
        (false, false)
    );
    assert!(configure(&mut plan, HISTORY_HEADS, "2,4").is_err());
    assert!(configure(&mut plan, HISTORY_HEADS, "1,2,3,4,4,8,8,8").is_err());
    assert_eq!(plan.scalar::<u32>(REPLAY_ROWS)?, 0);
    assert_eq!(plan.scalar::<u32>(INDEX_PARALLEL_PLAN)?, 0);
    assert_eq!(plan.scalar::<u32>(PRIMARY_HISTORY_PLAN)?, 0);
    configure(&mut plan, PRIMARY_HISTORY_MINIMUM, "256")?;
    configure(&mut plan, INDEX_PARALLEL_MINIMUM, "128")?;
    configure(&mut plan, BOUNDED_REPLAY, "true")?;
    configure(&mut plan, HISTORY_HEADS, "2,4,4,4,8,8,8,8")?;
    let selected = history_plan(&mut model, &[0])?;
    assert!(selected.bounded_replay);
    assert_eq!(selected.primary_minimum, 256);
    assert_eq!(plan.scalar::<u32>(PRIMARY_HISTORY_PLAN)?, 256);
    assert!(!model.contains(PRIMARY_HISTORY_PLAN)?);
    assert_eq!(selected.devices.index_parallel_minimum, 128);
    assert_eq!(plan.scalar::<u32>(INDEX_PARALLEL_PLAN)?, 128);
    assert!(!model.contains(INDEX_PARALLEL_PLAN)?);
    assert_eq!(plan.scalar::<u32>(REPLAY_ROWS)? as usize, REPLAY_TAIL);
    assert!(!model.contains(BOUNDED_REPLAY)?);
    configure(&mut plan, SINGLE_WINDOW_REPLAY, "true")?;
    let tail = history_plan(&mut model, &[0])?;
    assert_eq!(plan.scalar::<u32>(REPLAY_ROWS)? as usize, index::PAGE_ROWS);
    assert_eq!(tail.replay_start(Some(2048)), 1920);
    assert_eq!(tail.replay_start(None), 0);
    assert_eq!(tail.layers([(Some(2048), 1920)].into_iter()), LAST_SOURCE);
    assert_eq!(
        tail.layers([(Some(2048), 1921)].into_iter()),
        experts::LAYERS
    );
    assert!(!model.contains(SINGLE_WINDOW_REPLAY)?);
    assert_eq!(selected.group(1), 2);
    assert_eq!(selected.group(2), 4);
    assert_eq!(selected.group(16), 8);
    assert_eq!(plan.langtype(HISTORY_HEADS_PLAN)?, "[8]uint8");
    assert_eq!(plan.read(HISTORY_HEADS_PLAN)?, selected.heads);
    assert!(!model.contains(HISTORY_HEADS_PLAN)?);
    assert!(!model.contains(HISTORY_HEADS)?);
    assert_eq!(plan.scalar::<u32>(SHARED_HISTORY_PLAN)?, 9);
    assert_ne!(plan.read("/execution/devices")?, b"resident");
    assert_eq!(model.scalar::<u32>(SHARED_HISTORY_PLAN)?, 4);
    assert_eq!(model.read("/execution/devices")?, b"resident");
    assert!(!model.contains(float8::MINIMUM)?);
    assert_eq!(plan.scalar::<u32>(OWNER_HISTORY_PLAN)?, 0);
    assert_eq!(plan.scalar::<u32>(REPLICATED_HISTORY_PLAN)?, 0);
    assert_eq!(plan.langtype(REPLICATED_HISTORY_PLAN)?, "uint32");
    configure(&mut plan, REPLICATED_HISTORY_MAXIMUM, "131328")?;
    assert!(history_plan(&mut model, &[0]).is_err());
    configure(&mut plan, REPLICATED_HISTORY_MAXIMUM, "0")?;
    assert_eq!(plan.scalar::<u32>(REQUEST_HISTORY_PLAN)?, 0);
    configure(&mut plan, REQUEST_HISTORY_MINIMUM, "32768")?;
    assert!(history_plan(&mut model, &[0]).is_err());
    configure(&mut plan, OWNER_HISTORY_MINIMUM, "128")?;
    assert!(history_plan(&mut model, &[0]).is_err());
    configure(&mut plan, HISTORY_MATRIX_MINIMUM, "256")?;
    assert!(history_plan(&mut model, &[0]).is_err());
    configure(&mut plan, INDEX_MATRIX_MINIMUM, "2")?;
    configure(&mut plan, HISTORY_MATRIX_MINIMUM, "4")?;
    let matrices = history_plan(&mut model, &[0]);
    if supported {
        let matrices = matrices?;
        assert_eq!(matrices.matrices(1), (false, false));
        assert_eq!(matrices.matrices(2), (true, false));
        assert_eq!(matrices.matrices(4), (true, true));
        assert_eq!(matrices.group(4), 8);
        assert_eq!(plan.scalar::<u32>(OWNER_HISTORY_PLAN)?, 128);
        assert_eq!(plan.scalar::<u32>(REQUEST_HISTORY_PLAN)?, 32768);
        assert_eq!(plan.langtype(REQUEST_HISTORY_PLAN)?, "uint32");
        assert_eq!(matrices.devices.request_history_minimum, 32768);
        assert_eq!(plan.scalar::<u32>(PRIMARY_HISTORY_PLAN)?, 256);
        assert_eq!(plan.scalar::<u32>(HISTORY_MATRIX_PLAN)?, 4);
        assert_eq!(plan.scalar::<u32>(INDEX_MATRIX_PLAN)?, 2);
    } else {
        assert!(matrices.is_err());
        assert_eq!(plan.scalar::<u32>(HISTORY_MATRIX_PLAN)?, 0);
    }
    assert!(!model.contains(INDEX_MATRIX_PLAN)?);
    Ok(())
}
