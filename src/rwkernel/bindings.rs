use super::Library;
use crate::{
    nn::modules::activation::Attention,
    storage::cuda_graph::{Handle, KernelChain, Stream},
};
use anyhow::Result;
use std::ffi::c_void;

pub(crate) type Projection =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, Stream) -> i32;
pub(crate) type Precision = [Option<Projection>; 3];

macro_rules! bindings {
    ($($(#[$condition:meta])* fn $name:ident($($argument:ident: $kind:ty),* $(,)?) $(-> $result:ty)?;)*) => {
        pub(super) struct Bindings {
            $($(#[$condition])* $name: unsafe extern "C" fn($($kind),*) $(-> $result)?,)*
        }

        impl Bindings {
            pub(super) fn load(library: &Library) -> Result<Self> {
                Ok(Self {
                    $($(#[$condition])* $name: unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($kind),*) $(-> $result)?>(
                            library.symbol(concat!(stringify!($name), "\0"))?
                        )
                    },)*
                })
            }
        }

        $($(#[$condition])* pub(crate) unsafe extern "C" fn $name($($argument: $kind),*) $(-> $result)? {
            unsafe { (super::active().bindings.$name)($($argument),*) }
        })*
    }
}

bindings! {
    #[cfg(test)]
    fn attend_shared(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        batch: i32,
    ) -> i32;
    fn append_owned_history_attention(
        chain: &mut KernelChain,
        buffers: *const u64,
        history: *const u64,
        positions: *const u64,
        rotations: *const f32,
        samples: *const i32,
        sink: *const f32,
        batch: i32,
        width: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    fn append_packed_history(
        chain: &mut KernelChain,
        query: *const u16,
        history: *const u64,
        sink: *const f32,
        rotations: *const f32,
        positions: *const u64,
        result: *mut u16,
        batch: i32,
        heads: i32,
    ) -> i32;
    fn append_history_attention(
        chain: &mut KernelChain,
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        rotations: *const f32,
        positions: *const u64,
        result: *mut f32,
        batch: i32,
        heads: i32,
        sources: i32,
        heads_per_block: i32,
    ) -> i32;
    fn append_attention_gather(
        chain: &mut KernelChain,
        source: *const f32,
        destinations: *const [u64; 8],
        batch: i32,
        partitions: i32,
        rank: i32,
        width: i32,
    ) -> i32;
    fn append_grouped(
        chain: &mut KernelChain,
        weight: *const u8,
        scale: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        groups: i32,
        batch: i32,
        partitions: i32,
        tensor_core_minimum: i32,
        narrow_tile: i32,
    ) -> i32;
    fn attend_draft(query: *const f32, records: *const u64, output: *mut f32, layer: i32) -> i32;
    fn project_draft_attention(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        rotations: *const f32,
        positions: *const u64,
        result: *mut f32,
        batch: i32,
        projected: i32,
    ) -> i32;
    fn prepare_draft_inputs(
        anchors: *const f32,
        noise: *const f32,
        metadata: *const u64,
        tokens: *mut u32,
        hidden: *mut f32,
        inputs: *mut f32,
        positions: *mut u64,
        requests: i32,
    ) -> i32;
    fn expand_attention_windows(
        requests: *const u64,
        records: *mut u64,
        pairs: *mut u64,
        batch: i32,
    ) -> i32;
    fn store_replay_source(
        records: *const u64,
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        compressed: *const f32,
        batch: i32,
        layer: i32,
        source: i32,
    ) -> i32;
    fn cache_attention_input(
        records: *const u64,
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        compressed: *const f32,
        history: *mut u64,
        selected: *const i32,
        batch: i32,
        layer: i32,
        ratio: i32,
        source: i32,
        write_compressed: i32,
    ) -> i32;
    fn store_replicated_replay_source(
        records: *const u64,
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        compressed: *const f32,
        batch: i32,
        layer: i32,
        source: i32,
    ) -> i32;
    fn cache_replicated_attention_input(
        records: *const u64,
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        compressed: *const f32,
        history: *mut u64,
        selected: *const i32,
        batch: i32,
        layer: i32,
        ratio: i32,
        source: i32,
        write_compressed: i32,
    ) -> i32;
    fn capture_streams(hidden: *const f32, result: *mut f32, batch: i32, layer: i32) -> i32;
    fn collapse_streams(
        embedding: *const f32,
        hidden: *mut f32,
        coefficients: *const f32,
        indices: *const i32,
        output: *mut f32,
        batch: i32,
        rows: i32,
        first: i32,
        select_rows: i32,
    ) -> i32;
    fn combine_balanced(outputs: *const u64, result: *mut f32, batch: i32, partitions: i32, rank: i32) -> i32;
    fn combine_channels(
        endpoints: *const u64,
        result: *mut f32,
        batch: i32,
        partitions: i32,
        rank: i32,
    ) -> i32;
    fn device_allocation_granularity(granularity: *mut usize) -> i32;
    fn dispatch_balanced(
        routes: *const f32, addresses: *const u64, statistics: *mut i32, batch: i32, partitions: i32, experts: i32,
        placement: *const u64, histogram: *mut i32, outputs: *mut u64, shared_rows: i32,
    ) -> i32;
    fn dispatch_balanced_tiled_16(
        routes: *const f32, addresses: *const u64, statistics: *mut i32, batch: i32, partitions: i32, experts: i32,
        placement: *const u64, histogram: *mut i32, outputs: *mut u64, shared_rows: i32,
    ) -> i32;
    fn dispatch_balanced_tiled_32(
        routes: *const f32, addresses: *const u64, statistics: *mut i32, batch: i32, partitions: i32, experts: i32,
        placement: *const u64, histogram: *mut i32, outputs: *mut u64, shared_rows: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn dispatch_balanced_tiled_64(
        routes: *const f32, addresses: *const u64, statistics: *mut i32, batch: i32, partitions: i32, experts: i32,
        placement: *const u64, histogram: *mut i32, outputs: *mut u64, shared_rows: i32,
    ) -> i32;
    fn dispatch_draft_groups(
        inputs: *const f32,
        logits: *const f32,
        bias: *const f32,
        experts: *const f32,
        routes: *mut f32,
        records: *mut u64,
        indices: *mut i32,
        routed: *mut u16,
        shared: *mut f32,
        batch: i32,
    ) -> i32;
    fn dispatch_experts(
        routes: *const f32,
        addresses: *const u64,
        statistics: *mut i32,
        batch: i32,
        partitions: i32,
        layer: i32,
        experts: i32,
        stride: i32,
    ) -> i32;
    fn dispatch_experts_tiled_16(
        routes: *const f32,
        addresses: *const u64,
        statistics: *mut i32,
        batch: i32,
        partitions: i32,
        layer: i32,
        experts: i32,
        stride: i32,
    ) -> i32;
    fn dispatch_experts_tiled_32(
        routes: *const f32,
        addresses: *const u64,
        statistics: *mut i32,
        batch: i32,
        partitions: i32,
        layer: i32,
        experts: i32,
        stride: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn dispatch_experts_tiled_64(
        routes: *const f32,
        addresses: *const u64,
        statistics: *mut i32,
        batch: i32,
        partitions: i32,
        layer: i32,
        experts: i32,
        stride: i32,
    ) -> i32;
    fn distribute_channels(
        inputs: *const f32,
        endpoints: *const u64,
        batch: i32,
        partitions: i32,
        rank: i32,
    ) -> i32;
    fn distribute_channels_a16(
        inputs: *const f32,
        endpoints: *const u64,
        batch: i32,
        partitions: i32,
        rank: i32,
    ) -> i32;
    fn distribute_attention_queries(
        values: *mut f32,
        gain: *const f32,
        destinations: *const [u64; 8],
        batch: i32,
        partitions: i32,
    ) -> i32;
    fn draft_head_inputs(
        hidden: *const f32,
        coefficients: *const f32,
        update: *const f32,
        gain: *const f32,
        confidence: *mut f32,
        vocabulary: *mut f32,
        predictions: i32,
    ) -> i32;
    fn draft_prefix_confidence(
        embedding: *const f32,
        hidden: *const f32,
        previous: *const u32,
        weight: *const f32,
        result: *mut u32,
        requests: i32,
        width: i32,
    ) -> i32;
    fn draft_convolution(
        source: *const f32,
        projection: *const f32,
        weight: *const f32,
        result: *mut f32,
        side: i32,
    ) -> i32;
    fn index_draft_history(
        records: *const u64,
        history: *mut u64,
        source: *const f32,
        rotations: *const f32,
        keys: *mut u16,
        layer: i32,
        requests: i32,
        projected: i32,
    ) -> i32;
    fn expand_and_collapse_streams(
        hidden: *mut f32,
        coefficients: *const f32,
        update: *const f32,
        output: *mut f32,
        batch: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    fn expand_and_collapse_streams_bf16(
        hidden: *mut f32,
        coefficients: *const f32,
        update: *const u16,
        output: *mut f32,
        batch: i32,
    ) -> i32;
    fn expand_streams(
        hidden: *mut f32,
        coefficients: *const f32,
        update: *const f32,
        batch: i32,
    ) -> i32;
    fn flash_attention(
        query: *const u16,
        records: *const u64,
        result: *mut u16,
        spans: *const [i32; 2],
        batch: i32,
        groups: i32,
        heads: i32,
        layer: i32,
        tiles: i32,
        stream: Stream,
    ) -> i32;
    fn gate_expert(
        gate: *const f32,
        up: *const f32,
        records: *const u64,
        result: *mut f32,
        assignments: i32,
        shared: i32,
    ) -> i32;
    fn gather_embedding(
        weight: *const u8,
        inputs: *const i32,
        previous: *const u32,
        output: *mut f32,
        format: i32,
        batch: i32,
        capacity: i32,
        columns: i32,
        vocabulary: i32,
        stream: Stream,
    ) -> i32;
    fn inject_engram(
        hidden: *mut f32,
        projection: *const f32,
        weights: *const f32,
        batch: i32,
    ) -> i32;
    #[cfg(feature = "parallel-residual")]
    fn inject_engram_bf16(
        hidden: *mut f32,
        projection: *const u16,
        weights: *const f32,
        batch: i32,
    ) -> i32;
    fn last_kernel() -> Handle;
    fn markov_bias(
        embedding: *const f32,
        head: *const f32,
        logits: *mut f32,
        previous: *const u32,
        requests: i32,
    ) -> i32;
    fn mix_coefficients(
        norms: *const f32,
        coefficients: *mut f32,
        parameters: *const f32,
        batch: i32,
    ) -> i32;
    fn mixing_squared_norm(hidden: *const f32, norms: *mut f32, batch: i32) -> i32;
    fn normalize_and_store_draft_keys(
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
        layer: i32,
    ) -> i32;
    fn normalize_compressed_projection(
        pairs: *const u64,
        records: *const u64,
        gain: *const f32,
        result: *mut f32,
        batch: i32,
        source: i32,
    ) -> i32;
    fn normalize_projection(
        values: *mut f32,
        gain: *const f32,
        batch: i32,
        width: i32,
    ) -> i32;
    fn prepare_heads(
        query: *mut c_void,
        key: *const c_void,
        value: *const c_void,
        weight: *const f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
        heads: i32,
        groups: i32,
        width: i32,
        layer: i32,
        coefficients: i32,
        epsilon: f32,
        bias: i32,
        half_precision: i32,
        stream: Stream,
    ) -> i32;
    fn store_index_keys(
        keys: *const f32,
        gain: *const f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
        source: i32,
    ) -> i32;
    fn prepare_index_queries(
        queries: *mut f32,
        weights: *mut f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
    ) -> i32;
    fn project(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
    ) -> i32;
    fn project_grouped_float8(
        weight: *const u8,
        scale: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        groups: i32,
        batch: i32,
        tensor_core_minimum: i32,
    ) -> i32;
    fn project_mixing(
        weight: *const f32,
        input: *const f32,
        output: *mut f32,
        batch: i32,
    ) -> i32;
    fn project_pair(
        inputs: *const f32,
        weights: *const f32,
        gates: *const f32,
        pairs: *const u64,
        records: *const u64,
        batch: i32,
        source: i32,
    ) -> i32;
    fn project_grouped_down(
        records: *const u64,
        input: *const f32,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    fn project_grouped_gate_up(
        records: *const u64,
        input: *const u16,
        gate: *mut f32,
        up: *mut f32,
        assignments: i32,
    ) -> i32;
    fn project_tiled_experts_bfloat16_16(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    fn project_tiled_experts_bfloat16_32(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn project_tiled_experts_bfloat16_64(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn project_packed_64(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    fn project_a16_scalar(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    fn project_a16_16(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    fn project_a16_32(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn project_a16_64(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn project_packed_a16_64(
        records: *const u64,
        input: *const u16,
        gate: *mut u16,
        up: *mut u16,
        activated: *mut u16,
        output: *mut f32,
        assignments: i32,
    ) -> i32;
    #[cfg(feature = "experts-64")]
    fn combine_packed_64(outputs:*const u64, result:*mut f32, batch:i32, rank:i32) -> i32;
    #[cfg(feature="parallel-residual")]
    fn combine_token_rows(outputs:*const u64,result:*mut f32,batch:i32) -> i32;
    #[cfg(all(test, feature="parallel-residual"))]
    fn store_replicated_keys(records:*const u64,keys:*const f32,gain:*const f32,rotations:*const f32,compressed:*const f32,
        batch:i32,layer:i32,ratio:i32,source:i32,write_compressed:i32) -> i32;
    fn project_router(
        weight: *const f32,
        input: *const f32,
        output: *mut f32,
        batch: i32,
    ) -> i32;
    fn project_vocabulary(
        weight: *const f32,
        input: *const f32,
        output: *mut f32,
        batch: i32,
    ) -> i32;
    fn distribute_vocabulary_input(source: *const f32, local: *mut f32, elements: i32) -> i32;
    fn project_vocabulary_partition(
        weight: *const f32,
        input: *const f32,
        output: *mut f32,
        batch: i32,
        stride: i32,
    ) -> i32;
    fn select_vocabulary_candidate(
        logits: *const f32,
        candidates: *mut u64,
        scored: i32,
        vocabulary: i32,
        remaining: i32,
    ) -> i32;
    fn merge_vocabulary_candidates(
        candidates: *const u64,
        tokens: *mut u32,
        scored: i32,
        size: i32,
    ) -> i32;
    fn quantize_engram(source: *const u16, result: *mut f32, columns: i32) -> i32;
    fn quantize_vector(source: *const f32, result: *mut f32, columns: i32) -> i32;
    fn record_kernels(graph: Handle, previous: Handle);
    fn residual_normalization(
        hidden: *mut f32,
        residual: *const f32,
        weight: *const f32,
        records: *const u64,
        output: *mut c_void,
        batch: i32,
        columns: i32,
        epsilon: f32,
        accumulate: i32,
        select_rows: i32,
        half_precision: i32,
        features: *mut f32,
        slot: i32,
        stream: Stream,
    ) -> i32;
    fn resolve_projection(format: i32, rows: i32, columns: i32, length: *mut usize) -> *const Precision;
    fn resolve_paged_attention(
        width: i32,
        page_rows: i32,
        half_precision: i32,
    ) -> Option<Attention>;
    fn route_experts(
        logits: *const f32,
        bias: *const f32,
        result: *mut f32,
        batch: i32,
        scale: f32,
    ) -> i32;
    fn sample_prefix(
        logits: *const f32,
        vocabulary: i32,
        uniforms: *const f64,
        rows: i32,
        result: *mut u32,
    ) -> i32;
    fn sample_token(
        logits: *mut f32,
        vocabulary: i32,
        occurrences: *const [u32; 2],
        distinct: i32,
        repetition: f32,
        presence: f32,
        frequency: f32,
        allowed: *const u64,
        constrained: i32,
        count: i32,
        limit: i32,
        temperature: f32,
        cutoff: f64,
        mass: f64,
        uniform: f64,
        keys: *mut u64,
        sorted: *mut u64,
        cumulative: *mut f64,
        result: *mut u32,
        storage: *mut u8,
        bytes: usize,
    ) -> i32;
    fn sampling_storage(vocabulary: i32, bytes: *mut usize) -> i32;
    fn select_draft_tokens(
        logits: *const f32,
        projected: *const f32,
        predecessor: *const c_void,
        successor: *const c_void,
        candidates: *mut u64,
        tokens: *mut u32,
        count: i32,
        anchor: i32,
    ) -> i32;
    fn select_greedy_stream(
        logits: *const f32,
        selected: *mut u32,
        tokens: *mut u32,
        scored: i32,
        vocabulary: i32,
        stream: Stream,
    ) -> i32;
    fn select_greedy_tokens(
        logits: *const f32,
        tokens: *mut u32,
        scored: i32,
        vocabulary: i32,
    ) -> i32;
    fn index_score_stride(extent: i32) -> i32;
    fn append_index_segment(
        chain: *mut KernelChain,
        records: *const u64,
        queries: *const f32,
        weights: *const f32,
        scores: *mut f32,
        candidates: *mut i32,
        batch: i32,
        ratio: i32,
        source: i32,
        number: i32,
    ) -> i32;
    fn select_index_groups(
        records: *const u64,
        scores: *mut f32,
        candidates: *mut i32,
        selected: *mut i32,
        batch: i32,
        ratio: i32,
        source: i32,
        peaks: i32,
    ) -> i32;
    fn select_index_history(
        records: *const u64,
        queries: *const f32,
        weights: *const f32,
        scores: *mut f32,
        candidates: *mut i32,
        selected: *mut i32,
        batch: i32,
        ratio: i32,
        source: i32,
        write_candidates: i32,
        extent: i32,
    ) -> i32;
    fn prepare_history_matrix() -> i32;
    fn set_attention_matrices(index: i32, history: i32) -> i32;
    fn set_reduction_order(ordered: i32);
    fn share_device_mapping(
        address: *const f32,
        bytes: usize,
        peers: *const i32,
        count: i32,
        writer: i32,
    ) -> i32;
    fn silu_multiply(
        gate: *mut c_void,
        up: *const c_void,
        columns: i32,
        half_precision: i32,
        stream: Stream,
    ) -> i32;
    fn sum_experts(
        partial: *const f32,
        indices: *const i32,
        result: *mut f32,
        assignments: i32,
        batch: i32,
        shared: i32,
    ) -> i32;
}
