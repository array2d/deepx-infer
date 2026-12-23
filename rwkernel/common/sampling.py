from pathlib import Path
import tilelang.language as language

vocabulary = language.dynamic("vocabulary")
count = language.dynamic("count")


@language.prim_func
def penalize_tokens(
    logits: language.Tensor((vocabulary,), "float32"),
    occurrences: language.Tensor((count, 2), "uint32"),
    repetition: language.float32,
    presence: language.float32,
    frequency: language.float32,
):
    with language.Kernel(language.ceildiv(count, 256), threads=256) as block:
        index = block * 256 + language.get_thread_binding()
        if index < count:
            token = occurrences[index, 0]
            times = occurrences[index, 1]
            score = logits[token]
            adjusted = language.if_then_else(score < 0.0, score * repetition, score / repetition)
            logits[token] = adjusted - language.if_then_else(times > 0, presence + frequency * language.Cast("float32", times), 0.0)


@language.prim_func
def order_tokens(
    logits: language.Tensor((vocabulary,), "float32"),
    allowed: language.Tensor((count,), "uint64"),
    keys: language.Tensor((count,), "uint64"),
    constrained: language.int32,
):
    with language.Kernel(language.ceildiv(count, 256), threads=256) as block:
        index = block * 256 + language.get_thread_binding()
        if index < count:
            token = language.if_then_else(constrained != 0, language.Cast("int32", allowed[index]), index)
            bits = language.reinterpret("uint32", logits[token])
            mask = language.Select(bits >= language.uint32(0x80000000),
                                   language.uint32(0xFFFFFFFF), language.uint32(0x80000000))
            key = (language.Cast("uint64", bits ^ mask) << 32) | language.Cast("uint64", vocabulary - token)
            invalid = (bits & language.uint32(0x7FFFFFFF)) >= language.uint32(0x7F800000)
            keys[index] = language.Select(invalid, language.uint64(0xFFFFFFFF) << 32, key)


@language.prim_func
def token_weights(
    logits: language.Tensor((vocabulary,), "float32"),
    keys: language.Tensor((count,), "uint64"),
    weights: language.Tensor((count,), "float64"),
    temperature: language.float32,
    cutoff: language.float64,
):
    with language.Kernel(language.ceildiv(count, 256), threads=256) as block:
        index = block * 256 + language.get_thread_binding()
        if index < count:
            best = vocabulary - language.Cast("int32", keys[0])
            token = vocabulary - language.Cast("int32", keys[index])
            if best < vocabulary:
                difference = logits[token] - logits[best]
                valid = language.Cast("float64", logits[token]) - language.Cast("float64", logits[best]) >= cutoff
                weights[index] = language.if_then_else(valid, language.exp(language.Cast("float64", difference / temperature)), language.float64(0))
            else:
                weights[index] = language.float64(0)


@language.prim_func
def draw_token(
    cumulative: language.Tensor((count,), "float64"),
    keys: language.Tensor((count,), "uint64"),
    result: language.Tensor((1,), "uint32"),
    size: language.int32,
    mass: language.float64,
    uniform: language.float64,
):
    with language.Kernel(1, threads=1):
        left = language.alloc_local((1,), "int32")
        right = language.alloc_local((1,), "int32")
        threshold = language.alloc_local((1,), "float64")
        threshold[0] = mass * cumulative[count - 1]
        right[0] = count - 1
        for step in language.unroll(2):
            left[0] = 0
            while left[0] < right[0]:
                middle = (left[0] + right[0]) // 2
                weight = cumulative[middle]
                if weight < threshold[0] or (step == 1 and weight == threshold[0]):
                    left[0] = middle + 1
                else:
                    right[0] = middle
            threshold[0] = uniform * cumulative[right[0]]
        result[0] = language.Cast("uint32", size) - language.Cast("uint32", keys[right[0]])


sampling_functions = [penalize_tokens, order_tokens, token_weights, draw_token]

sampling_headers = """
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
"""

sampling_launches = Path(__file__).with_name("sample_prefix.cuh").read_text() + """
extern "C" int sampling_storage(int vocabulary, size_t* bytes) {
    uint64_t* keys = nullptr;
    double* weights = nullptr;
    auto status = cub::DeviceScan::InclusiveSum(nullptr, *bytes, weights, weights, vocabulary);
    if (status) return status;
    for (int first_bit : {0, 32}) {
        size_t sorting = 0;
        status = cub::DeviceRadixSort::SortKeysDescending(nullptr, sorting, keys, keys, vocabulary, first_bit, 64);
        if (status) return status;
        *bytes = std::max(sorting, *bytes);
    }
    return cudaSuccess;
}

extern "C" int sample_token(float* logits, int vocabulary, const uint32_t* occurrences, int distinct,
    float repetition, float presence, float frequency, const uint64_t* allowed, int constrained, int count,
    int limit, float temperature, double cutoff, double mass, double uniform,
    uint64_t* keys, uint64_t* sorted, double* cumulative, uint32_t* result, void* storage, size_t bytes) {
    if (distinct) {
        penalize_tokens_kernel<<<(distinct + 255) / 256, 256>>>(logits, occurrences, distinct, frequency, presence, repetition, vocabulary);
    }
    order_tokens_kernel<<<(count + 255) / 256, 256>>>(allowed, keys, logits, constrained, count, vocabulary);
    size_t sorting = bytes;
    auto status = cub::DeviceRadixSort::SortKeysDescending(storage, sorting, keys, sorted, count, constrained ? 0 : 32, 64);
    if (status) return status;
    token_weights_kernel<<<(limit + 255) / 256, 256>>>(sorted, logits, cumulative, limit, cutoff, temperature, vocabulary);
    status = cub::DeviceScan::InclusiveSum(storage, bytes, cumulative, cumulative, limit);
    if (status) return status;
    draw_token_kernel<<<1, 1>>>(cumulative, sorted, result, limit, mass, vocabulary, uniform);
    return cudaGetLastError();
}
"""


scored = language.dynamic("scored")
greedy_threads = 32 * 32


@language.macro
def greedy_key(logits, sample, vocabulary, remaining):
    thread = language.get_thread_binding()
    best = language.alloc_local((1,), "uint64")
    winners = language.alloc_shared((32,), "uint64")
    best[0] = language.uint64(0)
    for index in language.unroll(thread, vocabulary, greedy_threads, annotations={"pragma_unroll_factor": 8}):
        bits = language.reinterpret("uint32", logits[sample, index])
        mask = language.Select(bits >= language.uint32(0x80000000),
                               language.uint32(0xFFFFFFFF), language.uint32(0x80000000))
        key = (language.Cast("uint64", bits ^ mask) << 32) | language.Cast("uint64", remaining - index)
        invalid = (bits & language.uint32(0x7FFFFFFF)) >= language.uint32(0x7F800000)
        best[0] = language.max(best[0], language.Select(invalid, language.uint64(0xFFFFFFFF) << 32, key))
    winner = language.warp_reduce_max(best[0])
    if thread % 32 == 0:
        winners[thread // 32] = winner
    language.sync_threads()
    if thread < 32:
        best[0] = language.warp_reduce_max(winners[thread])
    return best[0]


@language.prim_func
def greedy_tokens(
    logits: language.Tensor((scored, vocabulary), "float32"),
    tokens: language.Tensor((scored,), "uint32"),
):
    with language.Kernel(scored, threads=greedy_threads) as sample:
        key = greedy_key(logits, sample, vocabulary, vocabulary)
        if language.get_thread_binding() == 0:
            tokens[sample] = language.Cast("uint32", vocabulary) - language.Cast("uint32", key)


@language.prim_func
def predict_tokens(
    logits: language.Tensor((scored, vocabulary), "float32"),
    selected: language.Tensor((scored,), "uint32"),
    tokens: language.Tensor((scored,), "uint32"),
):
    with language.Kernel(scored, threads=greedy_threads) as sample:
        key = greedy_key(logits, sample, vocabulary, vocabulary)
        if language.get_thread_binding() == 0:
            token = language.Cast("uint32", vocabulary) - language.Cast("uint32", key)
            selected[sample] = token
            tokens[sample] = token


@language.prim_func
def vocabulary_candidate(
    logits: language.Tensor((scored, vocabulary), "float32"),
    candidates: language.Tensor((scored,), "uint64"),
    remaining: language.int32,
):
    with language.Kernel(scored, threads=greedy_threads) as sample:
        key = greedy_key(logits, sample, vocabulary, remaining)
        if language.get_thread_binding() == 0:
            candidates[sample] = key


@language.prim_func
def merge_vocabulary(
    candidates: language.Tensor((8, scored), "uint64"),
    tokens: language.Tensor((scored,), "uint32"),
    size: language.int32,
):
    with language.Kernel(language.ceildiv(scored, 32), threads=32) as block:
        sample = block * 32 + language.get_thread_binding()
        if sample < scored:
            best = language.alloc_local((1,), "uint64")
            best[0] = language.uint64(0)
            for rank in language.unroll(8):
                best[0] = language.max(best[0], candidates[rank, sample])
            tokens[sample] = language.Cast("uint32", size) - language.Cast("uint32", best[0])
