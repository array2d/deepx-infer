import tilelang.language as language
from rwkernel.common.layout import page_rows

batch = language.dynamic("batch")
columns = language.dynamic("columns")
heads = language.dynamic("heads")
groups = language.dynamic("groups")


def residual_normalization(dtype, capture=False):
    threads = 512 if dtype == "float16" else 32

    @language.prim_func
    def apply(
        hidden: language.Tensor((batch, columns), "float32"),
        residual: language.Tensor((batch, columns), "float32"),
        weight: language.Tensor((columns,), "float32"),
        records: language.Tensor((batch, 3), "uint64"),
        output: language.Tensor((batch, columns), dtype),
        epsilon: language.float32,
        accumulate: language.int32,
        select_rows: language.int32,
        features: language.Tensor((batch, 5, columns), "float32"),
        slot: language.int32,
    ):
        with language.Kernel(batch, threads=threads) as sample:
            lane = language.get_thread_binding()
            destination = language.if_then_else(select_rows != 0, language.Cast("int32", records[sample, 2]), sample)
            if destination >= 0:
                total = language.alloc_local((1,), "float32")
                total[0] = 0.0
                for block in language.serial(language.ceildiv(columns, threads)):
                    column = block * threads + lane
                    if column < columns:
                        if accumulate != 0:
                            hidden[sample, column] += residual[sample, column]
                        value = hidden[sample, column]
                        if capture:
                            features[sample, slot, column] = value
                        total[0] += value * value
                total[0] = language.warp_reduce_sum(total[0])
                if threads > 32:
                    sums = language.alloc_shared((threads // 32,), "float32")
                    if lane % 32 == 0:
                        sums[lane // 32] = total[0]
                    language.sync_threads()
                    total[0] = language.if_then_else(lane % 32 < threads // 32, sums[lane % 32], 0.0)
                    total[0] = language.warp_reduce_sum(total[0])
                factor = 1.0 / language.sqrt(total[0] / columns + epsilon)
                for block in language.serial(language.ceildiv(columns, threads)):
                    column = block * threads + lane
                    if column < columns:
                        output[destination, column] = hidden[sample, column] * factor * weight[column]
    return apply.with_attr("global_symbol", "capture_residual" if capture else f"residual_normalization_{dtype}")


def silu_multiply(dtype):
    @language.prim_func
    def apply(
        gate: language.Tensor((columns,), dtype),
        up: language.Tensor((columns,), dtype),
    ):
        with language.Kernel(language.ceildiv(columns, 256), threads=256) as block:
            index = block * 256 + language.get_thread_binding()
            if index < columns:
                value = language.Cast("float32", gate[index])
                gate[index] = value * (1.0 / (1.0 + language.exp(-value))) * language.Cast("float32", up[index])
    return apply.with_attr("global_symbol", f"silu_multiply_{dtype}")


def prepare_heads(width, dtype):
    element_bytes = 2 if dtype == "float16" else 4
    half = width // 2
    coefficients = language.dynamic("coefficients")

    @language.prim_func
    def prepare(
        query: language.Tensor((batch, heads, width), dtype),
        key: language.Tensor((batch, groups, width), dtype),
        value: language.Tensor((batch, groups, width), dtype),
        weight: language.Tensor((coefficients,), "float32"),
        rotations: language.Tensor((batch, half, 2), "float32"),
        records: language.Tensor((batch, 3), "uint64"),
        layer: language.int32,
        epsilon: language.float32,
        bias: language.int32,
    ):
        with language.Kernel(heads + groups, batch, threads=32) as (head, sample):
            lane = language.get_thread_binding()
            channels = language.alloc_local((width // 32,), "float32")
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for index in language.unroll(width // 32):
                column = index * 32 + lane
                if head < heads:
                    channels[index] = query[sample, head, column]
                else:
                    channels[index] = key[sample, head - heads, column]
                total[0] += channels[index] * channels[index]
            if bias == 0:
                factor = 1.0 / language.sqrt(language.warp_reduce_sum(total[0]) / width + epsilon)
                for index in language.unroll(width // 32):
                    column = index * 32 + lane
                    offset = language.if_then_else(head < heads, 0, width)
                    channels[index] *= factor
                    channels[index] *= weight[offset + column]
            else:
                for index in language.unroll(width // 32):
                    channels[index] += weight[head * width + index * 32 + lane]
            position = language.Cast("int32", records[sample, 1])
            table = language.make_tensor_from_addr(records[sample, 0], (position // page_rows + 1,), "uint64")
            address = table[position // page_rows] + language.Cast("uint64", layer) * (page_rows * 2 * width * element_bytes) * language.Cast("uint64", groups)
            history = language.make_tensor_from_addr(address, (page_rows, 2, groups, width), dtype)
            row = position % page_rows
            for index in language.unroll(half // 32):
                column = index * 32 + lane
                sine = rotations[sample, column, 0]
                cosine = rotations[sample, column, 1]
                left = channels[index]
                right = channels[index + half // 32]
                first = left * cosine - right * sine
                second = right * cosine + left * sine
                if head < heads:
                    query[sample, head, column] = first
                    query[sample, head, column + half] = second
                else:
                    group = head - heads
                    history[row, 0, group, column] = first
                    history[row, 0, group, column + half] = second
                    for side in language.unroll(2):
                        channel = column + side * half
                        if bias != 0:
                            history[row, 1, group, channel] = value[sample, group, channel] + weight[(head + groups) * width + channel]
                        else:
                            history[row, 1, group, channel] = value[sample, group, channel]
    return prepare.with_attr("global_symbol", f"prepare_heads{width}_{dtype}")


def attention_partitions(width, dtype):
    return 16 if dtype == "float16" and width == 128 else 1


def attention(width, dtype, draft=False, rows_per_warp=1):
    partitions = attention_partitions(width, dtype)
    assert page_rows % (partitions * rows_per_warp) == 0
    assert not draft or rows_per_warp == 1
    symbol = "draft_attention" if draft else f"attention{width}_{dtype}_{rows_per_warp}"
    element_bytes = 2 if dtype == "float16" else 4

    @language.prim_func
    def attend(
        query: language.Tensor((batch, heads, width), dtype),
        records: language.Tensor((batch, 3), "uint64"),
        result: language.Tensor((batch, heads, width), dtype),
        groups: language.int32,
        layer: language.int32,
    ):
        with language.Kernel(heads, batch, threads=32 * partitions) as (head, sample):
            length = language.Cast("int32", records[sample, 1]) + 1
            table = language.make_tensor_from_addr(records[sample, 0], (language.ceildiv(length, page_rows),), "uint64")
            offset = language.Cast("uint64", layer) * (page_rows * 2 * width * element_bytes) * language.Cast("uint64", groups)
            lane = language.get_thread_binding() % 32
            partition = language.get_thread_binding() // 32
            group = language.truncdiv(head, language.truncdiv(heads, groups))
            maximum = language.alloc_local((1,), "float32")
            score = language.alloc_local((1,), "float32")
            denominator = language.alloc_local((1,), "float32")
            output = language.alloc_local((width // 32,), "float32")
            maximum[0] = -language.infinity("float32")
            denominator[0] = 0.0
            for index in language.unroll(width // 32):
                output[index] = 0.0
            start = language.Cast("int32", records[sample, 2]) if draft else 0
            keys = language.alloc_local((rows_per_warp, width // 32), dtype)
            values = language.alloc_local((rows_per_warp, width // 32), dtype)
            for tile in language.serial(language.ceildiv(length - start, partitions * rows_per_warp)):
                base = start + tile * partitions * rows_per_warp
                position = base % (17 * page_rows) if draft else base
                history = language.make_tensor_from_addr(
                    table[language.truncdiv(position, page_rows)] + offset, (page_rows, 2, groups, width), dtype
                )
                for item in language.unroll(rows_per_warp):
                    row = language.truncmod(position, page_rows) + partition + item * partitions
                    if base + partition + item * partitions < length:
                        for index in language.unroll(width // 32):
                            keys[item, index] = history[row, 0, group, index * 32 + lane]
                            values[item, index] = history[row, 1, group, index * 32 + lane]
                for item in language.unroll(rows_per_warp):
                    if base + partition + item * partitions < length:
                        score[0] = 0.0
                        for index in language.unroll(width // 32):
                            channel = index * 32 + lane
                            score[0] += language.Cast("float32", query[sample, head, channel]) * language.Cast("float32", keys[item, index])
                        score[0] = language.warp_reduce_sum(score[0]) * (width ** -0.5)
                        peak = language.max(maximum[0], score[0])
                        previous = language.exp(maximum[0] - peak)
                        current = language.exp(score[0] - peak)
                        denominator[0] = previous * denominator[0] + current
                        for index in language.unroll(width // 32):
                            output[index] = previous * output[index] + current * language.Cast("float32", values[item, index])
                        maximum[0] = peak
            if partitions == 1:
                for index in language.unroll(width // 32):
                    result[sample, head, index * 32 + lane] = output[index] / denominator[0]
            else:
                peaks = language.alloc_shared((partitions,), "float32")
                sums = language.alloc_shared((partitions,), "float32")
                partial = language.alloc_shared((partitions, width), "float32")
                if lane == 0:
                    peaks[partition] = maximum[0]
                    sums[partition] = denominator[0]
                for index in language.unroll(width // 32):
                    partial[partition, index * 32 + lane] = output[index]
                language.sync_threads()
                if language.get_thread_binding() < width:
                    column = language.get_thread_binding()
                    peak_value = language.alloc_local((1,), "float32")
                    numerator = language.alloc_local((1,), "float32")
                    mass = language.alloc_local((1,), "float32")
                    peak_value[0] = peaks[0]
                    for part in language.unroll(1, partitions):
                        peak_value[0] = language.max(peak_value[0], peaks[part])
                    numerator[0] = 0.0
                    mass[0] = 0.0
                    for part in language.unroll(partitions):
                        factor = language.exp(peaks[part] - peak_value[0])
                        numerator[0] += factor * partial[part, column]
                        mass[0] += factor * sums[part]
                    result[sample, head, column] = numerator[0] / mass[0]

    return attend.with_attr("global_symbol", symbol)


def flash_attention():
    tiles = language.dynamic("tiles")

    @language.prim_func
    def attend(
        query: language.Tensor((batch, heads, 128), "float16"),
        records: language.Tensor((batch, 3), "uint64"),
        spans: language.Tensor((tiles, 2), "int32"),
        result: language.Tensor((batch, heads, 128), "float16"),
        groups: language.int32,
        layer: language.int32,
    ):
        with language.Kernel(heads, tiles, threads=32) as (head, tile):
            first = spans[tile, 0]
            count = spans[tile, 1]
            start = language.Cast("int32", records[first, 1])
            length = start + count
            table = language.make_tensor_from_addr(records[first, 0], (language.ceildiv(length, page_rows),), "uint64")
            offset = language.Cast("uint64", layer) * (page_rows * 2 * 128 * 2) * language.Cast("uint64", groups)
            group = head // (heads // groups)
            queries = language.alloc_shared((16, 128), "float16")
            keys = language.alloc_shared((32, 128), "float16")
            values = language.alloc_shared((32, 128), "float16")
            scores = language.alloc_fragment((16, 32), "float32")
            probabilities = language.alloc_fragment((16, 32), "float16")
            output = language.alloc_fragment((16, 128), "float32")
            maximum = language.alloc_fragment((16,), "float32")
            previous = language.alloc_fragment((16,), "float32")
            denominator = language.alloc_fragment((16,), "float32")
            partial = language.alloc_fragment((16,), "float32")
            language.fill(maximum, -language.infinity("float32"))
            language.clear(denominator)
            language.clear(output)
            for row, column in language.Parallel(16, 128):
                queries[row, column] = language.if_then_else(row < count, query[first + row, head, column], language.float16(0))
            for block in language.serial(language.ceildiv(length, 32)):
                history = language.make_tensor_from_addr(table[block // 4] + offset, (page_rows, 2, groups, 128), "float16")
                for row, column in language.Parallel(32, 128):
                    position = block % 4 * 32 + row
                    keys[row, column] = language.if_then_else(block * 32 + row < length, history[position, 0, group, column], language.float16(0))
                    values[row, column] = language.if_then_else(block * 32 + row < length, history[position, 1, group, column], language.float16(0))
                language.clear(scores)
                language.gemm(queries, keys, scores, transpose_B=True)
                for row, column in language.Parallel(16, 32):
                    scores[row, column] = language.if_then_else(block * 32 + column <= start + row, scores[row, column] * (128 ** -0.5), -language.infinity("float32"))
                language.copy(maximum, previous)
                language.reduce_max(scores, maximum, dim=1, clear=False)
                for row in language.Parallel(16):
                    previous[row] = language.exp(previous[row] - maximum[row])
                for row, column in language.Parallel(16, 32):
                    scores[row, column] = language.exp(scores[row, column] - maximum[row])
                language.reduce_sum(scores, partial, dim=1)
                for row in language.Parallel(16):
                    denominator[row] = denominator[row] * previous[row] + partial[row]
                for row, column in language.Parallel(16, 128):
                    output[row, column] *= previous[row]
                language.copy(scores, probabilities)
                language.gemm(probabilities, values, output)
            for row, column in language.Parallel(16, 128):
                if row < count:
                    result[first + row, head, column] = language.Cast("float16", output[row, column] / denominator[row])

    return attend.with_attr("global_symbol", "flash_attention")
