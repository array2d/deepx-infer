import tilelang.language as language

batch = language.dynamic("batch")
columns = language.dynamic("columns")
heads = language.dynamic("heads")
groups = language.dynamic("groups")
page_rows = 128


@language.prim_func
def residual_normalization(
    hidden: language.Tensor((batch, columns), "float32"),
    residual: language.Tensor((batch, columns), "float32"),
    weight: language.Tensor((columns,), "float32"),
    records: language.Tensor((batch, 3), "uint64"),
    output: language.Tensor((batch, columns), "float32"),
    epsilon: language.float32,
    accumulate: language.int32,
    select_rows: language.int32,
):
    with language.Kernel(batch, threads=32) as sample:
        lane = language.get_thread_binding()
        destination = language.if_then_else(select_rows != 0, language.Cast("int32", records[sample, 2]), sample)
        if destination >= 0:
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for block in language.serial(language.ceildiv(columns, 32)):
                column = block * 32 + lane
                if column < columns:
                    if accumulate != 0:
                        hidden[sample, column] += residual[sample, column]
                    value = hidden[sample, column]
                    total[0] += value * value
            factor = 1.0 / language.sqrt(language.warp_reduce_sum(total[0]) / columns + epsilon)
            for block in language.serial(language.ceildiv(columns, 32)):
                column = block * 32 + lane
                if column < columns:
                    output[destination, column] = hidden[sample, column] * factor * weight[column]


@language.prim_func
def silu_multiply(
    gate: language.Tensor((columns,), "float32"),
    up: language.Tensor((columns,), "float32"),
):
    with language.Kernel(language.ceildiv(columns, 256), threads=256) as block:
        index = block * 256 + language.get_thread_binding()
        if index < columns:
            value = gate[index]
            gate[index] = value * (1.0 / (1.0 + language.exp(-value))) * up[index]


def prepare_heads(width):
    half = width // 2
    coefficients = language.dynamic("coefficients")

    @language.prim_func
    def prepare(
        query: language.Tensor((batch, heads, width), "float32"),
        key: language.Tensor((batch, groups, width), "float32"),
        value: language.Tensor((batch, groups, width), "float32"),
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
            address = table[position // page_rows] + language.Cast("uint64", layer) * (page_rows * 2 * width * 4) * language.Cast("uint64", groups)
            history = language.make_tensor_from_addr(address, (page_rows, 2, groups, width), "float32")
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
    return prepare.with_attr("global_symbol", f"prepare_heads{width}")


def attention(width, draft=False):

    @language.prim_func
    def attend(
        query: language.Tensor((batch, heads, width), "float32"),
        records: language.Tensor((batch, 3), "uint64"),
        result: language.Tensor((batch, heads, width), "float32"),
        groups: language.int32,
        layer: language.int32,
    ):
        with language.Kernel(heads, batch, threads=32) as (head, sample):
            length = language.Cast("int32", records[sample, 1]) + 1
            table = language.make_tensor_from_addr(records[sample, 0], (language.ceildiv(length, page_rows),), "uint64")
            offset = language.Cast("uint64", layer) * (page_rows * 2 * width * 4) * language.Cast("uint64", groups)
            lane = language.get_thread_binding()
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
            for absolute in language.serial(start, length):
                position = absolute % (17 * page_rows) if draft else absolute
                history = language.make_tensor_from_addr(
                    table[language.truncdiv(position, page_rows)] + offset, (page_rows, 2, groups, width), "float32"
                )
                row = language.truncmod(position, page_rows)
                score[0] = 0.0
                for index in language.unroll(width // 32):
                    channel = index * 32 + lane
                    score[0] += query[sample, head, channel] * history[row, 0, group, channel]
                score[0] = language.warp_reduce_sum(score[0]) * (width ** -0.5)
                peak = language.max(maximum[0], score[0])
                previous = language.exp(maximum[0] - peak)
                current = language.exp(score[0] - peak)
                denominator[0] = previous * denominator[0] + current
                for index in language.unroll(width // 32):
                    output[index] = previous * output[index] + current * history[row, 1, group, index * 32 + lane]
                maximum[0] = peak
            for index in language.unroll(width // 32):
                result[sample, head, index * 32 + lane] = output[index] / denominator[0]

    return attend.with_attr("global_symbol", "draft_attention" if draft else f"attention{width}")
