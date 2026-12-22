from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path

import torch
from cuda_graph import paired_replay
from deepseek_indexer import kernel
from deepseek_mixing import group_routes, recording


def compare_groups(previous, current):
    count = current[0, 0].item()
    assert 0 <= count < len(current)
    assert torch.equal(previous[0], current[0]) and torch.equal(previous[count + 1:], current[count + 1:])
    before, after = previous[1:count + 1], current[1:count + 1]
    assert torch.equal(before[:, 0], after[:, 0])
    assert torch.equal(before[:, 1:].int(), after[:, 1:].int())
    links, counts = group_routes(after[:, 0])
    assert torch.equal(after[:, 1:] >> 32, links)
    return counts


def verify(libraries, batch, count, pairs, routes=6):
    assignments = batch * routes
    elements = 5120 * 2304
    experts = count - pairs
    weights = torch.randint(0, 256, (max(1, experts), 3, elements * 17 // 32),
                            device="cuda", dtype=torch.uint8)
    weights[:, :, elements // 2:].random_(115, 130)
    records = torch.zeros((assignments + 1, 3), device="cuda", dtype=torch.int64)
    records[0, 0] = count
    for item in range(count):
        expert = item % experts
        records[item + 1, 0] = weights[expert].data_ptr()
        records[item + 1, 1] = item % batch
        if expert < pairs:
            records[item + 1, 2] = (expert + experts + 1) << 32

    records[1:count + 1, 2] |= torch.arange(count, device="cuda").remainder(7).float().div(8).view(torch.int32).long()
    vector = torch.randn(batch, 5120, device="cuda", dtype=torch.bfloat16)
    storage = [torch.full((2, assignments + 2, columns), torch.nan, device="cuda")
               for columns in (2304, 2304, 2304, 5120)]

    def build(index, graph):
        gate, up, activated, partial = (tensor[index, 1:-1] for tensor in storage)
        library = libraries[index]
        with recording(library, graph):
            kernel(library, "project_grouped_gate_up", 4, 1)(records, vector, gate, up, assignments)
            kernel(library, "gate_expert", 4, 2)(gate, up, records, activated, assignments, 0)
            kernel(library, "project_grouped_down", 3, 1)(records, activated, partial, assignments)

    def check(valid):
        for tensor in storage:
            assert tensor[:, 0].isnan().all() and tensor[:, valid + 1:].isnan().all()
            output = tensor[:, 1:valid + 1]
            assert output.isfinite().all()
            assert torch.equal(*output.view(torch.int32)), (batch, count, pairs, valid)
        if valid > 1:
            assert storage[-1][1, 1:valid + 1].count_nonzero()

    with paired_replay(build) as (graphs, (before, after)):
        check(count)
        for valid in (0, count):
            vector.neg_()
            records[0, 0] = valid
            for tensor in storage:
                tensor.fill_(torch.nan)
            for replay in graphs:
                replay()
            check(valid)
    print(json.dumps(dict(batch=batch, routes=routes, count=count, pairs=pairs, baseline_ms=before,
                          candidate_ms=after, speedup=before / after)), flush=True)


def compare_draft(libraries, weights, requests, positions, pattern):
    batch = positions * requests
    assignments = batch * 3
    inputs = torch.randn(batch, 5120, device="cuda")
    logits = torch.randn(batch, 128, device="cuda")
    bias = torch.zeros(128, device="cuda")
    if pattern == "round_robin":
        chosen = torch.arange(assignments, device="cuda").view(batch, 3) % 128
        logits.scatter_(1, chosen, 12.0)
    if pattern == "hot":
        bias[:3] = 10
    routes = torch.empty(2, batch, 3, 2, device="cuda")
    records = torch.zeros(2, assignments + 1, 3, device="cuda", dtype=torch.int64)
    indices = torch.empty(2, batch, 6, device="cuda", dtype=torch.int32)
    routed = torch.empty(2, batch, 5120, device="cuda", dtype=torch.bfloat16)
    result = torch.empty(2, batch, 5120, device="cuda")
    storage = [torch.empty(2, assignments + 2, columns, device="cuda") for columns in (2304, 2304, 2304, 5120)]

    def build(index, graph):
        library = libraries[index]
        gate, up, activated, partial = (tensor[index, 1:-1] for tensor in storage)
        with recording(library, graph):
            kernel(library, "dispatch_draft_groups", 9, 1)(
                inputs, logits, bias, weights, routes[index], records[index], indices[index], routed[index], result[index], batch)
            kernel(library, "project_grouped_gate_up", 4, 1)(records[index], routed[index], gate, up, assignments)
            kernel(library, "gate_expert", 4, 2)(gate, up, records[index], activated, assignments, 0)
            kernel(library, "project_grouped_down", 3, 1)(records[index], activated, partial, assignments)
            kernel(library, "sum_experts", 3, 3)(partial, indices[index], result[index], assignments, batch, 1)

    with paired_replay(build) as (graphs, (before, after)):
        for turn in range(2):
            if turn:
                inputs.neg_()
                logits.neg_()
                bias.neg_()
            for tensor in storage:
                tensor.fill_(torch.nan)
            records.zero_()
            for replay in graphs:
                replay()
            assert torch.equal(*routes) and torch.equal(*indices) and torch.equal(*routed)
            assert (records[:, 0, 0] == assignments).all()
            counts = compare_groups(*records)
            experts = routes[1, :, :, 0].long().flatten()
            assert torch.equal(records[1, 1:, 0], weights.data_ptr() + experts * weights.stride(0))
            assert torch.equal(records[1, 1:, 1].int(), torch.arange(assignments, device="cuda") // 3)
            assert torch.equal(records[1, 1:, 2].int(), routes[1, :, :, 1].flatten().view(torch.int32))
            for tensor in storage:
                assert tensor[:, [0, -1]].isnan().all() and tensor[:, 1:-1].isfinite().all()
                assert torch.equal(*tensor[:, 1:-1].view(torch.int32)), (requests, positions, pattern, turn)
            assert result.isfinite().all() and torch.equal(*result.view(torch.int32))
            if not turn:
                pairs, triples, groups_of_four = counts
                if pattern == "hot":
                    assert triples == 3 * (batch % 4 == 3)
    print(json.dumps(dict(requests=requests, positions=positions, pattern=pattern, assignments=assignments,
                          groups_of_four=groups_of_four, triples=triples, pairs=pairs,
                          baseline_ms=before, candidate_ms=after, speedup=before / after)), flush=True)


def draft(libraries):
    elements = 5120 * 2304
    weights = torch.randint(0, 256, (128, 3, elements * 17 // 32), device="cuda", dtype=torch.uint8)
    weights[:, :, elements // 2:].random_(115, 130)
    for positions in (5, 1):
        for requests in (1, 8, 32, 3, 7):
            for pattern in ("round_robin", "random", "hot"):
                compare_draft(libraries, weights, requests, positions, pattern)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--draft", action="store_true")
    arguments = parser.parse_args()
    torch.manual_seed(221)
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    if arguments.draft:
        draft(libraries)
        raise SystemExit
    for shape in [(1, 0, 0), (1, 1, 0), (1, 6, 0), (8, 6, 0), (16, 14, 7), (32, 0, 0), (32, 24, 0),
                  (32, 24, 12), (32, 32, 0), (32, 33, 8), (32, 39, 9), (32, 96, 0, 3), (32, 192, 0),
                  (255, 48, 0), (256, 0, 0), (256, 1, 0), (257, 48, 24), (4096, 48, 24),
                  (5, 5, 2, 3), (40, 40, 8, 3), (160, 160, 32, 3)]:
        verify(libraries, *shape)
