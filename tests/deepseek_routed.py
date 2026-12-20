from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path

import torch
from cuda_graph import paired_replay
from deepseek_indexer import kernel
from deepseek_mixing import recording


def group_routes(selected):
    groups = {}
    for item, expert in enumerate(selected.flatten().tolist(), 1):
        groups.setdefault(expert, []).append(item)
    records = [[0, 0] for _ in range(selected.numel())]
    for group in groups.values():
        for start in range(0, len(group), 4):
            items = group[start:start + 4]
            if len(items) >= 2:
                records[items[0] - 1][1] = records[items[1] - 1][1] = items[1]
            if len(items) == 4:
                records[items[0] - 1][0] = items[2]
                records[items[1] - 1][0] = items[3]
                for item in items[2:]:
                    records[item - 1][1] = item
    return torch.tensor(records, device=selected.device, dtype=torch.int64).reshape(-1, 2).T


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
        family = "grouped" if index else "routed"
        with recording(library, graph):
            kernel(library, f"project_{family}_gate_up", 4, 1)(records, vector, gate, up, assignments)
            kernel(library, "gate_expert", 4, 2)(gate, up, records, activated, assignments, 0)
            kernel(library, f"project_{family}_down", 3, 1)(records, activated, partial, assignments)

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
        family = "grouped" if index else "draft"
        with recording(library, graph):
            kernel(library, "dispatch_draft_groups", 9, 1)(
                inputs, logits, bias, weights, routes[index], records[index], indices[index], routed[index], result[index], batch)
            kernel(library, f"project_{family}_gate_up", 4, 1)(records[index], routed[index], gate, up, assignments)
            kernel(library, "gate_expert", 4, 2)(gate, up, records[index], activated, assignments, 0)
            kernel(library, f"project_{family}_down", 3, 1)(records[index], activated, partial, assignments)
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
            extra, partners = group_routes(routes[0, :, :, 0])
            assert torch.equal(*routes) and torch.equal(*indices) and torch.equal(*routed)
            assert (records[:, 0, 0] == assignments).all()
            assert torch.equal(*records[:, 1:, 0])
            assert torch.equal(records[1, 1:, 1], (extra << 32) | (torch.arange(assignments, device="cuda") // 3))
            assert torch.equal(records[1, 1:, 2], (records[0, 1:, 2] & 0xffffffff) | (partners << 32))
            for tensor in storage:
                assert tensor[:, [0, -1]].isnan().all() and tensor[:, 1:-1].isfinite().all()
                assert torch.equal(*tensor[:, 1:-1].view(torch.int32)), (requests, positions, pattern, turn)
            assert result.isfinite().all() and torch.equal(*result.view(torch.int32))
            if not turn:
                groups_of_four = extra.count_nonzero().item() // 2
                pairs = partners.count_nonzero().item() // 2 - groups_of_four * 2
    print(json.dumps(dict(requests=requests, positions=positions, pattern=pattern, assignments=assignments,
                          groups_of_four=groups_of_four, pairs=pairs,
                          baseline_ms=before, candidate_ms=after, speedup=before / after)), flush=True)


def draft(libraries):
    elements = 5120 * 2304
    weights = torch.randint(0, 256, (128, 3, elements * 17 // 32), device="cuda", dtype=torch.uint8)
    weights[:, :, elements // 2:].random_(115, 130)
    for positions in (5, 1):
        for requests in (1, 8, 32):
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
                  (5, 5, 2, 3), (40, 40, 8, 3), (160, 160, 32, 3)]:
        verify(libraries, *shape)
