from kernel_library import kernel_library
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def fixture(source, directory):
    (directory / "config.json").write_bytes((source / "config.json").read_bytes())
    for layer in range(3):
        name = f"model-{44 + layer:05}-of-00048.safetensors"
        with (source / name).open("rb") as file:
            length = file.read(8)
            header = file.read(int.from_bytes(length, "little"))
        tensors = json.loads(header)
        begin = len(header) + 8
        with (directory / name).open("wb") as file:
            file.write(length + header)
            file.truncate(begin + max(tensor["data_offsets"][1] for tensor in tensors.values()))
            for key, tensor in tensors.items():
                start, end = tensor["data_offsets"]
                file.seek(begin + start)
                if "_norm." in key or ".norm." in key:
                    file.write(b"\x80\x3f" * ((end - start) // 2))
                if key.endswith(".scale"):
                    file.write(bytes([127]) * (end - start))
                if key.endswith((".main_proj.weight", ".wkv.weight")):
                    file.write(b"\x38")
                if key == "mtp.1.ffn.gate.bias":
                    file.seek(begin + start + 3 * 4)
                    file.write(b"\x00\x00\x80\x3f" * 3)
                if "markov_head." in key:
                    for token in range(8):
                        file.seek(begin + start + token * 512 + (token + int(".embed." in key)) * 2)
                        file.write(b"\x80\x3f")
                if "confidence_head." in key:
                    file.seek(begin + start + 10240)
                    file.write(b"\x80\x3f" * 256)


def verify_history_storage(library, pages, records, rotations):
    import torch
    from deepseek_attention import quantized_keys
    from deepseek_indexer import kernel, rotate
    store = kernel(library, "normalize_and_store_draft_keys", 4, 2)
    normalize = kernel(library, "normalize_projection", 2, 2)
    requests = len(records)
    positions = records[:, 1]
    expected = pages.clone()
    active = torch.arange(requests, device="cuda")
    library.set_reduction_order.restype = None
    for ordered in (1, 0):
        library.set_reduction_order(ordered)
        for layer in range(3):
            source = torch.randn(requests, 512, device="cuda")
            gain = torch.randn(512, device="cuda").bfloat16().float()
            reference = source.clone()
            normalize(reference, gain, requests, 512)
            rotate(reference, rotations[positions])
            selected = active[active % 3 != layer]
            addresses = records[:, 0].masked_fill(active % 3 == layer, 0)
            destinations = torch.stack((addresses, positions), 1)
            expected[selected, layer, positions[selected] % 256] = quantized_keys(reference)[selected].bfloat16()
            store(source, gain, rotations, destinations, requests, layer)
            assert torch.equal(pages.view(torch.int16), expected.view(torch.int16))


def verify_history(library, requests):
    import torch
    from deepseek_attention import quantized_keys
    from deepseek_indexer import kernel, rotate
    pack = kernel(library, "index_draft_history", 5, 3)
    attend = kernel(library, "attend_draft_positions", 6, 2)
    output = kernel(library, "quantize_attention_output", 4, 2)
    reference = kernel(library, "attend_shared", 4, 1)
    pages = torch.randn(requests, 3, 256, 512, dtype=torch.bfloat16, device="cuda")
    offsets = (0, 1, 127, 128, 129, 255, 256, 1048575, 4095, 4096, 65535, 65536)
    records = torch.tensor([[page.data_ptr(), offsets[index % len(offsets)]]
                            for index, page in enumerate(pages)], dtype=torch.int64, device="cuda")
    positions = records.repeat(5, 1)
    positions[:, 1] += torch.arange(5, device="cuda").repeat_interleave(requests)
    unique = positions[:, 1].unique()
    rotations = torch.empty(1048576 + 5, 32, 2, device="cuda")
    angles = torch.randn(len(unique), 32, device="cuda")
    rotations[unique] = torch.stack((angles.sin(), angles.cos()), -1)
    verify_history_storage(library, pages, records, rotations)
    history = torch.zeros(5, requests, 641, dtype=torch.int64, device="cuda")
    rows = requests * 5
    selected = rotations[positions[:, 1]]
    relative = torch.zeros_like(positions)
    relative[:, 1] = torch.arange(rows, device="cuda")
    sink = torch.linspace(-8, 8, 64, device="cuda")
    candidates = torch.empty(5, requests, 512, device="cuda", dtype=torch.bfloat16)
    for layer, projected in enumerate((requests + 1, rows, rows)):
        keys = torch.randn(projected, 512, device="cuda").bfloat16().float()
        sources = torch.arange(rows, device="cuda").clamp_max(projected - 1)
        expanded = keys[sources]
        rotate(expanded, selected)
        expected = quantized_keys(expanded).view_as(candidates)
        pack(records, history, keys, rotations, candidates, layer, requests, projected)
        assert torch.equal(candidates.float().view(torch.int32), expected.view(torch.int32))
        for count in ([1, 3, 5] if layer == 2 else [5]):
            active = count * requests
            queries = torch.randn(min(projected, active), 64, 512, device="cuda").bfloat16().float()
            full = queries[sources[:active]]
            rotate(full, selected[:active, None])
            original = torch.empty_like(full)
            result = torch.empty_like(full)
            reference(full, history, sink, original, active)
            attend(queries, history, sink, rotations, positions, result, active, len(queries))
            assert torch.equal(result.view(torch.int32), original.view(torch.int32))
            output(original, selected, relative, full, active, 64)
            output(result, rotations, positions, original, active, 64)
            assert torch.equal(full.view(torch.int32), original.view(torch.int32))
    for index, position in enumerate(records[:, 1].tolist()):
        window = pages[index, 2]
        prior = sorted(range(max(0, position - 128), position), key=lambda row: row % 128)
        previous = [window[row % 256].data_ptr() for row in prior]
        pointers = previous + [sample[index].data_ptr() for sample in candidates]
        assert history[:, index, :len(pointers) + 1].tolist() == [[len(pointers), *pointers]] * 5


def verify_head_inputs(library, requests):
    import torch
    from cuda_graph import paired_replay
    from deepseek_indexer import kernel
    from deepseek_mixing import recording
    rows = requests * 5
    hidden = torch.randn(rows, 4, 5120, device="cuda")
    previous = hidden.clone()
    expanded = torch.empty_like(hidden)
    coefficients = torch.randn(rows, 24, device="cuda")
    update = torch.randn(rows, 5120, device="cuda")
    gain = torch.randn(5120, device="cuda")
    indices = torch.arange(rows, device="cuda", dtype=torch.int32)
    confidence = torch.empty(2, rows + 1, 5120, device="cuda")
    vocabulary = torch.empty_like(confidence)
    expand = kernel(library, "expand_and_collapse_streams", 4, 1)
    normalize = kernel(library, "normalize_projection", 2, 2)
    collapse = kernel(library, "collapse_streams", 5, 4)
    project = kernel(library, "draft_head_inputs", 6, 1)

    def build(index, graph):
        with recording(library, graph):
            library.set_reduction_order(ordered)
            if index:
                project(hidden, coefficients, update, gain, confidence[1], vocabulary[1], predictions)
            else:
                expand(expanded, coefficients, update, vocabulary[0], rows)
                normalize(vocabulary[0], gain, predictions, 5120)
                collapse(update, expanded, coefficients, indices, confidence[0], rows, rows, 0, 0)

    library.set_reduction_order.restype = None
    for ordered in (1, 0):
        for width in range(1, 6):
            predictions = requests * width
            confidence.fill_(torch.nan)
            vocabulary.fill_(torch.nan)
            with paired_replay(build, lambda: expanded.copy_(hidden)) as (graphs, (before, after)):
                for _ in range(2):
                    update.neg_()
                    expanded.copy_(hidden)
                    for replay in graphs:
                        replay()
                    assert torch.equal(hidden.view(torch.int32), previous.view(torch.int32))
                    for values in (confidence, vocabulary):
                        assert torch.equal(*values[:, :predictions].view(torch.int32))
                        assert values[1, predictions:].isnan().all()
            print("DSpark head inputs", requests, width, ordered, before, after, before / after)


def predict(library, embedding, head, inputs, projection, logits, tokens, output):
    from deepseek_indexer import kernel
    width, requests, vocabulary = logits.shape
    markov = kernel(library, "markov_bias", 4, 1)
    greedy = kernel(library, "select_greedy_tokens", 2, 2)
    confidence = kernel(library, "draft_prefix_confidence", 5, 2)
    for position in range(width):
        markov(embedding, head, logits[position], tokens[position], requests)
        greedy(logits[position], tokens[position + 1], requests, vocabulary)
    confidence(embedding, inputs, tokens, projection, output, requests, width)


def compare_prediction_heads(libraries, embedding, head, inputs, projection, source, anchors):
    import torch
    from cuda_graph import paired_replay
    from deepseek_mixing import recording
    requests = anchors.numel()
    logits = torch.empty((2, *source.shape), device="cuda")
    tokens = torch.full((2, 6, requests), -1, dtype=torch.int32, device="cuda")
    output = torch.full((2, requests, 5, 2), -1, dtype=torch.int32, device="cuda")
    tokens[:, 0] = anchors

    def build(index, graph):
        with recording(libraries[index], graph):
            predict(libraries[index], embedding, head, inputs, projection, logits[index, :width], tokens[index], output[index])

    for width in (1, 3, 5):
        with paired_replay(build, lambda: logits.copy_(source)) as (graphs, (before, after)):
            for values in (source, -source):
                logits.copy_(values)
                for replay in graphs:
                    replay()
                assert torch.equal(*logits.view(torch.int32)) and torch.equal(*tokens) and torch.equal(*output)
                assert torch.equal(tokens[1, 1:width + 1], logits[1, :width].argmax(2))
                assert (output[:, :, width:] == -1).all()
            print("DSpark prediction heads", requests, width, before, after, before / after)


def draft_groups(selected):
    import torch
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
                records[items[0] - 1][0] = (items[2] << 32) | items[3]
                for item in items[2:]:
                    records[item - 1][1] = item
    return torch.tensor(records, device=selected.device, dtype=torch.int64).T


def kernels(checkpoint, requests, baseline):
    import torch
    from deepseek_indexer import kernel
    torch.manual_seed(408)
    library = ctypes.CDLL(str(kernel_library().resolve()))
    rows = 5 * requests
    dispatch = kernel(library, "dispatch_draft_groups", 9, 1)
    inputs = torch.full((rows, 5120), torch.nan, device="cuda")
    begin = kernel(library, "prepare_draft_inputs", 7, 1)
    anchors = torch.randn((requests, 5120), device="cuda")
    noise = torch.randn(5120, device="cuda")
    metadata = torch.randint(129280, (requests, 3), dtype=torch.int64, device="cuda")
    first = torch.empty(requests, dtype=torch.int32, device="cuda")
    hidden = torch.empty((rows, 4, 5120), device="cuda")
    positions = torch.empty(5, requests, 2, dtype=torch.int64, device="cuda")
    begin(anchors, noise, metadata, first, hidden, inputs, positions, requests)
    assert torch.equal(positions[:, :, 0], metadata[:, 0].expand(5, -1))
    assert torch.equal(positions[:, :, 1], metadata[:, 1] + torch.arange(5, device="cuda")[:, None])
    assert torch.equal(first, metadata[:, 2])
    assert torch.equal(inputs[:requests], anchors)
    assert torch.equal(inputs[requests], noise)
    assert inputs[requests + 1:].isnan().all()
    assert torch.equal(hidden[:requests], anchors[:, None, :].expand_as(hidden[:requests]))
    assert torch.equal(hidden[requests:], noise.expand_as(hidden[requests:]))
    inputs.normal_()
    scores = torch.randn((rows, 128), device="cuda")
    bias = torch.randn(128, device="cuda")
    routes = torch.empty((rows, 3, 2), device="cuda")
    records = torch.empty((rows * 3 + 1, 3), dtype=torch.int64, device="cuda")
    indices = torch.empty((rows, 6), dtype=torch.int32, device="cuda")
    shared = torch.empty_like(inputs)
    routed = torch.empty_like(inputs, dtype=torch.bfloat16)
    dispatch(inputs, scores, bias, inputs, routes, records, indices, routed, shared, rows)
    probabilities = torch.nn.functional.softplus(scores).sqrt()
    selected = (probabilities + bias).topk(3, dim=1).indices.sort().values
    values = probabilities.gather(1, selected)
    assert torch.equal(routes[:, :, 0].long(), selected)
    torch.testing.assert_close(routes[:, :, 1], values / values.sum(1, keepdim=True) * 1.5)
    assert torch.equal(shared, routed.float())
    assert records[0, 0] == rows * 3 and (indices[:, 3:] == -1).all()
    assert torch.equal(indices[:, :3].flatten(), torch.arange(rows * 3, device="cuda"))
    assert torch.equal(records[1:, 0], inputs.data_ptr() + selected.flatten() * (3 * 2304 * 5120 * 17 // 32))
    extra, partners = draft_groups(selected)
    assert torch.equal(records[1:, 1], extra)
    coefficients = routes[:, :, 1].contiguous().view(torch.int32).flatten().long()
    assert torch.equal(records[1:, 2], coefficients | (partners << 32))
    verify_history(library, requests)
    verify_head_inputs(library, requests)
    if checkpoint:
        path = checkpoint / "model-00046-of-00048.safetensors"
        with path.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            tensors = json.loads(file.read(length))
        source = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)

        def weight(name):
            tensor = tensors[f"mtp.2.{name}.weight"]
            assert tensor["dtype"] == "BF16"
            start, end = tensor["data_offsets"]
            return source[8+length+start:8+length+end].view(torch.bfloat16).view(tensor["shape"]).cuda().float()

        embedding = weight("markov_head.embed")
        head = weight("markov_head.head")
        projection = weight("confidence_head.proj").flatten()
    else:
        embedding = torch.randn((129280, 256), device="cuda").bfloat16().float()
        head = (torch.randn_like(embedding) / 16).bfloat16().float()
        projection = (torch.randn(5376, device="cuda") / 64).bfloat16().float()
    tokens = torch.zeros((6, requests), device="cuda", dtype=torch.int32)
    tokens[0] = 128799 - torch.arange(requests, device="cuda")
    logits = torch.randn((5, requests, 129280), device="cuda")
    if baseline:
        compare_prediction_heads((baseline, library), embedding, head, inputs, projection, logits, tokens[0])
    expected = logits.clone()
    output = torch.empty((requests, 5, 2), dtype=torch.int32, device="cuda")
    predict(library, embedding, head, inputs, projection, logits, tokens, output)
    for index in range(5):
        previous = tokens[index]
        expected[index] += embedding[previous] @ head.T
        assert torch.equal(tokens[index + 1], expected[index].argmax(1))
    torch.testing.assert_close(logits, expected, atol=2e-4, rtol=2e-5)
    confidence = kernel(library, "draft_prefix_confidence", 5, 2)
    for width in range(1, 5):
        subset = torch.full_like(output, -1)
        confidence(embedding, inputs, tokens, projection, subset, requests, width)
        assert torch.equal(subset[:, :width], output[:, :width])
        assert (subset[:, width:] == -1).all()
    assert torch.equal(output[:, :, 0], tokens[1:].T)
    scores = output[:, :, 1].contiguous().view(torch.float32)
    features = torch.cat((inputs.view(5, requests, 5120), embedding[tokens[:-1]]), 2)
    reference = torch.sigmoid(features @ projection).T
    torch.testing.assert_close(scores, reference, atol=2e-5, rtol=2e-5)
    print("DSpark history, routing, Markov and confidence passed", requests,
          (logits - expected).abs().max().item(), (scores - reference).abs().max().item())


def verify(source):
    with tempfile.TemporaryDirectory(dir="target") as directory:
        root = Path(directory).resolve()
        store = root / "store"
        fixture(source, root)
        command = [sys.executable, "-m", "model.deepseek_v41", "dspark", str(store), str(root)]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as owner:
            try:
                report = json.loads(owner.stdout.readline())
                assert report["tensors"] == 2401 and report["device_bytes"] == 8069292936, report
                duplicate = subprocess.run(command, capture_output=True, text=True, timeout=60)
                assert duplicate.returncode != 0 and "already resident" in duplicate.stderr, duplicate
                for file in root.glob("*.safetensors"):
                    file.unlink()
                subprocess.run(["cargo", "test", "--release", "--locked", "--lib",
                                "nn::modules::transformer::deepseek::dspark::history::synthetic_checkpoint",
                                "--", "--ignored", "--exact", "--nocapture"],
                               env=dict(os.environ, DEEPX_INFER_BENCHMARK_STORE=str(store)), check=True)
            finally:
                owner.terminate()
                owner.wait(timeout=30)
            assert owner.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", type=Path)
    arguments = parser.parse_args()
    if arguments.fixture:
        verify(arguments.fixture)
    baseline = ctypes.CDLL(str(arguments.baseline.resolve())) if arguments.baseline else None
    for requests in (1, 2, 3, 4, 5, 7, 8, 9, 16, 32):
        kernels(arguments.checkpoint, requests, baseline)
