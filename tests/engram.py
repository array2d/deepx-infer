import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from tokenizers import Tokenizer


class Vocabulary:
    def __init__(self, path):
        self.backend_tokenizer = Tokenizer.from_file(str(path))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size()


def reference_rows(parameters, vocabulary, tokens, step):
    layout = EngramLayout.from_args(parameters)
    state = NgramHashState(parameters, layout, vocabulary)
    positions = []
    for start in range(0, len(tokens), step):
        inputs = torch.tensor([tokens[start:start + step]])
        positions.extend(state(inputs, start)[0].tolist())
    return positions


def verify_tables(directory, store, tokens, positions):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    output = subprocess.check_output([binary, "lookup-engram", store, json.dumps(tokens)])
    results = [json.loads(line) for line in output.splitlines()]
    assert len(results) == 2 * len(tokens)
    for number, layer in enumerate([1, 14]):
        name = f"layers.{layer}.engram.embed"
        with safe_open(directory / index[name + ".weight"], framework="pt", device="cpu") as archive:
            weight = archive.get_slice(name + ".weight")
            scale = archive.get_slice(name + ".scale")
            for position, result in zip(positions, results[number::2], strict=True):
                assert result["layer"] == layer and result["rows"] == position[number]
                digest = hashlib.sha256()
                for row in position[number]:
                    values = weight[row:row + 1].float().reshape(8, 32)
                    factors = scale[row:row + 1].float().reshape(8, 1)
                    digest.update((values * factors).bfloat16().view(torch.uint8).numpy().tobytes())
                assert digest.hexdigest() == result["sha256"]


parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--store", type=Path)
arguments = parser.parse_args()
inference = arguments.model / "inference"
sys.path.insert(0, str(inference))
from engram import EngramLayout, NgramHashState

binary = Path("target/release/deepx-infer")
tokenizer = arguments.model / "tokenizer.json"
vocabulary = Vocabulary(tokenizer)
configuration = json.loads((inference / "config.json").read_text())
parameters = SimpleNamespace(**configuration)
parameters.max_batch_size = 1
parameters.max_seq_len = 256
for tokens in [list(range(100, 106)), [42] * 6, [0, 1, 2, 3, 10, 11, 9077, 23842, 119991, 123601]]:
    positions = json.loads(subprocess.check_output([sys.executable, "-m", "model.deepseek_v41", "engram-rows", tokenizer, json.dumps(tokens)]))
    for step in [len(tokens), 3, 1]:
        assert positions == reference_rows(parameters, vocabulary, tokens, step)
    if arguments.store:
        verify_tables(arguments.model, arguments.store, tokens, positions)
    print("tokens", len(tokens), "rows", len(tokens) * 48, "verified_embeddings", bool(arguments.store))
