import argparse
from pathlib import Path
from .modelloader import publish


def load(store, tokenizer, shards):
    metadata = publish("gguf_metadata", shards=shards)
    expected = {
        "embedding_length": 2048,
        "expert_count": 256,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": 256,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 256,
        "ssm.state_size": 128,
        "expert_used_count": 8,
    }
    for key, value in expected.items():
        if metadata[f"qwen4exp.{key}"] != [value]:
            raise ValueError(f"expected Qwen4-35B-A3B {key}")
    parameters = dict(
        recurrent=list(map(bool, metadata["qwen4exp.attention.recurrent_layers"][:40])),
        multipliers=metadata["qwen4exp.ple.layer_multipliers"],
        sizes=metadata["qwen4exp.ple.head_vocab_sizes"],
        offsets=metadata["qwen4exp.ple.head_offsets"],
        end=metadata["qwen4exp.ple.eos_token_id"][0],
    )
    return publish("qwen4", store=store, tokenizer=tokenizer, shards=shards, parameters=parameters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    print(load(**vars(parser.parse_args())))
