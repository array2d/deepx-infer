import json
from . import dense_qwen


def load(store, directory):
    configuration = json.loads((directory / "config.json").read_text())
    if configuration["model_type"] != "qwen2":
        raise ValueError("expected Qwen2")
    width, remainder = divmod(configuration["hidden_size"], configuration["num_attention_heads"])
    if remainder:
        raise ValueError("invalid attention width")
    description = dense_qwen.parameters(configuration, width, "Bias", "DenseQwen",
                                        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    weights = dict(format="safetensors", path=directory / "model.safetensors")
    return dense_qwen.load(store, directory, description, weights)


if __name__ == "__main__":
    dense_qwen.main(load)
