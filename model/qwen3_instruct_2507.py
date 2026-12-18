import json
from . import dense_qwen, qwen3


def load(store, directory):
    configuration = json.loads((directory / "config.json").read_text())
    if configuration["rope_scaling"] is not None:
        raise ValueError("expected unscaled Qwen3 Instruct positions")
    description = qwen3.parameters(configuration)
    return dense_qwen.load(store, directory, description, qwen3.weights(directory, description, configuration))


if __name__ == "__main__":
    dense_qwen.main(load)
