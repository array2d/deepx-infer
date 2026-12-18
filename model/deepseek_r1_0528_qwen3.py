import json
import math
from . import dense_qwen, qwen3


def load(store, directory):
    configuration = json.loads((directory / "config.json").read_text())
    description = qwen3.parameters(configuration, template="DeepSeekReasoning")
    scaling = configuration["rope_scaling"]
    if scaling["rope_type"] != "yarn":
        raise ValueError("expected YaRN scaling")
    factor = scaling["factor"]
    rotations = scaling["original_max_position_embeddings"] / math.tau
    width = configuration["head_dim"] / (2 * math.log(configuration["rope_theta"]))
    start = math.floor(width * math.log(rotations / 32))
    stop = math.ceil(width * math.log(rotations))
    for index, frequency in enumerate(description["rotation_frequencies"]):
        fraction = min(1, max(0, (index - start) / (stop - start)))
        description["rotation_frequencies"][index] = frequency * (1 - fraction + fraction / factor)
    description["rotation_scale"] = scaling["attn_factor"] * (1 + 0.1 * math.log(factor))
    return dense_qwen.load(store, directory, description, qwen3.weights(directory, description, configuration))


if __name__ == "__main__":
    dense_qwen.main(load)
