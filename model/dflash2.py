import argparse
import json
from pathlib import Path
from . import dense_qwen, qwen3


def load(store, directory, draft):
    target = json.loads((directory / "config.json").read_text())
    companion = json.loads((draft / "config.json").read_text())
    layers = companion["transformer_layer_config"]
    expected = dict(architectures=["DFlash2DraftModel"], block_size=8, conv_group_size=16,
                    conv_kernel_size=2, selector_rank=256, selector_top_k=16,
                    sample_from_anchor=False, sliding_window_non_causal=True,
                    draft_vocab_size=151936, speculators_model_type="dflash2")
    dimensions = dict(hidden_size=4096, intermediate_size=12288, num_attention_heads=32,
                      num_key_value_heads=8, head_dim=128, vocab_size=151936, rms_norm_eps=1e-6)
    if companion["speculators_config"]["verifier"]["name_or_path"] != "Qwen/Qwen3-8B":
        raise ValueError("expected Qwen3-8B verifier")
    if any(companion[name] != value for name, value in expected.items()):
        raise ValueError("unsupported DFlash2 architecture")
    if any(layers[name] != value or target[name] != value for name, value in dimensions.items()):
        raise ValueError("DFlash2 dimensions disagree with Qwen3-8B")
    if (target["num_hidden_layers"] != 36 or target["rope_scaling"] is not None
            or layers["num_hidden_layers"] != 5 or layers["sliding_window"] != 2048
            or layers["rope_parameters"]["rope_theta"] != target["rope_theta"]
            or layers["layer_types"] != ["sliding_attention"] * 5):
        raise ValueError("unsupported DFlash2 layer layout")
    description = qwen3.parameters(target, assistant_prefix="<think>\n\n</think>\n\n")
    description["draft"] = dict(layers=companion["aux_hidden_state_layer_ids"], mask=companion["mask_token_id"])
    weights = qwen3.weights(directory, description, target)
    return dense_qwen.load(store, directory, description, dict(weights, draft=draft / "model.safetensors"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("draft", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(load(arguments.store, arguments.directory, arguments.draft)))
