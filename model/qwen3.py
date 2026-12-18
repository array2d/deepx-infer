import json
import struct
from .modelloader import publish
from . import dense_qwen


def parameters(configuration, template="DenseQwen", assistant_prefix=""):
    if configuration["model_type"] != "qwen3" or configuration["attention_bias"]:
        raise ValueError("expected Qwen3 without attention bias")
    return dense_qwen.parameters(configuration, configuration["head_dim"], "HeadNormalization",
                                 template, assistant_prefix=assistant_prefix)


def weights(directory, description, configuration):
    names = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}
    if not description["tie_word_embeddings"]:
        names["output.weight"] = "lm_head.weight"
    fields = {
        "attn_norm": "input_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        "ffn_norm": "post_attention_layernorm",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
    }
    for layer in range(description["hidden_layers"]):
        for source, target in fields.items():
            names[f"blk.{layer}.{source}.weight"] = f"model.layers.{layer}.{target}.weight"
    path, = directory.glob("*Q8_0.gguf")
    metadata = publish("gguf_metadata", shards=[path])
    expected = {
        "block_count": description["hidden_layers"],
        "context_length": description["maximum_positions"],
        "attention.head_count": description["attention_heads"],
        "attention.head_count_kv": description["key_value_heads"],
        "attention.key_length": len(description["rotation_frequencies"]) * 2,
        "rope.freq_base": struct.unpack("<I", struct.pack("<f", configuration["rope_theta"]))[0],
    }
    for key, value in expected.items():
        if metadata[f"qwen3.{key}"] != [value]:
            raise ValueError(f"configuration disagrees with GGUF {key}")
    return dict(format="quantized8", path=path, names=names)


def load(store, directory):
    configuration = json.loads((directory / "config.json").read_text())
    if configuration["rope_scaling"] is not None:
        raise ValueError("expected unscaled Qwen3 positions")
    description = parameters(configuration, assistant_prefix="<think>\n\n</think>\n\n")
    return dense_qwen.load(store, directory, description, weights(directory, description, configuration))


if __name__ == "__main__":
    dense_qwen.main(load)
