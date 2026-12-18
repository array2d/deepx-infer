import argparse
import json
from pathlib import Path
from .modelloader import publish


def parameters(configuration, head_width, attention, template, system_prompt="", assistant_prefix=""):
    if configuration["hidden_act"] != "silu" or configuration["use_sliding_window"]:
        raise ValueError("expected dense attention and SiLU")
    return dict(
        attention=attention,
        hidden_size=configuration["hidden_size"],
        intermediate_size=configuration["intermediate_size"],
        hidden_layers=configuration["num_hidden_layers"],
        attention_heads=configuration["num_attention_heads"],
        key_value_heads=configuration["num_key_value_heads"],
        vocabulary_size=configuration["vocab_size"],
        normalization_epsilon=configuration["rms_norm_eps"],
        rotation_frequencies=[configuration["rope_theta"] ** (-index / head_width)
                              for index in range(0, head_width, 2)],
        rotation_scale=1.0,
        tie_word_embeddings=configuration["tie_word_embeddings"],
        maximum_positions=configuration["max_position_embeddings"],
        beginning_token=configuration["bos_token_id"],
        end_token=configuration["eos_token_id"],
        template=template,
        system_prompt=system_prompt,
        assistant_prefix=assistant_prefix,
    )


def load(store, directory, description, weights):
    return publish("dense_qwen", store=store, parameters=description, weights=weights,
                   tokenizer=directory / "tokenizer.json")


def main(loader):
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(loader(arguments.store, arguments.directory)))
