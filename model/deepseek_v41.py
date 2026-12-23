import argparse
import json
from pathlib import Path
import signal
from .modelloader import publication, publish


def load(store, directory, complete=True, *, maximum_context_tokens=None, maximum_output_tokens=None,
         weightbit=None, activitebit=None):
    if (weightbit, activitebit) not in ((None, None), (4, 16)):
        raise ValueError("routed experts require --weightbit=4 and --activitebit=16 together")
    limits = None
    configuration = json.loads((directory / "config.json").read_text())
    if configuration["model_type"] != "deepseek_v41" or configuration["quantization_config"]["expert_dtype"] != "fp4":
        raise ValueError("expected DeepSeek V4.1 with four-bit experts")
    parameters = configuration["text_config"]
    expected = dict(vocab_size=129280, num_attention_heads=64, num_key_value_heads=1, head_dim=512,
                    qk_rope_head_dim=64, q_lora_rank=1280, o_lora_rank=1024, o_groups=8,
                    sliding_window=128, compress_ratios=[0] * 2 + [2] * 18 + [1] * 20,
                    kv_source_layer_ids=[2, 8, 14, 20], index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
                    candidate_source_layer_id=20, index_n_heads=32, index_head_dim=128,
                    index_topk=512, candidate_block_size=8,
                    candidate_topk_blocks=2048, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
                    engram_layer_ids=[1, 14], engram_pad_token_id=2, rms_norm_eps=1e-20,
                    rope_theta=10000, compress_rope_theta=160000,
                    rope_scaling=dict(rope_type="yarn", factor=16, beta_fast=32, beta_slow=1,
                                      original_max_position_embeddings=65536))
    if complete:
        if configuration["eos_token_id"] != 1 or configuration["bos_token_id"] != 0:
            raise ValueError("unexpected sentence boundaries")
        for key, value in expected.items():
            actual = parameters[key][:40] if key == "compress_ratios" else parameters[key]
            if actual != value:
                raise ValueError(f"unsupported DeepSeek text configuration {key}")
        limits = dict(maximum_context_tokens=maximum_context_tokens, maximum_output_tokens=maximum_output_tokens)
    precision = {} if weightbit is None else dict(weightbit=weightbit, activitebit=activitebit)
    return publish("deepseek_v41", store=store, directory=directory, parameters=parameters, limits=limits, **precision)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("text", "experts", "engram", "dspark"):
        model = commands.add_parser(name, allow_abbrev=False)
        model.add_argument("store", type=Path)
        model.add_argument("directory", type=Path)
        if name in ("text", "experts"):
            model.add_argument("--weightbit", "--w", type=int, choices=[4],
                               help="use native FP4 routed weights with --activitebit=16")
            model.add_argument("--activitebit", "--a", type=int, choices=[16],
                               help="keep routed activations in BF16 with --weightbit=4")
        if name == "text":
            model.add_argument("--maximum-context-tokens", type=int)
            model.add_argument("--maximum-output-tokens", type=int)
    rows = commands.add_parser("engram-rows")
    rows.add_argument("tokenizer", type=Path)
    rows.add_argument("tokens", type=json.loads)
    for name in ("attention", "indexer"):
        commands.add_parser(name).add_argument("store", type=Path)
    resident = commands.add_parser("resident")
    resident.add_argument("store", type=Path)
    resident.add_argument("layer", type=int, nargs="?")
    arguments = parser.parse_args()
    match arguments.command:
        case "resident" | "attention" | "indexer" | "dspark":
            if arguments.command == "dspark":
                parameters = json.loads((arguments.directory / "config.json").read_text())["text_config"]
                expected = dict(num_nextn_predict_layers=3, dspark_block_size=5, dspark_noise_token_id=128799,
                                dspark_target_layer_ids=[37, 38, 39], dspark_markov_rank=256,
                                dspark_n_routed_experts=128, dspark_num_experts_per_tok=3,
                                sliding_window=128, vocab_size=129280)
                for key, value in expected.items():
                    if parameters[key] != value:
                        raise ValueError(f"unsupported DSpark configuration {key}")
            shutdown = {signal.SIGINT, signal.SIGTERM}
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            signal.pthread_sigmask(signal.SIG_BLOCK, shutdown)
            fields = vars(arguments).copy()
            with publication(fields.pop("command"), **fields) as result:
                print(json.dumps(result), flush=True)
                signal.sigwait(shutdown)
            return
        case "engram-rows":
            result = publish("engram_rows", tokenizer=arguments.tokenizer, tokens=arguments.tokens)
        case "engram":
            result = publish("engram", store=arguments.store, directory=arguments.directory)
        case "text" | "experts":
            fields = vars(arguments).copy()
            complete = fields.pop("command") == "text"
            if (arguments.weightbit is None) != (arguments.activitebit is None):
                parser.error("--weightbit=4 and --activitebit=16 must be set together")
            result = load(**fields, complete=complete)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
