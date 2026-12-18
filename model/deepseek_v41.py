import argparse
import json
from pathlib import Path
import sys
from .modelloader import publication, publish


def load(store, directory, complete=True):
    configuration = json.loads((directory / "config.json").read_text())
    if configuration["model_type"] != "deepseek_v41" or configuration["quantization_config"]["expert_dtype"] != "fp4":
        raise ValueError("expected DeepSeek V4.1 with four-bit experts")
    return publish("deepseek_v41", store=store, directory=directory,
                   parameters=configuration["text_config"], complete=complete)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("text", "experts", "engram"):
        model = commands.add_parser(name)
        model.add_argument("store", type=Path)
        model.add_argument("directory", type=Path)
    rows = commands.add_parser("engram-rows")
    rows.add_argument("tokenizer", type=Path)
    rows.add_argument("tokens", type=json.loads)
    resident = commands.add_parser("resident")
    resident.add_argument("store", type=Path)
    resident.add_argument("layer", type=int, nargs="?")
    arguments = parser.parse_args()
    match arguments.command:
        case "resident":
            with publication("resident", store=arguments.store, layer=arguments.layer) as result:
                print(json.dumps(result), flush=True)
                sys.stdin.readline()
            return
        case "engram-rows":
            result = publish("engram_rows", tokenizer=arguments.tokenizer, tokens=arguments.tokens)
        case "engram":
            result = publish("engram", store=arguments.store, directory=arguments.directory)
        case "text" | "experts":
            result = load(arguments.store, arguments.directory, complete=arguments.command == "text")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
