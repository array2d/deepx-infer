import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from accelerate import init_empty_weights
import gguf
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM


def reference(directory):
    configuration = Qwen3Config.from_pretrained(directory, local_files_only=True)
    configuration._attn_implementation = "eager"
    with init_empty_weights():
        model = Qwen3ForCausalLM(configuration)
    path, = directory.glob("*Q8_0.gguf")
    tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(path).tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, configuration.num_hidden_layers)
    state = {}
    for name in model.state_dict():
        if configuration.tie_word_embeddings and name == "lm_head.weight":
            state[name] = state["model.embed_tokens.weight"]
            continue
        tensor = tensors[names.get_name(name, try_suffixes=(".weight",))]
        state[name] = torch.tensor(gguf.dequantize(tensor.data, tensor.tensor_type))
    model.load_state_dict(state, assign=True)
    return model.eval()


@torch.inference_mode()
def verify():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--loader", default="qwen3")
    arguments = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(arguments.model, local_files_only=True)
    with TemporaryDirectory(dir="target") as store:
        command = [sys.executable, "-m", f"model.{arguments.loader}", store, arguments.model]
        subprocess.run(command, check=True)
        repeated = subprocess.run(command, capture_output=True)
        assert repeated.returncode and b"immutable" in repeated.stderr
        model = reference(arguments.model)
        for index, question in enumerate(("What is 17 + 25? Output a single number.", "中国的首都是哪里？请只回答城市名。")):
            prompt = tokenizer.apply_chat_template(
                [dict(role="user", content=question)], tokenize=False, enable_thinking=False, add_generation_prompt=True
            )
            result = json.loads(subprocess.check_output([
                "target/release/deepx-infer", "generate", store, str(index), "16", prompt
            ]))
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            assert len(tokens) == result["prompt_tokens"]
            inputs = torch.tensor([tokens + result["tokens"][:-1]])
            logits = model(inputs, use_cache=False).logits[0, len(tokens) - 1:]
            expected = logits.argmax(dim=-1).tolist()
            assert result["tokens"] == expected, (result["tokens"], expected)
            print(arguments.model.name, question, len(expected), "tokens matched", flush=True)


if __name__ == "__main__":
    verify()
