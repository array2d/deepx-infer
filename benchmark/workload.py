from hashlib import sha256
from struct import pack


def token_sha256(tokens):
    return sha256(pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def ordered_input_sha256(input_digests):
    ordered = sha256()
    for digest in input_digests:
        ordered.update(_digest(digest))
    return ordered.hexdigest()


def _digest(value):
    raw = bytes.fromhex(value)
    if len(raw) != 32:
        raise ValueError("expected SHA-256 digest")
    return raw


def workload_sha256(task_type, ordered_inputs, concurrency, requests, input_tokens, output_tokens,
                    temperature, top_p, seed, prefix_reuse, *, top_k=-1, presence_penalty=0.0,
                    frequency_penalty=0.0, repetition_penalty=1.0, grammar=""):
    parameters = pack("<4Q2dQ?q3d", concurrency, requests, input_tokens, output_tokens, temperature,
                      top_p, seed, prefix_reuse, top_k, presence_penalty, frequency_penalty, repetition_penalty)
    return sha256(task_type.encode() + b"\0" + _digest(ordered_inputs) + parameters + grammar.encode()).hexdigest()
