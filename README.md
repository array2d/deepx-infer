# deepx-infer

deepx-infer schedules model inference in Rust, runs kernels written in TileLang and CUDA, and shares model weights, execution plans, and session caches through [KVSpace](https://github.com/array2d/kvspace).

[Compare inference benchmarks](https://array2d.github.io/deepx-infer/)

## Upgrading to KVSpace v0.3.48

Rebuild the loader and inference processes together. Load the model into a fresh store and keep the old files separate. [KVSpace v0.3.48](https://github.com/array2d/kvspace/releases/tag/v0.3.48) cannot open older key regions.

Deleting a GPU key releases its XValue and device memory before the call returns. An open mapping makes deletion fail with `EBUSY` and preserves the binding. Stop readers before publishers. Use `SIGTERM` or `SIGINT` so the publisher can finish serving release requests. A forced exit leaves bindings that a new publisher cannot reclaim.

## KVSpace directory tree

The tree shows the main logical paths. Braces mark values supplied at runtime. The available branches depend on the model and execution strategy. Set `DEEPX_INFER_PROJECTION_STORE` to keep the execution plan in a separate KVSpace store.

```text
/
├── loader/deepseek/
│   ├── source
│   └── experts/routed/
│       ├── weightbit
│       └── activitebit
├── model/
│   ├── config/
│   ├── weights/
│   ├── published
│   ├── tokenizer/vocabulary/terms
│   ├── limits/
│   │   ├── maximum_context_tokens
│   │   └── maximum_output_tokens
│   ├── deepseek/
│   │   ├── parameters/num_hidden_layers
│   │   ├── layers/{layer}/
│   │   │   └── attn/wq_b/weight/
│   │   │       ├── shape
│   │   │       ├── dtype
│   │   │       ├── shard
│   │   │       ├── offset
│   │   │       └── bytes
│   │   ├── program/experts/route/next
│   │   └── ready
│   └── engram/
│       ├── token_map
│       └── weights/
├── weights/
│   ├── {tensor}/{page}
│   └── deepseek/layers/{layer}/
│       └── attn/wq_b/weight/{page}
├── device/
│   ├── cuda/{pci_address}/kernels/plan/
│   ├── projections/{pci_address}
│   ├── blocks/{tensor}/
│   │   └── {first_row}/{rows}
│   └── deepseek/{pci_address}/
│       ├── attention/{rank}-{count}
│       ├── layers/{layer}/
│       │   └── experts/{start}-{end}
│       └── dspark
├── publications/{publisher}/
│   ├── blocks/{allocation}
│   └── values/{allocation}
├── cluster/nodes/{node}/
│   ├── devices/{device}/
│   │   ├── compute/capability
│   │   └── memory/bytes
│   └── topology/{device}/{peer}/
│       └── direct_access
├── inference/
│   ├── service/port
│   ├── chat/reasoning_effort
│   ├── generation/maximum_new_tokens
│   ├── batch/
│   │   ├── maximum_requests
│   │   ├── prefill_rows
│   │   └── decode_rows
│   ├── decoding/
│   │   ├── temperature
│   │   ├── top_p
│   │   └── speculative_tokens
│   ├── cache/reuse_prompt
│   └── device/attention/history/
│       └── bounded_replay
├── strategy/nodes/{node}/{family}/
│   ├── devices
│   ├── communication
│   └── kernels/{device}/image
├── execution/
│   ├── graphs/
│   │   ├── attention/history/
│   │   │   └── replay_rows
│   │   └── experts/routed/float4/e2m1/
│   │       └── tensor_core/
│   │           └── minimum_batch
│   └── experts/placement/stripe_devices
├── sessions/{session}/
│   ├── ready
│   ├── prefixes
│   └── cache/
│       ├── tokens
│       ├── pages/{page}/values
│       ├── window/{piece}
│       ├── compressed/{layer}/{segment}
│       └── index/{layer}/{segment}
└── prefixes/{hash}/
    ├── tokens
    ├── device
    ├── owners/{session}
    ├── layers/values
    ├── compressed/{layer}/{segment}
    │   └── device/{pci_address}
    └── index/{layer}/{segment}
        └── device/{pci_address}
```

- **Models and weights** — `/model` describes the model architecture and its tensors. For example, DeepSeek stores the shape and data type of `wq_b` under `/model/deepseek` and the corresponding weight pages under `/weights/deepseek`.
- **Shared GPU memory** — Each xvalue records its data type in `attr.langtype`. For a published GPU allocation, the `body` holds a 96-byte handle that each reader maps into its own address space. The `/publications` index maps publisher and allocation identifiers back to object paths.
- **Execution plans** — `/cluster` records devices and their topology. `/inference` holds runtime settings. `/strategy` records the selected devices, communication method, and kernels. `/execution` stores computation graph parameters and expert placement.
- **KV cache** — `/sessions/{session}/prefixes` lists the shared prefixes a session references. The engine computes `{hash}` in `/prefixes/{hash}` from the previous digest and the current block’s token IDs. The paged cache uses `pages`. DeepSeek’s indexed cache stores the sliding window, compressed history, and index keys separately. Complete segments can publish GPU memory handles under `device/{pci_address}`.
