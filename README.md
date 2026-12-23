# deepx-infer

deepx-infer 用 Rust 调度模型推理，用 TileLang 和 CUDA 实现算子，通过 [KVSpace](https://github.com/array2d/kvspace) 共享模型权重、执行计划和会话缓存。

[查看推理性能对比](https://array2d.github.io/deepx-infer/)

## KVSpace 目录树

下图列出主要逻辑路径。花括号表示运行时填入的值，分支随模型和执行策略而变。设置 `DEEPX_INFER_PROJECTION_STORE` 时，推理进程可用独立的 KVSpace 保存执行计划。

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
    ├── owners/{session}
    ├── layers/values
    ├── compressed/{layer}/{segment}
    │   └── device/{pci_address}
    └── index/{layer}/{segment}
        └── device/{pci_address}
```

- **模型与权重**　`/model` 描述模型结构和张量。以 DeepSeek 的 `wq_b` 为例，形状和类型在 `/model/deepseek` 下，对应的权重数据页在 `/weights/deepseek` 下。
- **显存共享**　每个 xvalue 的 `attr.langtype` 标明数据类型。已发布的显存对象在 `body` 中保存 96 字节的跨进程句柄，读取进程将句柄映射为本进程地址。`/publications` 按发布者和分配记录反查对象路径。
- **执行计划**　`/cluster` 记录设备和拓扑，`/inference` 保存推理配置。`/strategy` 记录选用的设备、通信方式和内核，`/execution` 记录计算图参数和专家放置。
- **KV Cache**　`/sessions/{session}/prefixes` 列出会话引用的共享前缀。`/prefixes/{hash}` 的键由前一个摘要和本块 token 编号计算得出。普通分页缓存使用 `pages`，DeepSeek 索引缓存分别保存滑窗、压缩历史和索引键。完整段可在 `device/{pci_address}` 下发布显存句柄。
