# Inkstone

Inkstone 是基于 Jade 文本推理流程重写的单请求引擎。Rust 控制模型、采样、会话和本地聊天服务。TileLang 在构建时生成 CUDA 投影和分组查询注意力内核。服务运行时不启动 Python。

## 代码组织

- `src/catalog.rs` 负责发布和加载。先校验模型参数、张量形状和分词器，完成写入后再发布。
- `src/weight/` 把 SafeTensors 和 GGUF 文件映射成相同的张量目录，按行分页和解码。
- `src/storage/` 封装 KVSpace 映射、会话锁、缓存页与检查点。
- `src/model/` 定义前向计算和输出投影。Qwen2 和 Qwen4 各自声明上下文长度、停止词元、缓存策略和聊天模板。Qwen4 的稀疏选块和递归状态计算放在对应模型目录下。
- `src/computation/` 管理显存与算子调用。`tilelang_kernels/projection_attention.py` 生成投影和注意力内核，支持的头宽由生成器统一声明。
- `src/inference/` 负责预填充、解码和采样。`src/service.rs` 处理本地聊天协议，命令行入口在 `src/main.rs`。

## 构建

在目标 NVIDIA 机器上构建。需要 Linux、Rust 1.92、CUDA Toolkit 12.9、Python 3.10 及已编译的 KVSpace 动态库。构建使用 `-arch=native`，切换显卡架构后重新生成内核。Ubuntu 验收使用 KVSpace 的 `workspace/value-release` 工作区和它锁定的两个分配器头文件。不同 KVSpace 布局不要混用同一个存储目录。

```bash
python3 -m pip install tilelang==0.1.16
export CUDA_HOME=/usr/local/cuda
export KVSPACE_LIBRARY="$(realpath ../kvspace/build)"
make build
make test
```

`KVSPACE_LIBRARY` 指向含 `libkvspace.so` 的目录。构建会把库目录写入可执行文件的运行时搜索路径，移动项目后需要重新构建。已配置的 Ubuntu 测试机可在仓库根目录执行 `source target/environment.sh` 后运行 `make`。该机的测试工具链也放在 `target/` 中。

## Qwen2.5

权重目录应包含 `config.json`、`tokenizer.json` 和单文件 `model.safetensors`，使用 float16/e8m7（bfloat16）权重、标准分组查询注意力和 SiLU 激活。支持的头宽为 64、128、256。仅对受信任的本地模型和存储目录运行。

```bash
model="$HOME/model/Qwen/Qwen2.5-0.5B-Instruct"
binary=target/release/inkstone
store=target/qwen2-shared
"$binary" publish "$store" "$model"
"$binary" generate "$store" example 12 'The capital of France is'
"$binary" release-session "$store" example
"$binary" serve "$store" 8087
```

`publish` 对全新的目录执行一次。之后可在另一进程直接执行 `generate` 或 `serve`。命令行输入原始提示词，输出包含生成的词元编号、文本、命中前缀长度、停止状态和解码速度。生成词元不足两个时，`decode_tokens_per_second` 为 `null`。服务只监听本机，按顺序执行请求。

```bash
curl -N http://127.0.0.1:8087/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","session":"example","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32,"stream":true}'
```

服务提供 `/health`、`/v1/models` 和文本版 `/v1/chat/completions`。每次传入完整消息列表。可用 `system`、`user`、`assistant` 三种角色。默认贪心解码。随机采样通过正数 `temperature` 开启，支持 `top_k`、`top_p` 和 `seed`。会话名使用字母、数字、下划线或连字符，默认 `default`。

## Jade 的 Qwen4-35B-A3B

```bash
binary=target/release/inkstone
"$binary" publish-jade target/qwen4-shared /path/to/jade/ref/tokenizer.json \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
"$binary" generate target/qwen4-shared first 8 'Hello'
```

该路径按 Jade 的 40 层结构实现。含四路残差、历史词元嵌入、门控 DeltaNet、局部旋转位置编码、每四行合并一次的稀疏索引、八个路由专家和一个共享专家。聊天模板关闭思考。原生保留 GGUF 量化字节，按需在主机解量化，再分批送入显卡投影。此路径优先控制显存占用，主机解量化和传输会限制速度。

## 权重与会话的所有权

- 一个存储目录只发布一个模型。权重在 `/weights/`，配置和分词器在 `/model/`。目录锁串行化发布，最后创建 `/model/published`。发布后禁止原地换权重。
- 模型目录沿用提交 `728ba21` 的权重布局。会话的缓存键和提交标记已更改，旧会话首次访问从头计算。升级前停止使用旧程序的写入进程，避免新旧进程交替修改同一会话。
- 两种格式都按完整行分成每页最多 64 MiB 的值，键为 `/weights/<name>/<page>`。Qwen2 在每个进程的显存中保存独立的 float32/e8m23 权重副本。共享存储使用 KVSpace 的文件映射，稀疏文件的逻辑长度可能远大于实际占用，用 `du -sh` 查看实际用量。
- 每层缓存页包含 128 个词元，每行先存键向量 K，再存值向量 V。主机共享内存由 KVSpace 管理，显存由各推理进程独立分配。Rust 只在一次存储调用的借用期内使用值地址。
- 一个存储目录是一个信任边界。目录内的 Qwen2 会话自动共享完整前缀页，命中量和延迟会透露前缀是否存在。需要隔离的用户应使用不同存储目录。仅使用本程序的锁协议写入。
- Qwen4 的递归矩阵、卷积历史、稀疏索引和注意力缓存一起提交，只在完整检查点匹配时恢复。该路径保留会话私有页。超过 512 个完整块时，注意力选取分数最高的 512 块，加上末尾未满四行的部分。

## Qwen2 跨会话前缀共享

同一模型目录下，两个不同会话只要前 128 个词元一致，就能复用第一页。要为首个输出计算分布，推理会保留最后一个输入词元，所以 129 个输入词元才可能跨会话命中完整第一页。较短的前缀仍可在原会话内复用。

```mermaid
flowchart TD
    A["会话 A · 词元编号"] --> H["前一页摘要 + 本页 128 个词元 → SHA-256"]
    B["会话 B · 词元编号"] --> H
    H --> P["KVSpace 共享键 /prefixes/摘要/layers/层号"]
    P --> V["一个值存放 128 行 K 和 V"]
    V --> GA["进程 A 显存"]
    V --> GB["进程 B 显存"]
    TA["会话 A 私有尾页"] --> GA
    TB["会话 B 私有尾页"] --> GB
```

首个父摘要是 32 个零字节。每页依次按小端序追加 128 个无符号 32 位词元编号，计算 SHA-256。下一页使用前一页的 32 字节摘要。存储键使用 64 个小写十六进制字符，无须拼入原文。即使本页词元相同，前面的上下文也参与寻址。

- `/prefixes/<hash>/layers/<layer>` 存放只读的分层数据。`/prefixes/<hash>/tokens` 在所有层写入后发布，命中时再核对该页的词元。
- `/sessions/<name>/prefixes` 按顺序记录共享页摘要，`/prefixes/<hash>/owners/<name>` 登记持有会话。会话释放或改写时撤销引用，最后一个引用离开时回收整页。
- `/sessions/<name>/cache/pages/<page>/<layer>` 保存计算中的私有页。首次提交时完整页复制到共享区并移除私有副本，已有相同页时直接使用已发布的数据。未满页的尾部保持私有。在共享页中途分歧时，原会话先复制该页到私有区，再从分歧处覆盖。
- 前缀发布、查找和引用变更受同一把跨进程锁保护。推理计算不持有这把锁。会话锁覆盖恢复、计算和提交。中断后丢弃未提交的私有数据，可以继续匹配其他会话持有的完整页。缺失必需的层页会报错。

```bash
binary=target/release/inkstone
store=target/qwen2-shared
prefix=$(python3 -c 'print(" hello" * 130)')
"$binary" generate "$store" first 12 "$prefix world"
"$binary" generate "$store" second 12 "$prefix world"
"$binary" release-session "$store" first
"$binary" generate "$store" second 12 "$prefix world"
"$binary" release-session "$store" second
```

`fork-session STORE SOURCE DESTINATION` 可显式继承完整检查点。源和目标按名字典序加锁。目标必须没有已提交的检查点。Qwen2 完整页只增加引用，私有尾页和词元历史通过 `kvspaceCpdir` 复制。Qwen4 同时复制递归状态和索引。目标完成后写入 `/sessions/<name>/ready`。

命令行的 `cached` 是跳过前向计算的词元总数，包含从共享区恢复的 `key_value_cache.shared_tokens`。后者也包括同名会话再次读取的共享页。`published_pages` 统计新发布的完整逻辑页数。`restored_pages`、`restored_bytes`、`written_rows` 和 `page_allocation_calls` 分别统计恢复页数、上传字节、写入行数和可写页申请次数，按注意力层累加。非流式聊天响应在 `usage.prompt_tokens_details` 下提供这些统计。

## 验证与边界

```bash
python3 -m pip install transformers==4.48.3
make verify MODEL_DIRECTORY="$HOME/model/Qwen/Qwen2.5-0.5B-Instruct"
make verify-cache MODEL_DIRECTORY="$HOME/model/Qwen/Qwen2.5-0.5B-Instruct"
make verify-cache MODEL_DIRECTORY="$HOME/model/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
```

`tests/qwen2_generation.py` 使用独立临时存储，比较 Transformers float32 贪心解码和 Rust 输出的逐个词元编号，同时测试跨进程恢复、并发同名会话、会话释放和聊天接口。真实小模型的数值验证与 Qwen4 的结构验证分开记录。

尚未验证真实 Qwen4-35B 权重的端到端数值、长上下文质量和吞吐量。当前按词元执行提示词预填充，没有移植 Jade 的并行预填充、推测解码、图像输入、工具调用和完整服务协议。没有沿用原项目的性能数字。

### Ubuntu 实测

在 Ubuntu 22.04、GeForce RTX 2060 12 GB、CUDA 12.9 上通过十四项 Rust 测试。Qwen2.5-0.5B-Instruct 权重文件的 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。对照采用 Transformers 4.48.3，双方均关闭采样和重复惩罚。

按输入词元数递增排列。缓存命中数取相同输入在新进程中的第二次执行。

| 输入词元数 ↑ | 提示词 | 生成结果 | 缓存命中 |
| ---: | --- | --- | ---: |
| 40 | 询问中国首都 | 北京，含停止符共 2 个词元，与对照一致 | 39 |
| 41 | 询问法国首都 | Paris，含停止符共 2 个词元，与对照一致 | 40 |
| 131 | 重复 hello 后接 world | 12 个词元全部与对照一致 | 130 |

### 跨进程缓存复用

`make verify-cache` 使用 131 个输入词元生成 12 个词元，每次请求启动独立进程。每轮先冷启动，再用不同会话重复请求，释放第一个会话后重新使用第二个会话。每轮结束释放全部引用。表中耗时为三轮中位数，按冷启动与不同会话的耗时比降序排列。从分词开始计时到采样首词元为止，包含锁等待和显存上传，排除进程启动、权重加载及生成结束后的发布工作。

| 模型 | 跨会话首词元加速倍数 ↓ | 无缓存（毫秒） | 不同会话命中 128 个词元（毫秒） | 同名会话命中 130 个词元（毫秒） |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-R1-Distill-Qwen-1.5B | 35.13 | 3314.33 | 94.35 | 36.25 |
| Qwen2.5-0.5B-Instruct | 31.61 | 1391.35 | 44.01 | 17.95 |

两款模型三种情形的输出逐词元一致。不同会话各命中一整页，1.5B 从 28 层上传 7 MiB，0.5B 从 24 层上传 3 MiB。相同前缀只保留一份主机数据。另有测试核对独立连接读到的值偏移、分叉与改写隔离、最后一次释放、缺页错误和跨页注意力数值。

### 解码吞吐量

在同一张 GeForce RTX 2060 12 GB 上用 `tests/decode_throughput.py` 测量。每轮新建会话，输入 162 个词元，贪心生成 128 个词元，完成后释放该会话，确保下一轮没有共享前缀。首个词元采样后开始计时，用后续 127 个词元计算速度。加载、提示词预填充和首个词元的耗时均不计入。按三轮解码速度中位数降序排列。

| 模型 | 解码中位数 ↓（词元/秒） | 三轮范围（词元/秒） |
| --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 59.21 | 59.20–59.24 |
| DeepSeek-R1-Distill-Qwen-1.5B | 29.73 | 29.69–29.97 |

1.5B 的命令行验证使用模型自己的聊天提示词和一组跨页输入。三组分别生成 112、192 和 12 个词元，与先前保存的参考输出逐个一致。聊天服务使用 Qwen 模板。

```bash
python3 tests/decode_throughput.py "$HOME/model/Qwen/Qwen2.5-0.5B-Instruct"
python3 tests/decode_throughput.py "$HOME/model/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
```

### Qwen4 结构验证

Qwen4 的结构测试使用 Jade 所选 UD-Q4_K_XL 两片的原始目录和零填充张量。共 912 个张量，验证了加载、40 层前向和后续进程恢复。测试需要至少 40 GiB 可用临时磁盘空间。参数依次为原分词器、第一片、第二片，分片只读取开头 11,006,560 和 192 字节。

```bash
python3 tests/qwen4_layout.py /path/to/tokenizer.json /path/to/first.gguf /path/to/second.gguf
```

### 重构前的单请求吞吐量（b1c007a）

以下历史数据采用常驻进程和预热，当前测速脚本每轮启动新进程，两组结果不能直接用于判定重构带来的性能变化。

在同一张 RTX 2060 12 GB 上使用发布构建和贪心解码。输入为 1 到 43 的十进制整数，用逗号和空格分隔，末尾追加逗号。两种分词器均得到 162 个输入词元。每个模型加载一次，预热一次，然后用三个独立会话各生成 128 个词元，前缀缓存命中数均为零。下表取三轮中位数，按解码速度降序排列。

| 模型 | 解码 token/s ↓ | 预填充 token/s | 首词元耗时（秒） | 含预填充的输出 token/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 59.72 | 91.87 | 1.77 | 32.87 |
| DeepSeek-R1-Distill-Qwen-1.5B | 29.95 | 38.97 | 4.16 | 15.23 |

计时在临时副本的 Rust 推理循环内完成。预填充计入前 161 个输入词元，最后一个输入词元用于生成首个输出。解码速度用后续 127 个词元除以首个到最后一个输出的时间。首词元耗时从请求开始算起。整次请求的输出速度包含分词、会话初始化、预填充、解码和缓存提交，所有列均排除模型加载及网络传输。
