# 架构原则

1. 坚持零拷贝（0-copy）。编译时检查所有从设备到主机（Device to Host，D2H）的数据传输调用和所有 `memcpy` 调用，逐处告警。
2. KVSpace 的每个 `xvalue` 都必须在 `attr` 中设置 `langtype`，其值必须准确描述 `body` 的实际数据类型。禁止使用 JSON 存储数据。

## DeepSeek-V4.1-Flash 路由专家精度

加载时可为主模型的路由专家选择原生 MXFP4 权重和 BF16 激活。先从同一提交构建 Rust 加载器、推理程序和 SM80 动态库。用新的 KVSpace 目录执行以下任一命令，两个示例各用一个独立目录。

```bash
python3 -m model.deepseek_v41 text "$TEXT_STORE" "$MODEL" --weightbit=4 --activitebit=16
python3 -m model.deepseek_v41 experts "$EXPERT_STORE" "$MODEL" --w=4 --a=16
```

- 全称和短写等效。当前仅支持同时给出 4 和 16，或同时省略。省略时沿用 checkpoint 的动态 FP8 激活舍入。旧 STORE 缺少这两个键时也沿用原策略。
- 模型必须已有 FP4 路由专家，每字节两个 E2M1 值，每 32 个值共用一个 UE8M0 缩放因子。加载器逐层检查权重和缩放因子。切换后沿用原始分片和位置，跳过路由输入与门控输出的模拟 FP8 舍入。共享专家、注意力、路由器、DSpark 以及批量分块阈值保持原设定。所有参与设备都需要支持 BF16。
- 两个值分别写入 `/loader/deepseek/experts/routed/weightbit` 与 `/loader/deepseek/experts/routed/activitebit`，类型均为 `uint8`。推理从模型 STORE 读取，即使执行计划使用独立目录。缺一项、类型错误和不支持的组合会被拒绝。可执行以下命令检查显式设定。

```bash
target/release/deepx-infer model-tree "$TEXT_STORE" /loader/deepseek/experts/routed/weightbit
target/release/deepx-infer model-tree "$TEXT_STORE" /loader/deepseek/experts/routed/activitebit
```

此模式需要单独验证固定前缀的输出分布、长文答案正确率以及相同输入、输出和 batch 下的 prefill 耗时与 decode 吞吐。

## 服务端 prefill 计时

启动推理进程前设置 `DEEPX_INFER_PREFILL_TIMING=1`。每个引擎复用两枚 CUDA event，默认关闭。计时从调度完成、调用 forward 前开始，到采样、校验及必要的缓存发布后结束。只记录含输入 token 的迭代，使用主设备默认流，同步尾部 event，计时标记在 CUDA Graph 外。该同步会影响调度，测量时应保持开关一致。

stderr 中每条 `prefill-iteration` 后接一个 JSON 对象。对一次独立实验核对 `context_tokens` 之和等于未缓存的输入总量，再累加 `gpu_ms`。同一步的生成和验证耗时也在内，需报告 `generation_requests` 和 `verification_tokens`。只测 prefill 时将每路输出限制为一个 token，并核对没有混排。另记客户端整批首 token 延迟。字段 `wall_ns` 是主机从开始标记提交后到尾部标记提交前的时间，不含等待尾部 event 的时间。

## 短输入的滑动窗口依赖

独立计划开启 `attention/history/bounded_replay` 并启用 `parallel-residual` 后，短于 2,542 个 token 的临时提示也能按层裁剪计算。每次向前追溯一层，128 个位置的滑动窗口至多再需要 127 个前驱。保留最后 129 个位置并向前追溯 19 层，先按层计算边界，再将各层位置限制在有效范围内。每个输入位置仍写入所有压缩源。含评分、投机或持久会话的批次不应用这项短输入裁剪。

在注意力描述符高 32 位中，位 30 表示按层计算窗口起点，低 30 位按有符号数解释。短输入的初始偏移可能为负。**同步重建 Rust、SM80 原生核和 TileLang 动态库**，避免旧内核将负偏移解读成过大的正数。

## 索引打分的显存预算

在八卡并行残差路径，4,096 或 8,192 行的分片预填充可以由各卡分别完成索引打分。主卡仅预留本分片的分数矩阵，查询和候选项仍覆盖完整批次。分片条件在预留和建图时共用，建图时再次检查缓冲容量。超过四个段、关闭并行索引、非八卡或未分片时使用完整预留。切回需要更大空间的路径时，扩容并清除指向旧地址的图。

8,192 行、131,072 列时，主卡分数矩阵由 4 GiB 缩至 512 MiB，不新增数据复制。八张 A800 上每路输入 131,072、输出 256、batch 16、临时分块 512 行、一个专家副本槽并启用索引暂存，采样峰值从 80,481 降至 76,897 MiB。两次运行的首轮 16 路均完成，旧版热测分配失败，新版完成热测。
