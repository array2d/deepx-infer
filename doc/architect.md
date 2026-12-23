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
