# 架构原则

1. 坚持零拷贝（0-copy）。编译时检查所有从设备到主机（Device to Host，D2H）的数据传输调用和所有 `memcpy` 调用，逐处告警。
2. KVSpace 的每个 `xvalue` 都必须在 `attr` 中设置 `langtype`，其值必须准确描述 `body` 的实际数据类型。禁止使用 JSON 存储数据。
