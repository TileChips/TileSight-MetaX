# 079_log_softmax_s1_d2 缓存候选

预测38.661486868us；正式排L2汇总P50 24.320000000us；APE 58.969930%（原71.511816%），improved。本地新raw0。

完整原IR、数学/依赖/同步/launch/资源保留；全局Load/Store只增TileAccess，logical bytes不减，按官方cache trace计算DDR；不改架构数值或用目标拟合。

源地址/alias/mask/循环见cache_source_audit.json，真实消费见cache_channel_verification.json。tile-atomic/SDCM/静态调度仍为模型近似，命中率不是实测；非严格盲化，不自动发布current。

输入/输出/源码已事前整批冻结，实际独立重放五份科学JSON逐字节相等。只读核验：python -S verify_archive.py --base .
