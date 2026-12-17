# 当前Program与预测流

`formal_current378` 直接封装工程当前正式索引所指向的378个 `prediction_current` 包。包描述列出每项正式预测的冻结输入、运行时和输出。归一化 40 项由随附的 TS 使用冻结 Program 快照和配置执行 CPU 分析，由发布脚本补上核心 launch 和实测绑定。

流程为：编译证据 → 统一ExecutionIR → Program构建与审核 → 官方CPU analyze → 输出冻结 → 隔离CPU重放 → 与当前正式核心kernel P50基线比较。当前正式索引SHA256为 `05a9190034add4b323aed558e5f1c4fb08c874b32a1cf5060a994c90f0101d68`，同一实测基线下MAPE为21.037741%；归一化 40 项已采用 R7 基线，MAPE 为 26.614574%。归一化 40 项与本轮归约 79 项由正式索引的 `package_freeze_sha256` 绑定，其他 case 的来源索引见 `prediction_source_index_sha256`，不可将全378简化为单一旧预测freeze。

活动源码目录用于协作开发；严格复现必须通过package内容hash恢复冻结版本。现有结果为非盲工程候选，不宣称严格盲测或硬件物理时序已完全认证。
