# 094_batch_norm_bwd_s2_d2 · 2026-11-25 R7 基线

调度为 r7_interleaved。技术输入为 inputs/program_snapshot.json、inputs/configuration.json。官方 CPU TS.analyze 的核心 launch _bn_bwd_kernel 返回 6.94684816247 µs。

正式 MCPTI 核心 P50 13.312 µs，APE 47.815143%。旧专项 bn 已归档，原因“待复核”。
