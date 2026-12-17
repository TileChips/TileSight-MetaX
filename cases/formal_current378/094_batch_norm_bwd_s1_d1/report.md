# 094_batch_norm_bwd_s1_d1 · 2026-11-25 R7 基线

调度为 no_interleave。技术输入为 inputs/program_snapshot.json、inputs/configuration.json。官方 CPU TS.analyze 的核心 launch _bn_bwd_kernel 返回 20.0753836381 µs。

正式 MCPTI 核心 P50 12.032 µs，APE 66.849931%。旧专项 bn 已归档，原因“待复核”。
