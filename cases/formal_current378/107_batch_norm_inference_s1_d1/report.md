# 107_batch_norm_inference_s1_d1 · 2026-11-25 R7 基线

调度为 r7_interleaved。技术输入为 inputs/program_snapshot.json、inputs/configuration.json。官方 CPU TS.analyze 的核心 launch _bn_fwd_infer_kernel 返回 2.46750204221 µs。

正式 MCPTI 核心 P50 4.352 µs，APE 43.301883%。旧专项 empty 已归档，原因“待复核”。
