# GEMM 12 项模型服务时间线

109、114、117、120 的 12 个正式 case 使用各自冻结的 Program、配置和发布分支的同一 TS 源码重算。执行模型只在 service_trace 补充 offset_s 和 ordering。预测、实测 P50 和 APE 的值以及 378 项 MAPE 保持一致。阶段起点来自流水模型，hardware_witness 为 false。

在仓库根使用 `python tools/reproduce.py --case 109_gemm_s1_d1 --work-dir ../c500_replay` 重放。其他 case 名称见 TIMELINE_VERIFICATION.json。
