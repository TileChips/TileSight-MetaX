# C500 V1 M2当前候选状态

部分交付待主控：197/378＝原接受161＋新36；余181（176未适配、4 Sqrt语义partial、1历史hash阻塞）。M2未完成。

入口：`run/ts_c500_v1_m2_continuation_20261103_e3a1b908/REPORT.md`、`case_index.json`、`M2_CONTINUATION_ACCEPTANCE.json`、`unsupported_gaps.json`。

最终活动源码 `d64143c40af063c5398cbc385bb9cc787db10ec767c15599775992967d54b27d`，480CPU/7探针及197项fresh IR/三审核/Program等价通过；原接受161和新36分别保留自己的科学版本，最新基础源码没有新增analyze。新36实际/tmp重放五份完整结果相等。native loop counter与TIR-only BMM geometry不算新case。

正式current仍旧R20/378；没有M3/M4、比较、校准、新shape或GPU/JIT。历史失败attempt、067/Sqrt停用示例、旧freeze/cache/source保留。本批两汇总检查点覆盖及版本账本旧顶层计数缺陷见交付报告；科学包及初始历史保护通过不等于这些新摘要未发生过覆盖。

交付后停止等主控审核；继续工作仍为M2剩余181项，不自动发布。
