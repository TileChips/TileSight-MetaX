# TileSight-1030分支重组

本次在所有者授权下，将个人fork的TileSight-1030分支整理成C500冻结预测与共同
校准库。删除和替换只发生在这个分支的新提交中，原上游仓库与本仓库main分支
保持原状。

## 旧布局与新入口

|旧fork根目录内容|新库中的入口|
|---|---|
|source/DeepStack及旧模型配置|TileSight_c500_20261030完整源码检查点、frozen_ts的22个精确冻结版本|
|旧examples、harness、templates、scripts|cases中的378基线＋100覆盖包、tools中的便携恢复/重放/比较入口|
|旧results、reports、profiles与VERSIONS.md|versions、alignment、reference及每包完整冻结输入/输出|
|旧README与旧运行说明|当前README、docs/reproduction.md、docs/program_flow.md及validation回执|

旧GEMM/Attention案例和8项elementwise报告属于原fork的历史实验。它们不并入本次
378项比较，也不重标为新版本；旧数据原样留在历史提交中。新库的科学证据仍来自
本次封存的原字节包，而不是对旧fork报告重新命名。

## 恢复旧文件

旧完整工作树位于：

```text
3af31a4cf49b748c908369fc8087e9a3c068880b
```

在GitHub上查看该提交或使用 `git show <上述提交>:<原文件路径>` 即可读取旧文件。
需要运行旧版本时，建议另行检出该提交到独立目录；不要把旧配置覆盖到当前冻结包。
本次使用普通新提交，不进行force push或历史清除。

完整预测脚本、Program、Options/Context、固定成本政策及其profile按case版本交付；
默认校准候选与原基线的状态保持清晰。请从仓库根README开始复现。
