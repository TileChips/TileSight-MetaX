# 原 378 项历史包复现说明

两组用例使用当前适配库重放时，见[两目录离线指南](../cases/README.md)。以下命令专用于完整仓库校验与历史版本复现。

先执行：

```bash
python tools/verify_share.py --full
python tools/test_share.py
python tools/compare.py --version formal_current378
```

恢复单项完整冻结包：

```bash
python cases/_replay/materialize.py --version formal_current378 \
  --case 001_add_s1_d1 --work-dir /tmp/c500_inputs
```

恢复后，当前实测和比较overlay位于 `measurement_current/` 和 `comparison_current/`；旧阶段 `measurement_evidence/` 仍保留且不是当前APE分母。当前基线只有合作者汇总P50，本地无新raw activity样本，不应将旧样本重标为新基线。

隔离CPU重放并逐份比较Program、配置、AnalysisResult、prediction和Perfetto：

```bash
python cases/_replay/reproduce.py --version formal_current378 \
  --case 001_add_s1_d1 --work-dir /tmp/c500_replay
```

全量入口：

```bash
python cases/_replay/reproduce.py --version formal_current378 \
  --all --jobs 4 --work-dir /tmp/c500_replay_all
```

要求Python≥3.11，并安装可查询版本元数据的numpy、scipy、ml-dtypes、Cython、tileops和tilelang。重放只走CPU，不运行GPU、JIT、设备编译或新实测；它验证预测字节不变，不会重新生成协作者实测。完整原输入tensor已按项目授权裁剪；包保留输入元数据、seed、生成代码和冻结hash，不能声称可逐字节恢复原完整输入。
