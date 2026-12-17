# 历史源码 old1030 标记与兼容入口

按用户2026-11-02最新指令，不做old_1031目录迁移。

84份历史Python源码保留两种名称，例如：

```text
coverage_v1/workflow.py.old1030   历史标记名称
coverage_v1/workflow.py           原导入/调用/冻结路径兼容名称
```

两者是同一inode的普通硬链接，不是两份独立源码，也不是软链。原路径的源码字节、权限、mtime、inode及`Path(__file__).resolve()`定位均保留，旧`*.py`发现集合也不变；`*.py.old1030`不进入Python的`*.py`发现集合。

标记范围：coverage_v1、predict18_v1、reduction_v2、reduction_ablation_v1、stage2a_r1、stage2a_r1b、stage2a_v1、stage2b_v1及根目录旧structured.py/workflow.py。关闭的消融仅保存，未运行。公共父包__init__.py、新execution_ir/compiler_frontend/program_builder/unified_workflow/examples及tools原入口保持原布局。

后续新开发使用新模块；历史实现保持冻结，两种名称指向同一内容。old1030是用户指定的分类标记，不改历史commit、run_id或科学版本。

各case在run/下的冻结代码包未改名；旧预测链接仍指向原本地归档。378/378个旧冻结结果已实际CPU重放，完整AnalysisResult、Perfetto和prediction JSON均匹配；本次没有运行新V1预测或GPU实测。

完整映射、哈希和核验入口：`run/legacy_py_old1030_20261102_be1a48f6/REPORT.md`、`rename_plan.json`、`FINAL_ACCEPTANCE.json`（均相对项目根）。
