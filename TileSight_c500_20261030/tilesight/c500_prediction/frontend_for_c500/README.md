# C500 前端

后续前端开发统一在此目录进行。新代码使用 `tilesight.c500_prediction.frontend_for_c500`，包内优先使用相对导入。原有四个包的旧导入名继续可用，沿用原模块对象。

- `compiler_frontend` 读取编译证据，抽取并审计执行语义。
- `execution_ir` 定义和验证 ExecutionIR。
- `program_builder` 将 ExecutionIR 转为 TileSight Program，执行审核与导出。
- `unified_workflow` 编排 V1 前端流程，保留配套的旧 CPU 执行和重放工具。

现用冻结重放与自动校准由独立的 [backend](../backend/README.md) 提供。V1 的 prepare 与后端 prepare 用途不同。外部脚本直接读取源码文件时，路径需增加 frontend_for_c500 这一层。
