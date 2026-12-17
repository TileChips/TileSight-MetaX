# 目录与文件定位

两组用例共用[离线重放入口](../cases/README.md)。`formal_current378` 保留原基线，`representative198` 保存独立的代表用例版本。

|需求|入口|
|---|---|
|查看代表用例、公开 Op 和预测口径|[代表索引](../cases/representative198/index.json)|
|查看新版后端和参数|[backend](../TileSight_c500_20261030/tilesight/c500_prediction/backend/README.md) 与 [profiles](../TileSight_c500_20261030/profiles/)|
|查看前端和历史归档|[frontend_for_c500](../TileSight_c500_20261030/tilesight/c500_prediction/frontend_for_c500/) 与 [old](../TileSight_c500_20261030/tilesight/c500_prediction/old/)|
|查看378项路由|`cases/_replay/indexes/routes378.json`|
|查看当前正式索引|`reference/current/formal_current_index.original.json`|
|查看单case预测配置/预测|`cases/formal_current378/<case>/configuration.json`、`prediction.json`|
|直接查看单case实测kernel配置|`cases/formal_current378/<case>/actual_configuration.json`|
|直接查看单case预测时间线|`cases/formal_current378/<case>/perfetto.json`|
|直接查看新正式实测与APE|`cases/formal_current378/<case>/measurement.json`、`comparison.json`、`measurement_report.md`|
|恢复完整Program、IR和冻结源码|`cases/_replay/materialize.py`|
|隔离CPU重放|`cases/_replay/reproduce.py`|
|复算378项MAPE|`tools/compare.py`|
|逐内容对象完整核验|`tools/verify_share.py --full`|
|从编译产物重建 Program 时使用已审核的编译结构|[可选前端核对材料](../Tilesight_c500_compiler_frontend/README.md)|
|查看活动源码|打开仓库根目录的 [适配源码](../TileSight_c500_20261030/)，并按 [README](../README.md) 校验|

完整包按 SHA256 引用内容。内容索引指向 `cases/_replay/objects/` 或对应 case 顶层的对象。`cases/formal_current378/<case>/package.json.gz` 给出每个相对路径对应的内容hash；恢复工具会核对原始字节长度和hash。为方便网页浏览，每个case顶层的 `actual_configuration.json` 与包内 `static_evidence/evidence/actual_configuration.json` 原字节、原SHA256一致，顶层 `perfetto.json` 也与包内同名冻结输出原字节一致；顶层 `configuration.json` 则是TileSight Architecture/Options/Context预测配置，不要与实测配置混淆。统一入口使用活动适配库核对冻结结果。以下命令用于恢复 378 项历史包及其冻结源码。

```bash
python cases/_replay/materialize.py --version formal_current378 \
  --case 092_fused_add_layer_norm_s1_d1 --work-dir /tmp/c500_inputs

python cases/_replay/reproduce.py --version formal_current378 \
  --case 092_fused_add_layer_norm_s1_d1 --work-dir /tmp/c500_replay
```

当前正式索引：`05a9190034add4b323aed558e5f1c4fb08c874b32a1cf5060a994c90f0101d68`；378项MAPE：21.037741%。实测基线仍为`measurement_l2_20261109_71d0ec89`；本次撤回 13 项归一化专项校准并恢复 R7 基线。大体积billing_view只保留在可恢复的压缩包中。
