# 当前预测与M4比较

版本 `v1_prediction378_20261106_45c190d2`，发布 `v1_m4_20261106_d4b18a62`，已完成原配置新预测/独立数据盘重放及原卡MCPTI核心P50比较。预测 934.660712459 us，P50 1089.536 us，APE 14.214793044%。

原M3报告中的not_run是当时事实，不改原文件。当前比较状态见publication_report.json及comparison/compare_v1_m4_20261106_d4b18a62。未校准，不是严格盲测或全输入/ISA/硬件时延认证。

共享依赖见dependency_locations.json；复现：既定run-python reproduce.py --base 本目录 --source-archive /data/c500/c500_learning/run/150Test_TS_predict_20261030/_shared/v1_m4_20261106_d4b18a62/shared/STATIC_SOURCE_PACKAGE_r03.tar.gz --destination /data/下全新独立目录 --batch-sha256 d0775eb509a41388c06bc5d4601ca0b1d34c720ecc221b7f6c87a03740ed5575。后续清理不得删除唯一依赖，后续current改版须维护本版本anchor/registry。
