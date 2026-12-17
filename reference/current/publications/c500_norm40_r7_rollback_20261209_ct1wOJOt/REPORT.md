# Normalization40 恢复至合作者 2026-11-25 R7 基线

本机 40 项已正式发布并完成复验，等待主控审核。13 个后续专项包实体迁入各 case 的 history，撤回原因统一登记为“待复核”。另 27 项的原正式输入和完整输出逐项匹配 R7，保留了原实体、索引行及版本锚点。

| 范围 | 回退前 MAPE | 回退后 MAPE | 回退前 APE 几何平均 | 回退后 APE 几何平均 | APE ≤ 20% 项数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normalization40 | 14.162621% | 26.614574% | 0.000000% | 17.028523% | 31 → 18 |
| 正式 378 项 | 19.720075% | 21.037741% | 0.000000% | 12.288071% | 240 → 227 |

095_group_norm_fwd_s2_d1 原专项预测 14.08 µs，原 APE 0%。R7 的核心 launch 返回 8.19012125510974 µs，正式 MCPTI 核心 P50 为 14.08 µs，APE 41.831525177%。原专项的组合访存和双归约探针输入、输出及证据均可从历史版本访问。本次 13 项 APE 增大、27 项持平。回退前这个 case 是全 378 项中唯一的零 APE。

## 回退依据

11 月 25 日原始工作簿与合作者源码交付中的历史副本哈希一致，SHA256 为 e04ed58279312f89af635ea9be45529eddebda825b64aa1ee9ba19119cce9780。本机找到的 11 月 25 日原件是该工作簿。两套执行源码、逐项 Program、Options、Context、编译二进制、launch 配置、调度及成本记录取自后续源码交付的已解包归档。其 2,420 条清单均匹配，40 项编译二进制也与各自在本机正式包挂接的冻结证据逐项匹配。旧版大网格批次保留了调度、流量和各节点成本，当时的整套 AnalysisResult 由源包重建。来源逐项列于 [CASE_AUDIT40.json](CASE_AUDIT40.json)，版本、源包清单及工作簿在 [SOURCE_AUDIT.json](SOURCE_AUDIT.json)。

36 项以合作者 large 运行时 2e1da8590291048ec21ff86ae32483042ba78779 重建，逐条验证阶段、次数、服务成本、流量及适用的缓存顺序。16 项重新执行缓存访问顺序回放。4 项使用 small 版本标识 906a20cecbef1bec，分别为 093 和 094 的 s1_d1、s1_d2，保留原先的 no_interleave 及缓存输入。两个原运行时实际从冻结 builder 重建全部 40 项，并核对 Program、架构、Options、Context 和逐项预测。

| 撤回的专项 | 个数 | case |
| --- | ---: | --- |
| 单次空载补差 | 7 | 095 s1_d1。097 s2_d1、s2_d2。107 全四项 |
| 双遍 BatchNorm 探针替代 | 3 | 094 s1_d1、s2_d1、s2_d2 |
| 组合访存与双归约探针替代 | 1 | 095 s2_d1 |
| 局部双归约探针与空载补差 | 2 | 103 s1_d1、s1_d2 |

## 重放和计分

以每项原始 Program 和配置准备调度，先冻结正式输入，再分别从这些输入和独立目录启动交付库的 CPU 进程。每次预测的读取范围限定为两个冻结 JSON、交付库及 Python 运行依赖。每个进程调用一次官方 TS.analyze，取单个核心 launch 的 total_s × 10⁶。40 项的 kernel_body_s 等于 total_s。参考数值和实测只在计分时使用。[新冻结包 120 对完整输出](REPLAY120.json)

AnalysisResult、原生预测 JSON、Perfetto 共 120 对逐字节一致。40 项输出也与历史归档中的本机 R7 对照逐字节一致。40 个正式入口再次独立重放，额外 120 对完整输出逐字节一致。独立重算的 40 项与 11 月 25 日工作簿、results40.csv 的最大绝对差均为 0 µs。采用 binary64，全精度 CSV，比较绝对容差 1e-9 µs，相对容差 0。准备阶段第一次审核脚本把冻结 JSON 中的驻留键值对列表按字典直接比较，修正审核脚本的解码后重新核验全部 40 项。源数据与模型配置始终沿用冻结值。[逐项对照](COMPARISON40.csv) · [正式入口重放](FORMAL_REPLAY120.json)

## 发布与历史入口

新索引 SHA256 为 a3bb37314c05a99d86167bbeb653efb932a35a7abaeefdc2ceb7ce1a10bae934。发布前索引 SHA256 为 28aca9f617a8a10dcefbe710fc0665c5e394afa59d6a6dfed86db72ce181fa46，已用原对象归档至 /data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_c500_norm40_r7_rollback_20261209_ct1wOJOt/current_prediction_index.json。13 个旧 prediction_current 完整同盘迁移。旧包的 830 个对象和新候选载荷的 273 个对象均按 inode、字节及链接进行核验。历史版本锚点和原 runs 入口均可追溯。每个被替换的旧包同级保存 ROLLBACK_REASON.json。40 行迁移清单记录 13 个 history 路径与 27 个复用入口。[迁移清单](MIGRATION_MAP40.json) · [原 R7 对照与新正式包的稳定位置](RESOLVED_CONTROL_LOCATIONS40.json)

正式索引在共享锁下原子换入，其余 338 项的行和预测路径及复用的 27 行均通过核验。全部 378 项的实测绑定文件、内容哈希、实体及索引字段匹配。按现有绑定的 MCPTI 核心 P50 计分，未新增实测。归档的旧索引、Reduction 和 Conv 等同期发布继续可访问。[发布验收](ACCEPTANCE.json) · [路径与绑定核验](OFFICIAL_PATHS_BINDINGS_VERIFIED.json)

只读复核命令为 `.venvs/c500-20261025/bin/python -B run/c500_norm40_r7_rollback_20261209_ct1wOJOt/check_release.py`，适用于本次正式索引。单独预测任一 case 可执行 `.venvs/c500-20261025/bin/python -I -B TileSight_c500_20261030/tools/replay_c500_frozen.py <case>/prediction_current/inputs <新输出目录>`。
