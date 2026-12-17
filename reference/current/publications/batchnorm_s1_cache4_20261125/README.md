# C500 BatchNorm s1 双遍缓存校准

对 093 前向与 094 反向的 s1_d1/d2 分别复用两遍读取的地址身份，启用 `cache='trace'`，移除对应读取的全 DDR 流量覆盖。逐 case 包内包含原方向 2 配置、校准后的 Program、Options、Context 与冻结源码。上下两遍的 L2 服务比例来自 TS 模型。

| Case | 预测 µs | 正式 P50 µs | APE |
| --- | ---: | ---: | ---: |
| [093_batch_norm_fwd_s1_d1](../../../../cases/formal_current378/093_batch_norm_fwd_s1_d1) | 13.138560462 | 11.008 | 19.354655% |
| [093_batch_norm_fwd_s1_d2](../../../../cases/formal_current378/093_batch_norm_fwd_s1_d2) | 13.395185464 | 11.520 | 16.277652% |
| [094_batch_norm_bwd_s1_d1](../../../../cases/formal_current378/094_batch_norm_bwd_s1_d1) | 20.075383638 | 12.032 | 66.849931% |
| [094_batch_norm_bwd_s1_d2](../../../../cases/formal_current378/094_batch_norm_bwd_s1_d2) | 20.588633644 | 14.848 | 38.662673% |

在仓库根目录运行 CPU 重放。

```bash
python -B tools/reproduce.py --version formal_current378 --work-dir /tmp/c500_bn_cache4 \
  --case 093_batch_norm_fwd_s1_d1 \
  --case 093_batch_norm_fwd_s1_d2 \
  --case 094_batch_norm_bwd_s1_d1 \
  --case 094_batch_norm_bwd_s1_d2
```

逐项审核见 [AUDIT4.json](AUDIT4.json)。
