# C500 Pool149 / Pool150 校准

149 四项保留散读 Timing，Add 使用冻结 C500 原吞吐与完成计价。150 的 s2 两项采用 stage_only，49 次搬入的有效成本为 2.688 µs，shared 读取使用 60 cycles 每步。

冻结 Program、Options、Context、逐项预测、Perfetto 和编译证据由 case 包分发。scatter_only.py 和 ablate150.py 是原实验脚本。便携 CPU 复现使用仓库 tools/reproduce.py。

| Case | 方法 | 本次 GitHub 预测 µs | 正式 P50 µs | APE |
| --- | --- | ---: | ---: | ---: |
| 149_adaptive_avg_pool2d_s1_d1 | scatter_only | 25.867558465 | 27.136 | 4.674387% |
| 149_adaptive_avg_pool2d_s1_d2 | scatter_only | 25.871568231 | 27.776 | 6.856393% |
| 149_adaptive_avg_pool2d_s2_d1 | scatter_only | 16.325720481 | 18.688 | 12.640622% |
| 149_adaptive_avg_pool2d_s2_d2 | scatter_only | 16.345769309 | 18.688 | 12.533341% |
| 150_adaptive_max_pool2d_s2_d1 | stage_only | 15.337998463 | 14.592 | 5.112380% |
| 150_adaptive_max_pool2d_s2_d2 | stage_only | 15.563547782 | 14.336 | 8.562694% |

六项 MAPE 为 **8.396636%**。GitHub 全部 378 项 MAPE 为 **33.636694%**。

用六个 --case 参数选择上述用例，并将 --work-dir 指向仓库外的新目录。原方向 2 82 项交接仍以其固定的 11da5f7e 提交复现。

在仓库根目录用以下命令重放六项。

```bash
python -B tools/reproduce.py --version formal_current378 --jobs 4 \
  --case 149_adaptive_avg_pool2d_s1_d1 \
  --case 149_adaptive_avg_pool2d_s1_d2 \
  --case 149_adaptive_avg_pool2d_s2_d1 \
  --case 149_adaptive_avg_pool2d_s2_d2 \
  --case 150_adaptive_max_pool2d_s2_d1 \
  --case 150_adaptive_max_pool2d_s2_d2 \
  --work-dir "$HOME/c500-pool149-150-replay"
```
