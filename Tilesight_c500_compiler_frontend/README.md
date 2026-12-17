# C500 编译前端核对材料

从实测编译产物提取执行 IR、重新构建 Program 时，部分前端规则会按算子、shape 和 dtype 选择已审核的 JSON，核对 TIR、MACA 或目标 LLVM 的执行结构。本包收录 155 份原始 JSON，采用无损 gzip 压缩。正式 378 项从冻结 Program 开始重放，仅需 `cases/` 和TS 源码目录。

在仓库根目录执行以下命令。首次解压请使用干净目录。将前端材料解压至 `Tilesight_c500_compiler_frontend/contracts/`。前端按加载的 TS 源码位置查找同级材料，可从任意工作目录调用。

```bash
sha256sum -c Tilesight_c500_compiler_frontend/Tilesight_c500_compiler_frontend.tar.gz.sha256
tar -xzf Tilesight_c500_compiler_frontend/Tilesight_c500_compiler_frontend.tar.gz
sha256sum -c Tilesight_c500_compiler_frontend/contracts.sha256
```

最后一条命令逐文件核对解压后的原文 SHA256。本机若已有前端材料，可直接运行该命令。

用当前归档的 Conv2d、Conv3d 和分组 Conv2d 编译材料对照了 6 个 case。拆分前后的执行 IR、Program 快照和导出源码摘要逐项相同。缺失材料和篡改 MACA token 的反例均触发拒绝。[前端验证记录](VERIFICATION.json)
