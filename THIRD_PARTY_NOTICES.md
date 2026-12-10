# 第三方来源与许可

- `reference/unet_original.py` 来自 haifangong/TRFE-Net-for-thyroid-nodule-segmentation 的 `model/unet.py`；来源地址与 Git blob 哈希见 `reference/upstream_files.json`。
- `models.py` 基于该 U-Net 实现改写，缩减通道数、加入可选的简化注意力门、移除硬编码 CUDA 调用。原作者 MIT 版权与许可全文保存在 `reference/LICENSE_TRFE.txt`，改写部分保留其来源说明。
- 注意力门参考 Attention U-Net 论文的加性空间门控思想，代码为本项目简化实现，不是原论文官方实现的直接复制。
- TN3K 官方划分和分卷压缩包下载清单保存在 `reference/`。数据来自作者仓库，使用时应保留引用并遵守原作者的数据使用说明；代码的 MIT 许可不替代数据的适用条件。
- `figures/case_comparison.png` 使用 TN3K 测试样本及本项目实际预测进行学术结果展示。仓库不另行发布完整原始影像集。
- 实验组织、训练评价流程、Notebook、结果复核与说明由 OpenAI Codex 辅助编写；完整结果来自实际运行，不以论文结果替代本项目实验。
