# 甲状腺超声结节分割：U-Net、联合损失与注意力对比

深度学习课程设计。基于 TN3K 官方数据，在相同训练协议下比较 U-Net + BCE、U-Net + BCE-Dice 和简化注意力 U-Net + BCE-Dice。核心结论是：**本次实验中，联合损失对小占比目标的平均分割表现很有帮助，当前注意力方案的额外收益有限。**代码、运行记录和下列指标来自已完成的 Kaggle 正式实验。

## 实验结果

官方 fold 0：训练 2,303 张、验证 576 张；独立官方测试集 614 张。每组训练 35 轮，按验证集 Dice 选择最佳权重。测试概率图恢复至原始分辨率，以 0.5 为阈值，逐图计算后取宏平均。

| 实验 | 测试 Dice (%) | 测试 IoU (%) | 最佳轮次 | 参数量 | 训练与验证 (分钟) |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net + BCE | 78.52 | 69.07 | 33 | 1,944,049 | 22.85 |
| U-Net + BCE-Dice | 80.17 | 71.27 | 35 | 1,944,049 | 22.96 |
| Attention U-Net + BCE-Dice | 80.57 | 71.63 | 35 | 1,966,173 | 26.05 |

联合损失相对 BCE 基线提高 **1.65 个 Dice 百分点**，图像配对 bootstrap 95% 区间为 [0.40, 2.88] 个百分点。注意力的额外提升为 0.41 个百分点，区间为 [-0.57, 1.38] 个百分点，不能据此声称其收益稳定。区间来自 2,000 次图像级重采样，未进行多重比较校正。

## 小占比目标的改善更突出

前景占比定义为真实结节像素数占原图像素数的比例，反映图像中的相对面积，不是结节的物理尺寸。以下是结果导出后的探索性分组，未用于选模、阈值选择或训练调参。

| 前景占比 | 图像数 | U-Net + BCE Dice (%) | U-Net + BCE-Dice Dice (%) | 注意力组 Dice (%) | 联合损失提升 (百分点) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 小于 5% | 248 | 70.03 | 74.56 | 74.77 | +4.52 |
| 5% 至小于 20% | 232 | 81.43 | 81.99 | 82.35 | +0.56 |
| 不小于 20% | 134 | 89.16 | 87.39 | 88.24 | −1.77 |

表中差值按未四舍五入的原始指标计算。联合损失在小占比组的改善高于总体提升，但在大占比组有所下降。注意力在小占比组仅再提高 0.21 个百分点。全测试集 Dice 低于 0.5 的图像数在三组中分别为 62、63、55，说明联合损失的平均收益没有同时减少这类低分图像。这里的“帮助”指本次平均重叠程度的改善，不代表所有图像都受益。

三组各只训练一次，使用相同种子 2026。当前结果可以描述固定模型在本次测试集上的差异，不能估计重新训练后的波动；图像级 bootstrap 不能替代多随机种子实验。优先后续工作是在固定协议下增加两个预先指定的种子，并用独立数据验证预先确定的占比分组。

## 训练曲线与案例

![验证集 Dice 曲线](figures/validation_curves.png)

![测试案例对比](figures/case_comparison.png)

案例依次为固定编号 0000、注意力模型 Dice 的上中位数案例 0537、该模型最差案例 0392；后两例根据测试结果作描述性分析，不用于选择模型或调参。绿色轮廓为人工标注，红色轮廓为模型预测。

## 在 Kaggle 复现

1. 下载 [notebooks/thyroid_kaggle.ipynb](notebooks/thyroid_kaggle.ipynb)，在 Kaggle 新建 Notebook，通过 File → Import Notebook 导入。
2. 选择 GPU T4 ×2，开启 Internet。程序实际只使用 GPU 0，不需要付费 API 或 API key。
3. 首次保留第 2 节中的 `MODE = "smoke"`，运行全部单元格。它使用 64 张训练图、32 张验证图和两轮训练检查流程，分数不能作为正式测试结果。
4. 试跑通过后，将**第 2 节代码单元格第 2 行**改为 `MODE = "full"`，重新运行全部单元格。也可通过 Save Version → Save & Run All 保存并执行正式版本。
5. 等待三组实验完成，下载最后一节生成的 `thyroid_results_full*.zip`，保存权重、预测掩膜、完整日志和指标。当前正式实验三组训练与验证合计约 72 分钟；下载、评价和打包另需时间，其他运行环境可能更慢。

Notebook 内嵌本仓库实验源码和上游许可，可独立运行。其四个核心文件与 `results/experiment_config.json` 记录的 SHA256 完全一致。`run_directory.py` 为输出目录兼容性修复：配置变化时创建新目录，相同配置时复用已有目录；它不改变网络、数据划分、训练或评价逻辑。不要删除配置锁来混用实验结果。

## 数据、方法与环境

- 数据来自 [TN3K 作者仓库](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation)，由 `prepare_data.py` 自动下载约 184 MB 分卷 RAR，并核验文件 Git blob 哈希。`reference/` 保留官方划分、下载清单及代码来源。
- 输入为 RGB、256×256，像素归一化至 [0,1]；图像双线性缩放，掩膜最近邻缩放。训练使用水平翻转、±10°旋转和 0.9–1.1 亮度变化。
- 小型 U-Net 通道为 16/32/64/128/256。联合损失为 0.5 BCE + 0.5 Soft Dice。注意力组在跳跃连接加入简化加性空间门控。
- 随机种子 2026，batch size 8，Adam，初始学习率 0.001，weight decay 0.0001；验证指标停滞时降低学习率，早停 patience 为 8。正式运行三组均完成 35 轮。
- 正式环境：Kaggle Tesla T4 单卡、Python 3.13.16、PyTorch 2.11.0+cu130、NumPy 2.1.3、CUDA 13.0。详见 [environment.json](results/environment.json) 和 [experiment_config.json](results/experiment_config.json)。不同软硬件环境不保证逐位一致。
- 本地所需 Python 包列于 `requirements.txt`；数据解压还需 `unrar` 或支持分卷 RAR 的 `7z`。Notebook 会在缺少解压工具时尝试安装。

## 仓库内容与结果核验

| 路径 | 用途 |
| --- | --- |
| `models.py`、`data.py` | 网络、数据配对、划分与增强 |
| `train.py`、`evaluate.py` | 训练、验证选模、原始分辨率评价与可视化 |
| `prepare_data.py`、`run_directory.py` | 数据下载校验、实验目录管理 |
| `notebooks/thyroid_kaggle.ipynb` | Kaggle 一体化复现入口 |
| `results/` | 三组正式指标、35 轮日志、614 张逐图指标、环境及数据划分 |
| `review/` | 独立复核脚本、复算指标、已执行的检查记录 |
| `figures/` | 正式实验验证曲线与案例图 |
| `reference/` | 上游 U-Net、MIT 许可、官方划分和来源哈希 |

`results/` 中的 CSV/JSON 为本次正式输出的原样副本。`review/verified_results.json` 记录已完成的复核：3,493 对图像及标签与划分清单匹配、全部 1,842 张预测掩膜的 Dice/IoU 与原始指标一致（容差 1e-12）、三组最佳轮次与验证日志一致。权重结构检查另见 `review/checkpoint_checks.json`。

原始数据、模型权重、全部逐图预测和课程报告不存放在 Git 仓库中。数据可由脚本从作者仓库取得；权重及预测可通过 Notebook 重新生成，原始运行的完整材料另行保存。若已有完整结果文件夹和 TN3K 数据，可不重新训练而复算原始指标：

```bash
python review/verify_results.py \
  --run /path/to/thyroid_results_full_directory \
  --data /path/to/tn3k \
  --output /path/to/recomputed
```

这里 `--run` 必须指向含 `source/`、各实验的 `predictions/` 等文件的完整运行目录；仅本仓库的 `results/` 摘要不足以执行掩膜级复核。`MANIFEST.sha256` 记录本仓库交付文件的完整性摘要。

## 局限与来源

仅运行一个训练种子；图像级置信区间不涵盖训练随机性。官方划分未提供患者 ID，虽未发现跨集合完全相同的压缩图像文件，仍不能确认患者级独立或排除近似图像。没有外部验证集。本项目用于课程研究，未开展临床验证。

1. TN3K、官方划分及 U-Net 基础代码：[TRFE-Net-for-thyroid-nodule-segmentation](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation)。上游代码与 MIT 许可保留于 `reference/`。
2. Ronneberger et al. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015。
3. Oktay et al. [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999), 2018。

本项目基于已有算法进行工程实现、损失消融及对比分析，不声称提出原创分割算法，也不等同于原论文配置的完整复现。OpenAI Codex 辅助完成代码、实验组织、复核及文稿整理；正式结果来自实际 Kaggle 运行。第三方材料的来源与许可范围见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
