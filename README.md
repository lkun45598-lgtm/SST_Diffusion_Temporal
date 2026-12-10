# SST Diffusion Temporal

南海北部 SST 缺测重建。当前版本以连续 12 个逐小时 LLC SST 观测及对应真实 JAXA 缺失掩码为条件，重建第 12 帧。

## 当前版本

2026-12-07 发布的训练代码来自完成 50,000 步实验的独立代码快照。输入网格为 701×951，范围为 104–123°E、15–29°N，间距 0.02°，数组第 0 行在北。温度统一为 °C。

- 全局分支将 12 帧可见观测按块统计到 88×120。每帧提供可见 SST 均值、观测覆盖率和有效海域比例，再沿通道融合时间信息。
- 全局 U-Net 预测第 12 帧低分辨率粗场，使用该帧 LLC 区域均值进行辅助监督。
- 局部分支使用原始分辨率的 256×256 patch，通过条件 EDM / SongUNet 重建最后一帧。条件包含 12 帧观测、12 帧观测掩码、目标帧海域掩码和对应粗场。
- B 配置通过零初始化的 1×1 投影，将全局 U-Net 特征注入局部网络的 32×32 特征层。设置 `SST_SHARE_FEATURES=1` 启用。
- LLC 与 JAXA 缺失掩码的起始日期独立抽样。JAXA 掩码窗口内时间严格逐小时连续，全局与局部分支共享对应的掩码。
- 全局和局部分支联合优化。局部损失只统计目标帧缺失且有 LLC 真值的像素，辅助损失统计目标帧整场粗网格。

LLC 采用每个自然月内按时间 8:1:1 的 train/val/test 划分，整个 12 帧窗口须落在同一分组。当前归一化文件来自 LLC train，`mu=26.630751101229112`，`scale=3.082244463372599`。

8 帧、6 小时间隔和 DPS 属于后续方案讨论。当前发布入口使用连续逐小时的 12 帧配置。早期 MUR、Temporal Adapter 和 Cross-Attention 实验记录保存在 `docs/`，本页说明当前复现入口。

## 环境与依赖

实测环境为 Linux、Python 3.10、PyTorch 2.6.0 + CUDA 12.4。请按 CUDA 环境安装 PyTorch，再安装本项目依赖。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/NVlabs/edm.git vendor/edm
git -C vendor/edm checkout 008a4e5316c8e3bfe61a62f874bddba254295afb
```

模型复用此版本的 NVIDIA EDM SongUNet。EDM 依赖遵循其自身许可条款，见上游仓库的 LICENSE.txt。

## 数据与缓存

训练和推理使用项目根目录下的 `cache/`。可复用已经构建的缓存目录。

```bash
ln -s /path/to/prepared_cache cache
```

缓存需包含以下内容。

```text
cache/
  target_mask.npz
  llc/
    index.json
    sst.dat
    stats.dat
    done.npy
  jaxa/
    index.json
    sst.dat
    ql.dat
    stats.dat
    done.npy
```

`sst.dat` 为 float32 memmap，形状为帧数×701×951，`ql.dat` 为 uint8。`index.json` 记录时间，`done.npy` 标记完成的缓存帧。原始数据来源、网格映射和缓存构建脚本见 `docs/data_protocol.md`、`scripts/build_cache.py` 和 `scripts/build_target_mask.py`。构建脚本顶部的数据源路径需按存储环境配置。

## 四卡训练

以下参数对应已完成的 LLC 从头训练 B 配置，每卡 batch 2，等效 batch 8，bf16，P_mean=0，P_std=1.2，sigma_data=1，lr=1e-4。启动前核对 GPU 的实时资源。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
SST_SHARE_FEATURES=1 \
torchrun --standalone --nproc_per_node=4 train.py \
  --stage llc --frames 12 --fusion --center global --target last \
  --no-min-vis --ratio-min 0 --ratio-max 1 --split train \
  --batch 2 --accum 1 --workers 2 --joint-ratio 0 --bf16 \
  --p-mean 0 --p-std 1.2 --sigma-data 1 --lr 0.0001 \
  --steps 50000 --save-every 1000 --keep-every 5000 \
  --tag llc_fusion_b
```

精确指定物理卡时，可在 `CUDA_VISIBLE_DEVICES` 中使用 `nvidia-smi --query-gpu=index,uuid --format=csv` 返回的 GPU UUID。

输出写入 `outputs/experiments/<时间>_llc_<tag>/`，包含配置、日志及 model/optimizer/EMA 检查点。续训使用同一组结构与训练参数，增加 `--resume /path/to/ckpt_last.pt`，`--steps` 表示累计总步数。融合模式续训会跳过已采样的确定性 patch 序列，并按步数设置新的噪声随机流。历史检查点未保存各 rank 的完整 RNG 状态，分段续训与一次不间断训练的逐位结果存在差异。

## 配对评估

```bash
CUDA_VISIBLE_DEVICES=6 python scripts/evaluate.py \
  --ckpt /path/to/ckpt_last.pt --split test --frames 12 \
  --mode sample --steps 24 --k 2 --kbatch 2 --reinject \
  --baseline linear temporal --n 48 --tag llc_test
```

固定自选样本时，将 JSON 整数列表的路径放入 `SST_EVAL_IDS`。默认使用 seed 20261205 的前 `--n` 个样本。评估从 checkpoint 配置恢复粗场与全局特征注入模块，并核对权重键。输出位于 `outputs/reports/eval/`，包括逐样本 JSON 和 Markdown 报告。

## 整个区域推理

```bash
CUDA_VISIBLE_DEVICES=6 python scripts/recon_full_llc.py \
  --ckpt /path/to/ckpt_last.pt --split test --sample 1 \
  --out outputs/reports/full_llc
```

此入口将固定样本对应的 12 小时输入扩展到完整区域，保持原来的 LLC 时间和 JAXA 云掩码序列。使用 256×256 分块、128 步长、24 步 Heun 采样、每块两个固定种子的均值，通过余弦权重重叠融合。输出为完整 701×951 数组和 JSON 指标，观测像素精确保留。`full_case*.npz` 保存真值、海域、目标帧观测掩码、12 帧观测掩码、粗场、扩散结果和拼接诊断数组。

## 数据检查

```bash
python scripts/check_dataset_t12.py --ref /path/to/prechange_defaults.npz
```

基线默认输出通过在修改前的代码版本运行 `python scripts/check_dataset_t12.py --dump /path/to/prechange_defaults.npz` 保存。该检查对比默认行为，并涵盖目标帧损失掩码、局部与全局掩码一致性、全局输入维度，以及对隐藏真值扰动后的输入不变性。部分早期检查脚本依赖相应历史实验的检查点，运行前参阅脚本说明。

## 本次实验记录

10 组 P_mean / 特征注入对照各训练 2,000 步，按固定验证块选出 B、P_mean=0。胜出配置继续训练至累计 50,000 步，并每 5,000 步评估。固定验证集选出的检查点为 45,000 步。

以下为该检查点在额外固定 48 个 test patch 上的平均逐块 RMSE，单位为 °C，每组 24 个块。

| 方法 | 连续 12 帧全空 | 12 帧内有观测 |
|---|---:|---:|
| 扩散输出，24 步、K=2 | 0.699 | 0.368 |
| 同一模型的粗场 | 0.504 | 0.311 |
| 时空插值 | 2.784 | 0.813 |

这些结果使用 LLC 标签和真实 JAXA 缺失形态。粗场在上述两组的平均 RMSE 更低，细结构恢复的判断还需结合误差、梯度和空间尺度诊断。有限样本和参数预算内选出的检查点，其泛化效果仍需扩大验证。


## 2026-12-10 LLC full-SST unconditional prior

User authorized an independent full-SST EDM + SongUNet + TemporalAdapter training path. Latest temporal setting is 12 frames at 2-hour spacing, [t-22h,t], patch 256. Entry train_uncond.py, config configs/model/uncond_edm.yaml. GPU authorization on port 2202 is physical 0,5,6,7. E_prior and train-only normalization are in outputs/reports/20261210_uncond24/data_12x2h. Initial tests use per-GPU batch 1 and accumulation 4. Queue scripts/run_uncond_queue.py runs two bootstrap steps, resumes to 100 smoke steps, checks saved EMA generation, then continues to cumulative 5000 steps. Validation selects the checkpoint. This dated experiment is authorized alongside the previous conditional baseline.


### 2026-12-10 latest temporal and batch setting

Final user setting supersedes the earlier 12-frame memory experiment: 24 hourly frames, patch 256, per-GPU batch 1, accumulation 3, effective batch 12 on physical GPU 0,5,6,7 (port 2202). CPU activation offload is enabled after a measured OOM without offload. Data manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json. Experiment outputs/experiments/20261210_llc_uncond24_b12. Current temporal structure has 12 convolutional adapters at 32x32, total parameters 62990593. STeP-inspired multiscale upgrades remain under discussion.


### 2026-12-10 soft-lockup fix and current computation path

Kernel traces tied the recent training processes to NVIDIA DMA/IOMMU unmapping during process exit. Bulk pinned-memory activation offloading has been removed from the queues. Current computation uses --frame-chunk 4 and gradient checkpointing on spatial UNetBlocks, then concatenates all 24 frames before temporal modules. DataLoader pin_memory is false. CPU output/gradient equivalence checks and a 2-step GPU5 run with clean process exit passed. The repaired four-GPU run uses outputs/experiments/20261210_llc_uncond24_multiscale_b12_framechunk, config configs/model/uncond_edm_multiscale.yaml, 24 frames, per-GPU batch 1, accumulation 3, effective batch 12. Its queue status is outputs/reports/20261210_uncond24/multiscale_fixed_queue_status.json. Each queue phase checks for new kernel soft-lockup alerts before proceeding. Earlier CPU-offload measurements are historical.
