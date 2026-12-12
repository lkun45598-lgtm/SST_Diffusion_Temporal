# 交接：整场无条件先验（B 方案）的实现与首轮训练

新对话先读本文件，再读 `AGENTS.md`、`docs/SESSION_HANDOFF_UNCOND_PRIOR.md`。
本轮的核心变化：**从 256 patch 无条件先验转向整场 951×701 单模型扩散**，
并修正了上一份交接单把低频塌缩归因为"感受野不足"的判断。

## 0. 一句话现状

整场扩散（C=96，960×704，单帧，doy 条件）已实现并跑通：4 卡有效 batch 24、
峰值 14.6 GiB/卡、梯度同步误差 0.0。两个 500 步实验在跑（本地 baseline、
远端 P_std=1.3 消融），尚未到 500 步，**架构结论未定**。

## 1. 诊断证据（本轮新增，全部可复现）

### 1.1 patch 先验在高 σ 收缩（旧结论的修正）

`scripts/diag_sigma_patchmean.py`，32 个 val patch，`20261210_llc_uncond_single_v3_b16`
step 4200，σ_max=24：

| σ | 0.05 | 1.0 | 2.0 | 4.0 | 8.0 | 12.0 | 16.0 | 20.0 | 24.0 |
|---|---|---|---|---|---|---|---|---|---|
| 输出 patch 均值 std / 真值 (2.236 °C) | 1.000 | 0.997 | 0.994 | 0.985 | 0.965 | 0.870 | 0.743 | 0.634 | **0.553** |
| 均值偏移 (°C) | 0.00 | +0.01 | −0.01 | −0.19 | −0.71 | −1.18 | −1.52 | −1.75 | **−1.90** |

训练分布 `P_mean=-1.7, P_std=1.0` 下 σ>8 只占 0.008%、σ≥12 约 1e-5、σ=24 等于没训过。
**σ≤4 完美、σ≥12 明显收缩**，说明问题在高 σ 覆盖，不在容量或感受野。

### 1.2 数学上的正确表述（上一版发言的更正）

- 我最初说"确定性采样器有统一的低频上界 σ_max/√N"，**这是错的**。
  该上界只在单峰高斯先验下成立。
- 正确形式：`d m̂/dm = 1 + s²(log p)''`（Tweedie）。先验多峰时 `(log p)''>0`，
  最优去噪器可以在 m≈0 处放大低频；两点分布时斜率 `a²/s²` 可远大于 1。
- 因此"模型无法生成低频"不成立；成立的是"**从纯噪声初值出发，低频要么由初值携带、
  要么由模型按学到的多峰先验跳到某个模式**"。后者需要高 σ 有训练覆盖。
- 也据此撤回"修好高 σ 覆盖最多把 0.28 抬到 0.33"这一结论。

### 1.3 数据侧的实际数值（LLC 缓存，10310 帧，2011-09→2012-11）

| 量 | 值 |
|---|---|
| 域平均 SST 总 std | 2.251 °C |
| 域平均去月均值后 std | **0.455 °C**（即 96% 是季节） |
| 块均值 std（2.0° / 1.0° / 0.5° / 0.2° / 0.1°） | 2.40 / 2.49 / 2.52 / 2.48 / 2.46（尺度不变） |
| 日内振幅（逐小时平均 max−min） | **0.183 °C**，峰 04–09 UTC（当地 15–16 时），谷 21–23 UTC |
| 时间自相关 | 24 h 0.983、48 h 0.963、72 h 0.941、7 d 0.904、14 d 0.857 |

含义：时序输入在 24 h 内几乎冗余；时序的真正价值是"云在动、同像素被反复观测"，
不是海温演化。日循环 0.183 °C 与当前重建误差 0.139 °C 同量级，不能忽略。

### 1.4 JAXA 数据事实

- 有效观测比例（qc≥4，海洋掩码 309,996 px，抽 300 帧）：**中位数 0.285**；
  ≥0.9 约 0.3%（~278 帧）、≥0.8 约 2.3%（~1946 帧）、≥0.7 约 5.0%、≥0.6 约 10.3%。
- JAXA 观测 vs LLC 分布（各约 200 帧池化）：JAXA mu 27.261 / std 3.211；
  LLC mu 26.603 / std 3.085；训练归一化 mu 26.631 / scale 3.084。
  → **JAXA 均值 +0.630 °C，标准差比 1.041**。注意两者时间段不重叠（LLC 2011–12，
  JAXA 2015–），偏移里混有年代际变化，不是纯仪器偏差。

## 2. 本轮完成的代码改动

| 文件 | 改动 |
|---|---|
| `training/uncond_edm.py` | `doy=True` 时加 2 个 sin/cos 常数通道（in_channels 2→4）；forward 内部把 H/W 补到 2^(len(channel_mult)-1) 的倍数再裁回；`uncond_edm_loss` / `uncond_edm_loss_parts` 增加 `doy=` 透传；`build_uncond_model` 支持 `temporal_levels` 配置 |
| `training/uncond_dataset.py` | `full=True` 整场模式（不裁剪、长宽独立）；返回 `doy`（±.5 天精度）；整场时放宽 patch 断言 |
| `train_uncond.py` | 数据集接 `full`；训练与验证路径透传 `doy` |
| `configs/model/uncond_edm_full.yaml` | 新增整场配置（C=96、attn 88、batch1/accum6、P_mean −0.5、P_std 1.0） |
| `configs/model/uncond_edm_full_pstd13.yaml` | 同上，仅 `P_std: 1.3`（消融） |
| `scripts/mem_probe.py` | 新增：单进程显存实测（尺寸/通道/检查点/batch） |
| `scripts/ddp_probe.py` | 新增：4 卡 DDP 冒烟（优化器 + EMA + 梯度同步校验） |
| `scripts/diag_sigma_patchmean.py` | 新增：各 σ 下 patch 均值恢复诊断 |
| `scripts/remote_run.sh` | 新增：远端同步 / 启动 / 状态（延迟 60 s 核验，防"卡在 step 1"） |

关键量：整场归一化 std = 1.0（不再是 patch 的 0.294）；`P_mean` 按 sigma_data 单位
从 −1.7 换算为 **−0.5**（`−1.7 − ln 0.294 = −0.48`）。

## 3. 显存与并行（实测）

960×704、bf16、batch 1、梯度检查点（44 个 UNetBlock）：

| 通道 | batch | 峰值 allocated | 峰值 reserved | 单步 |
|---|---|---|---|---|
| 64 | 1 | 4.73 GB | 6.36 GB | 2.66 s |
| 96 | 1 | 7.12 GB | 9.27 GB | 2.59 s |
| 96 | 2 | 14.09 GB | 18.82 GB | 3.14 s |
| 128 | 1 | 9.55 GB | 12.78 GB | 2.21 s |
| 128 | 2 | 18.83 GB | 22.11 GB | 3.49 s |

- 梯度检查点是硬前提：batch 1 不开必 OOM。
- 真实训练（DDP + Adam + EMA）batch 2 实测 **14.6 GiB/卡**，时间与 batch 1 相同 → 吞吐翻倍。
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 把碎片从 4.5 GB 压到 0.8 GB。
- 4 卡 DDP 冒烟：梯度同步最大差 **0.0**，梯度有限。

## 4. 已定的设计决策

| 决策 | 值 | 理由 |
|---|---|---|
| 架构 | 单模型整场 U-Net（B），非级联（D） | 量级由 U-Net 粗层承载，一次反向扩散 |
| 尺寸/通道 | 704×952 / C=96 / attn 88 | 显存实测；最粗层即全局注意力 |
| 归一化 | **一套**：mu 26.631 / scale 3.084 | 避免 checkpoint 分支；JAXA +0.63 °C 由微调吸收 |
| 时间条件 | day-of-year sin/cos 常数通道 | 域平均 96% 是季节 |
| 帧数 | 本阶段单帧 | 先验证整场扩散能学对量级 |
| batch | 2 / accum 3 / 4 卡 = 有效 24 | 实测 14.6 GiB，吞吐优于 batch1+accum6 |
| 时序（后续） | T2：目标帧全分辨率 + 历史帧粗分辨率 | 24 帧全分辨率约 75 s/步，不可行 |

## 5. 正在跑的实验

| 实验 | 位置 | 配置 | 状态 |
|---|---|---|---|
| baseline | 本地 0/5/6/7 | `uncond_edm_full.yaml`（P_std 1.0） | step ~210，loss 0.041，val_edm 0.890→**0.772** |
| 消融 | 远端 10.16.114.50 4–7 | `uncond_edm_full_pstd13.yaml` | step ~80，loss 0.150 |

产物：`outputs/experiments/20261211_llc_uncond_full_b2_500`、
`outputs/experiments/20261211_llc_uncond_full_pstd13_500`（远端）。
日志：`outputs/llc_uncond_full_b2_500.log`、远端 `outputs/20261211_llc_uncond_full_pstd13_500.log`。

**注意：不要用 loss 直接比两组**——P_std 变宽后高 σ 样本更多，loss 天然更大。
要比 `val_edm`（固定 σ 网格，同定义），并分 σ 段看。

## 6. 待办（按优先级）

1. **跑满 500 步并做架构判据**：不只比 `val_edm`，还要落盘采样、算
   patch 均值直方图 + 生成均值 vs 真值均值的回归斜率。这是判断"整场 + doy 是否
   解决了量级塌缩"的唯一证据。
2. **噪声分布定档**：`P_std=1.0 vs 1.3` 的结果出来后决定；同时 `sigma_max=24`
   在 sigma_data=1.0 下的覆盖（σ>8 约 0.5%、σ=24 约 1e-4）仍需实测去噪曲线。
3. **学习率**：`lr=1e-4` 未验证；整场梯度尺度与 patch 不同。
4. **验证协议**：`--val-sigmas 0.05,0.15,0.45,1.5,5.0` 是按 sigma_data=0.294 定的，
   整场下需要重设。
5. **EMA 半衰期**：10 kimg 照抄自 EDM，小 batch 下评估可能取到未收敛权重（历史坑）。
6. **JAXA 微调**：用观测像素做标签，云下禁止；微调前 200 步先看 −0.63 °C 偏置是否收敛。
7. **时序（T2）**：目标帧全分辨率 + 前 23 帧 240×176 编码，预计 +1–2 GB、~5 s/步。
8. **推理/后验**：整场尺度下 `GaussianObservation` 按像素数平均会把梯度摊薄
   （交接单记的观测 RMSE 0.800 vs 观测误差 0.3），需改 `reduction='sum'` 或按 tile 归一化。
9. **JAXA 云的滞留时间**：决定时序窗口取 24 h / 72 h / 7 d；纯读数据可算。

## 7. 已知坑

- `attach_temporal` 必须在 `.to(device)` **之前**调用，否则 adapter 参数留在 CPU，
  DDP 直接报设备不一致（本轮踩过）。
- T=1 时时序 adapter 不参与前向，DDP 必须 `find_unused_parameters=True`（本轮踩过）。
- 训练脚本要求显式 `--sigma-data`（manifest 里没有实测 patch_std）；整场用 1.0。
- `scp` / `ssh` 起训练常被本会话的权限分类器拦截，需用户用 `!` 前缀执行；
  `scripts/remote_run.sh` 就是为此准备的。
- 远端 0–3 与他人共用（hyt 的 ComfyUI），只操作 lz 自己的 PID。

## 8. 相关产物

- 诊断：`outputs/reports/20261211_sigma_patchmean_scan_n32/patchmean_scan.json`
- 显存：`scripts/mem_probe.py`、`scripts/ddp_probe.py`
- 训练：`outputs/experiments/20261211_llc_uncond_full_b2_500/`、`..._pstd13_500/`
- 远端启动：`scripts/remote_run.sh`
