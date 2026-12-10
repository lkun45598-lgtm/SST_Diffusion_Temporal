# 无条件先验：踩坑与经验（2026-12-10）

本文记录 `train_uncond.py` 这条无条件先验路径从"能跑"到"推理结果不对"过程中
查出的问题、定量证据和修复方式。结论只针对本仓库，数字都可以用文末命令复现。

## 1. `sigma_data` 必须等于 patch 的尺度，不是全域 std（主因）

**现象**：训练 loss 很快掉到 0.13，但生成的场偏平滑；先验在 σ 大的区间几乎只输出均值。

**重要更正**：EDM 加权 MSE 的"理论最优 = 1.0"只在**单样本、独立观测**时成立。
本项目是 24 帧联合去噪，帧间相关约 0.996（时间 std 仅空间 std 的 8.6%），
模型可以把 24 帧平均来抵消噪声，可达 loss 远低于 1。实测 patch 内 std 0.29、
训练 loss 降到 0.01，属于这种多帧冗余的正常结果，**不能据此判定泄漏或 bug**。
所以下文的尺度问题仍然成立，但"loss 应接近 1"这条判据在 24 帧设定下作废。

**根因**：EDM 的 `sigma_data` 应等于训练样本（patch）的尺度，而
`prepare_uncond_llc.py` 最早把 `sigma_data` 写成 1.0（归一化后的单位 std），
但训练样本是 **256×256 patch**，patch 内的海洋温度变化远小于全域。

实测（`cache/llc`，40 帧抽样、256 patch）：

| 量 | 归一化单位 | 物理量 (× 3.084 °C) |
|---|---|---|
| 全域 std | ~1.0 | 3.08 °C |
| **patch 内 std，中位数** | **0.294** | 0.91 °C |
| patch 内 std，均值 / p90 | 0.373 / 0.688 | — |

`sigma_data=1.0` 把 patch 尺度高估了约 3.4 倍。按 `(s/σ_d)²` 估算，最优损失在
σ=0.45 处只有 0.36，σ=1.5 处只有 0.12；只有 σ≈0.05 才接近 1。也就是说
**中高噪声段的训练信号被整体压低 3~8 倍**，而这一段正是决定大尺度/结构的地方。

**连带后果**：
- `c_skip = σ_d²/(σ²+σ_d²)` 在真实"半破坏"点 σ≈0.29 处算出 0.92（正确答案是 0.5），
  网络被迫靠 `c_out` 分支做大幅反向修正，bf16 下数值病态。
- `sigma_max=80` 相对 0.29 的数据尺度是 275 倍，32 步采样里前十几步都在空转，
  真正刻画中尺度的 σ 区间只占最后几步。

**修复**：
- `prepare_uncond_llc.py` 现在实测 patch 内 std（海洋像素、train 帧），写进
  `norm.sigma_data` 和 `norm.patch_std`。
- `train_uncond.py` 新增 `--sigma-data / --sigma-min / --sigma-max` 覆盖，
  旧的 manifest 不用重跑 prepare 也能用校准值重训。
- 等比缩放：`P_mean = log(0.6·σ_d)`，`sigma_max ≈ 80·σ_d`。参考
  `configs/model/uncond_edm_multiscale_calibrated.yaml`。

**判据**：训练稳定后的加权 loss 应落在 1.0 附近（单点或网格平均）。
若远小于 1，先怀疑 `sigma_data` 偏大，而不是"模型很好"。

## 2. 后验似然用 sum 会让 DPS 引导每步都被截断

**现象**：coastal8 推理的 trace 里 `unclipped_guidance_rms` 从 2899 一路降到几百，
但 `guidance_rms` 恒等于 0.081（上限），`corrector_guidance_rms` 也一样。

**根因**：`GaussianObservation.loss` 对像素求和。256 patch 上一个时次上万观测像素，
梯度量级随像素数线性放大，必然触发 `max_guidance_rms`。截断后：

- 实际采样退化成"只保留方向的观测牵引"，先验整理项几乎不起作用；
- Heun 的二阶校正也被同一上限吃掉，二阶精度丢失。

**修复**：`loss` 默认改为对有效像素（块）数取平均，保留 `reduction='sum'` 开关兼容旧行为。
测试里 block 均值的期望已同步改为 0.5。

**经验**：任何进入引导的似然，先看它的梯度 RMS 与先验漂移 `(x-D)/σ` 是否同量级；
差一个数量级以上就说明归一化错了，不要靠阈值去救。

## 3. 单 tile 不能套 Hann 窗

**现象**：`min_weight_sum=1.4e-9`，`overlap_prediction_rms=0.0`。

**根因**：输入本身就是一个 256 patch 时，`TiledDenoiser` 仍按多 tile 的 Hann 权重
归一化，边缘权重趋近 0，再除以自身放大数值误差；单 tile 本来是恒等映射。

**修复**：`positions==[(0,0)]` 且尺寸等于 patch 时直接用全 1 权重。
缓存键也从 `E.data_ptr()` 改成 `(shape, E.sum())`，避免每次 `E.float()` 生成新张量导致永不命中。

## 4. 验证指标不能用随机 σ 抽样

**现象**：100 步时 `val_edm=0.897`，和训练 loss 0.13 差 7 倍，难以判断模型好坏。

**根因**：验证沿用训练时的 `P_mean/P_std` 随机抽 σ，单次 8 个样本方差很大；
配合 `ema_halflife=10 kseq`（约 833 步半衰期），100 步的 EMA 基本还是随机初始化。

**修复**：`train_uncond.py` 验证改成固定 σ 网格（`--val-sigmas`）逐点求平均，
同一组噪声。不同 step 的验证值现在可比。

**经验**：`best_val` 选 checkpoint 时，验证口径必须在训练全程固定；
用随机噪声等级做验证等于每个 step 换一把尺子。

## 5. 静默失效比报错更贵

### 5.1 dmesg 守卫

`run_uncond_multiscale_queue.py` 用 `subprocess.run(['dmesg'])` 检查 soft lockup，
但非 root 下 dmesg 返回非零、stdout 为空，告警集合永远为空，守卫形同虚设，队列照常推进。
现在 dmesg 失败直接 `SystemExit`，让人知道守卫没起作用。

### 5.2 首层卷积静默丢弃

`train.py` 从旧 ckpt 初始化时，条件写成 `not (...) and n_old != 4`，
把任何 4 通道旧 ckpt 都放行；若同时没开 `--fusion`，迁移分支不进，
最后 `strict=False` 静默丢掉首层卷积。现在只放行两条明确规则
（`n_old==4 and --fusion`，或 `--static-geo` 且通道数正好 +3），其余直接报错。

### 5.3 `--static-geo` 单独使用

`over["cond_channels"] = over["cond_channels"] + 3` 在没开 `fusion/global_ctx` 时
`over` 里没有这个键，直接 KeyError。改成 `over.get("cond_channels", 3) + 3`。

### 5.4 频谱诊断条件过严

`evaluate_uncond_prior.py` 只在 `e.all()`（整个 patch 全海洋）时算 PSD，
而模型域有陆地，这个条件几乎永不成立，高频诊断长期为空。
现在用 mask 加权的 Hann 频谱，并做能量归一化。

## 6. 队列没跑完就下结论

`20261210_llc_uncond24_multiscale_b12_framechunk` 的 `ckpt_last` 停在 **step 100**，
队列进程已死，`smoke_generation` 阶段从未产出。任何"先验不行"的判断都要先确认
实际训练步数，以及生成检查是否真的跑过。

## 复现命令

```bash
# patch 尺度 / 理论最优损失
python scripts/diag_prior_scale.py \
  --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
  --sigmas 0.05,0.15,0.45,1.5,5.0

# 校准版训练（需要用户明确授权 GPU）
python -m torch.distributed.run --standalone --nproc_per_node=4 train_uncond.py \
  --config configs/model/uncond_edm_multiscale_calibrated.yaml \
  --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
  --out outputs/experiments/YYYYMMDD_HHMM_llc_uncond24_calibrated \
  --steps 5000 --batch 1 --accum 3 --workers 0 --bf16 --frame-chunk 4 \
  --save-every 25 --val-every 250 --sigma-data <实测 patch_std>
```
