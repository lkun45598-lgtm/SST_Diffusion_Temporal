# 交接：无条件 SST 先验（2026-12-10）

新对话先读本文件，再读 `AGENTS.md`、`docs/LESSONS_20261210_PRIOR.md`。

## 0. 一句话现状

无条件 24 帧先验的**尺度校准已完成**，两条训练在跑/待重启：
本地单帧预热停在 step 110（进程已退出，需重启），远端 24 帧 baseline 只记录到 step 1（需确认是否卡住）。

## 1. 目标与路线

- 研究目标不变：条件扩散重建 SST 云洞，重点是细尺度/高频。
- 当前支线：先用**无条件 24 帧先验**学 SST 场本身的联合分布，推理时用 DPS 注入观测。
- 用户 2026-12-10 定的顺序：**先单帧训练，再加多帧时序**（stage A → stage B）。
- 明确不加频率模块，先把 baseline 跑通。

## 2. 已确认的诊断结论（有数字）

### 2.1 `sigma_data` 应取 patch 尺度，不是 1.0

- `prepare_uncond_llc.py` 原来写死 `sigma_data=1.0`，但 256 patch 内海洋 std 中位数只有 **0.294**（实测，`scripts/diag_prior_scale.py`）。
- 后果：preconditioning 与 loss 加权错位，中高噪声段训练信号被压低 3~8 倍。
- 修复：prepare 现在实测 patch std 写入 `norm.sigma_data` / `norm.patch_std`；`train_uncond.py` 支持 `--sigma-data` 覆盖。
- **注意**：EDM「最优 loss=1.0」只在单帧独立观测时成立；24 帧帧间相关约 0.996（时间 std 仅空间 std 的 8.6%），loss 远低于 1 是正常的，不是泄漏。

### 2.2 后验似然用 sum 导致引导被截断

- `GaussianObservation.loss` 原来对像素求和，256 patch 上万像素 → 梯度放大 1e4 倍 → DPS 每步被 `max_guidance_rms` 截断（实测 2899 → 0.081）。
- 已改为默认按有效像素数取平均（保留 `reduction='sum'`）。

### 2.3 其他已修

- `train.py`：`--static-geo` 单独使用不再 KeyError；首层卷积不再静默丢弃。
- `recon_full_llc.py`：优先读 config 的 `static_geo`。
- 队列 dmesg 守卫失败会显式停止。
- `evaluate_uncond_prior.py`：频谱不再要求全海洋。
- 单帧训练：`frames=1` 时时序 adapter 恒等 → DDP 未使用参数报错，已用 `find_unused_parameters=(frames==1)` 修复。

## 3. 代码改动（未提交）

- 修改：`train.py`、`train_uncond.py`、`training/uncond_edm.py`、`training/uncond_posterior.py`、`training/uncond_dataset.py`、`scripts/prepare_uncond_llc.py`、`scripts/evaluate_uncond_prior.py`、`scripts/recon_full_llc.py`、`scripts/run_uncond_multiscale_queue.py`、`tests/test_uncond_posterior.py`。
- 新增：`configs/model/uncond_edm_multiscale_calibrated.yaml`、`..._calibrated_single.yaml`、`scripts/diag_prior_scale.py`、`scripts/sync_to_remote.sh`、`scripts/remote_*.sh`、`docs/LESSONS_20261210_PRIOR.md`。
- 测试：`pytest tests/` 18 passed。

## 4. 实验状态

### 本地（0/5/6/7，GPU 1-4 被他人占用）

- 单帧预热 `outputs/experiments/20261210_llc_uncond_single_calibrated_b64`
  - 配置 `uncond_edm_multiscale_calibrated_single.yaml`（frames=1）
  - batch 8 / accum 2 / 有效 64，`--sigma-data 0.294 --clip-grad 10`
  - **停在 step 110，进程已退出**（会话结束被停），显存 8.7 GB，约 1.9 s/步
  - 需重启，见 §5

- 24 帧 300 步 pilot `..._calibrated_clip0`
  - `val_edm` 100/200/300 = 4.68 / 4.25 / 3.78，稳定下降，方向正确
  - 未续到 5000 步

### 远端 10.16.114.50（sustocean，GPU 4-7）

- 代码、`cache/llc`（26 GB）、`data_24x1h_remote/manifest.json` 已同步
- 24 帧 baseline `outputs/experiments/20261210_llc_uncond24_calibrated_b12` 已启动
- **只记录到 step 1**（loss 3.4555823802948，与本地一致），四卡 100%，GPU6 显存 23.3 GB（临界）
- **需确认是否卡住**：metrics 每 10 步才写一次，若几分钟内仍无 step 10，视为异常

## 5. 待办（按顺序）

1. **确认远端是否在推进**：
   ```bash
   ssh 10.16.114.50 'tail -3 /home/lz/SST_Diffusion_Temperol/outputs/experiments/20261210_llc_uncond24_calibrated_b12/metrics.jsonl'
   ```
   若停在 step 1，杀掉重来（远端启动脚本 `scripts/remote_launch_24.sh`，注意 GPU6 显存临界，可把 `--frame-chunk 4` 保持、或降 `P_std`/加 `PYTORCH_CUDA_ALLOC_CONF`）。

2. **重启本地单帧预热**（进程已死，目录已存在，用新目录名或先删）：
   ```bash
   cd /data1/user/lz/SST_Diffusion_Temperol
   CUDA_VISIBLE_DEVICES=<0,5,6,7 的 UUID> python -m torch.distributed.run --standalone --nproc_per_node=4 \
     train_uncond.py --config configs/model/uncond_edm_multiscale_calibrated_single.yaml \
     --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
     --out outputs/experiments/20261210_llc_uncond_single_calibrated_b64_v2 \
     --steps 3000 --batch 8 --accum 2 --workers 0 --bf16 --grad-ckpt \
     --save-every 50 --val-every 250 --sigma-data 0.294 --clip-grad 10 \
     --val-sigmas 0.05,0.15,0.45,1.5,5.0
   ```
   （本地 GPU 0,5,6,7 的 UUID 见 `nvidia-smi --query-gpu=index,uuid --format=csv,noheader`）

3. **单帧跑完后做纯生成验证**（第一层判断先验好坏）：
   ```bash
   python scripts/evaluate_uncond_prior.py --ckpt <ckpt_best.pt> \
     --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
     --out outputs/reports/... --n 4 --steps 32
   ```
   比较均值/std/分位数、梯度 RMS、三档 PSD、1h/6h/12h 增量与时间相关。

4. **阶段 B：单帧权重 → 24 帧时序微调**：
   ```bash
   python -m torch.distributed.run --standalone --nproc_per_node=4 train_uncond.py \
     --config configs/model/uncond_edm_multiscale_calibrated.yaml \
     --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
     --out outputs/experiments/YYYYMMDD_HHMM_llc_uncond24_from_single \
     --init-from <单帧 ckpt> --steps 3000 --batch 1 --accum 3 --workers 0 --bf16 --frame-chunk 4 \
     --save-every 50 --val-every 250 --sigma-data 0.294 --clip-grad 0
   ```
   `--init-from` 用 strict=True 加载，结构需与多帧配置一致（单帧配置已保留同一 multiscale temporal 块）。

5. **做「单帧先训 vs 直接 24 帧」对照表**：共同子集、固定 σ 网格、单列高频指标。

6. **清理死代码（未完成，被权限拦截）**：
   ```bash
   tar czf outputs/reports/_archive/deleted_20261210.tar.gz \
     scripts/run_uncond12x2h_queue.py configs/model/uncond_edm12x2h.yaml \
     scripts/diagnose_uncond_fit.py scripts/score_uncond.py scripts/autotune_uncond.py \
     docs/AUTOTUNE_PLAN.md docs/AUTOTUNE_STATUS.md
   rm -f <同上>
   ```
   后验脚本对 autotune 的依赖已解耦，删了不会崩。

## 6. 关键约定与坑

- `sigma_data` 必须等于 patch 尺度（约 0.294），不是 1.0。
- 两个阶段的 loss 不可直接比：单帧下限 1.0 量级，多帧因冗余更低。
- 梯度裁剪：校准后 λ 放大约 12 倍，旧 `clip 1.0` 等于每步卡死；当前用 `clip 10`（单帧）/`clip 0`（24 帧）。
- 单帧批次可大（8.7 GB @ batch 8×2），24 帧每卡只能 batch 1。
- Claude 在本会话**无法** `kill` 进程、无法向远端写文件（权限策略拦截）；杀进程、远端 rsync/启动都需用户手动执行。
- 远端 manifest 路径已改为 `/home/lz/...`，原 `/data1/...` 版本不能直接用。
- 采样 init 从 `sigma_max` 起步，校准配置已降到 24。

## 7. 相关文件

- 经验记录：`docs/LESSONS_20261210_PRIOR.md`
- 诊断脚本：`scripts/diag_prior_scale.py`
- 校准配置：`configs/model/uncond_edm_multiscale_calibrated*.yaml`
- 远端脚本：`scripts/remote_launch_24.sh`、`scripts/remote_launch_single.sh`、`scripts/sync_to_remote.sh`
- 旧状态：`docs/UNCOND_EDM_STATUS.md`、`docs/SOFT_LOCKUP_FIX.md`
