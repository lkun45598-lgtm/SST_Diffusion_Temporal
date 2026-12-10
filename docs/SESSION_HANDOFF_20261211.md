# 交接：无条件 SST 先验 + 谱损失对照（2026-12-11）

新对话先读本文件，再读 `AGENTS.md`、`docs/SESSION_HANDOFF_20261210_PRIOR.md`。

## 0. 一句话现状

单帧无条件先验（stage A）在本地跑到 step 2710/20000，`val_edm` 从 0.317 降到 0.10 量级；
谱损失对照臂（B）在远端 0-3 卡从零开跑；远端 4-7 的 24 帧基线（B0）跑到 step 620。
**核心结论：先验还没训好，谱形明显偏离真值，暂时不要调 DPS 参数。**

## 1. 当前在跑的三个训练

| 机器 | 卡 | 实验目录 | 关键参数 | 进度 |
|---|---|---|---|---|
| 本地 | 0/5/6/7 | `outputs/experiments/20261210_llc_uncond_single_v3_b16` | 单帧，batch 16 × accum 2，有效 128，20000 步 | step 2710 |
| 远端 10.16.114.50 | 4-7 | `..._20261210_llc_uncond24_calibrated_b12_v2` | 24 帧，batch 1 × accum 3，有效 12，5000 步，从 step 100 续 | step 620 |
| 远端 10.16.114.50 | 0-3 | `..._20261211_llc_uncond_single_spec_b128_scratch` | 单帧 + 谱损失 λ=0.1，20000 步，从零 | step 10 |

三者的数据划分都是 LLC 逐月 8:1:1（帧级 79.99/10.04/9.97），窗口不跨段。

## 2. 本次代码改动

### `training/uncond_edm.py`
- **`uncond_edm_loss_parts()`**：一次前向返回 `total / mean / dev` 三个加权和 + `tvar_ratio`
  （预测帧间 std ÷ 真值帧间 std）。三者满足 `total == mean + dev` 的**精确恒等**
  （时均与时间偏差在时间维正交、掩码逐帧相同），不是近似。
- **`uncond_edm_loss_spectral()`**：EDM 损失 + 各尺度能量匹配项
  `L_spec = mean_k (log⟨band_k(pred)²⟩ − log⟨band_k(truth)²⟩)²`，尺度 k=3/9/21 像素。
  **只约束能量不约束相位**，相位仍由 EDM 项负责；用对数比避免大尺度压死小尺度。
- **`_bandpass()`**：盒式低通的残差，replicate 填充；支持 5D（内部把帧维压平）。
- 修了标量 `sigma` 不能广播到整批的缺陷（原 `uncond_edm_loss` 也有此假设，只是没被测到）。

### `train_uncond.py`
- 验证指标**写进 `metrics.jsonl`**（原来只 print 到 stdout，会话一断就丢）：
  `val_edm` / `val_mean`，多帧时加 `val_dev` / `val_tvar`。
- `--val-n` 默认 **64**（原来硬编码 8；val 共有 690 个合法窗口，8 个不足以选 best）。
- `sigma_data` 断言：manifest 没有 `patch_std` 又没传 `--sigma-data` 时**直接报错退出**，
  不再静默使用旧值 1.0（当前 manifest 里仍是 1.0，全靠命令行覆盖）。
- `assert frames in (1,12,24)` 放开为 `1 <= frames <= sequence_frames`。
- `--spectral-lam` / `--spectral-bands`：谱损失开关（默认 0 = 纯 EDM）。
  **故意不写进 config**，避免改动 checkpoint 记录的 `cfg` 破坏 `--resume`。
- **`--resume` 断言放宽**：原来整体比较 `data_manifest`，跨机器分叉时缓存路径和文件哈希
  必然不同；现在只校验 `norm`（mu/scale/sigma_data）、网格 `shape`、`sequence_frames`、
  `stride_hours`，路径不同时打印提示。

### `scripts/evaluate_uncond_prior.py`
- 新增 **`denoise_rmse()`**：固定 σ 下的去噪 RMSE（°C），并给出"完全不去噪"的对照值
  `σ·scale`。这是唯一有明确物理解释的指标——无条件先验不能拿"生成样本 vs 某张真值"算 RMSE。
- 新增 `--device`（训练占满 GPU 时可用 cpu）和 `--threads`（原来硬编码 2 线程，
  本机 256 核白白浪费）。
- 修了两个会让人白等一小时的 bug：
  - 数据集没传 `frames`，单帧 ckpt 被当成 24 帧模型跑（慢 24 倍且诊断无意义）；
  - `ck['data_manifest'] == ds.manifest` 永远不成立（训练时覆盖过 sigma_data），
    改为只比较归一化与形状。

### `scripts/dps_demo_single.py`（新增）
单帧 DPS 演示：随机抽 N% 海洋像素作观测，跑 "先验漂移 + σ·λ·∇L" 的 Heun，
复用 `GaussianObservation`，带 `--stop-sigma` 引导退火开关。
（24 帧版 `posterior_heun_sample` 把帧数写死为 24，单帧跑不了，故单独实现。）

### 测试
- `tests/test_uncond_loss_parts.py`：4 项，全过。
- `tests/test_uncond_spectral_loss.py`：5 项，全过（λ=0 与纯 EDM 逐位一致、项恒非负、
  梯度有限等）。
- **`pytest tests/` 全量会挂起**（进程仍在跑但无输出），卡在旧测试里某一项，
  与本次改动无关，尚未排查。

## 3. 有数字的诊断结论

### 3.1 单帧先验的去噪能力（step 1700–2100 的权重）

| σ | 去噪 RMSE | 完全不去噪 | 提升 |
|---|---|---|---|
| 0.05 | 0.025 – 0.041 °C | 0.154 | 4–6× |
| 0.15 | 0.045 – 0.078 °C | 0.463 | 6–10× |
| 0.45 | 0.074 – 0.146 °C | 1.388 | 10–19× |
| 1.5 | 0.136 – 0.259 °C | 4.626 | 18–34× |

**σ=1.5 那档不能当真**：EDM 预条件里 `c_skip = σd²/(σ²+σd²)` 在高 σ 只剩 0.037，
输入噪声本身就被压掉了，大部分是预条件的功劳。有信息量的是 σ=0.05–0.45。

### 3.2 谱形是错的（核心问题）

固定 ckpt（step 2100）、同一 val 样本，相对真值的能量比：

| | 中频 | 高频 | 梯度 RMS |
|---|---|---|---|
| 先验采样 | 1.87× | 3.05× | 1.64× |
| DPS（g=20） | 0.36× | 0.34× | 1.32× |
| DPS（σ<0.3 停引导） | 0.36× | 0.35× | 1.32× |

- **先验自己高频过量 3 倍**（偏噪声状，不成锋面）；
- **DPS 又把中高频压到三成**（大色块、边界清楚、内部发闷）；
- 梯度 1.32× 但高频 0.34× 同时成立 → 说明是"陡边缘 + 平滑内部"，缺的是细尺度纹理；
- **引导退火几乎无效**（最大像素差异 0.014 °C），说明纹理是在**高 σ 阶段**丢的，不是在最后几步。

### 3.3 DPS 的 guidance_scale 与观测密度耦合

1% 观测（634/62940 像素）下：

| guidance | 未观测区 RMSE | 观测点 RMSE | 场均值 |
|---|---|---|---|
| 1（默认） | 2.14 | 2.11 | 26.7 |
| 20 | 0.28 | 0.27 | 28.9 |
| 100 | 0.22 | 0.17 | 28.7 |
| 真值 | — | — | 28.7 |

原因：似然按**有效像素数平均**，观测越稀疏每个像素的梯度被摊得越薄。σ=0.1 时引导项
≈ 0.16% 的漂移，等于没开。`docs/POSTERIOR_PLAN.md` 当初为防梯度爆炸改成平均，代价就是这个。
**结论：guidance 不是可以固定的超参，必须和观测密度一起标定。**

### 3.4 训练曲线

单帧 stage A 的 `val_edm`：

```
500 → 0.3166
1000 → 0.1267
1500 → 0.1217
2000 → 0.0967
2500 → 0.1070   （小幅回升，属正常波动）
```

2000 步那一下降了 21%，说明先验**还没饱和**。

### 3.5 EMA 半衰期（曾踩过的坑）

`decay = 0.5**(effective_batch / (halflife_kseq*1000))`。
- 有效 batch 12（旧 v2）→ 半衰期 **833 步**，650 步时 EMA 里还有 60% 是初始化权重，
  那时的 `ckpt_best`（best_val 2.85）完全不可信；
- 有效 batch 128（现在）→ 半衰期 **78 步**，正常。

## 4. 待办（按优先级）

1. **等 B 臂 step 500 的对比数字**（约 40 分钟后），和 stage A 的 0.3166 对照；
   同时确认 `metrics.jsonl` 里有 `spec` 字段。
2. **谱诊断跟训**：stage A 到 5000、10000 各做一次（固定 ckpt、4 个固定 val 样本、
   同一套中频/高频能量比）。判据：
   - 比值从 3.0 往 1.0 收敛 → 方向对，继续跑；
   - 一直卡在 3 倍 → 训练预算不足或结构需要改（注意力扩到 64×64、256 层加通道）。
   **具体做法**：复制 `ckpt_last.pt` 到固定路径（它每 100 步被覆盖），
   跑 `scripts/evaluate_uncond_prior.py` 后用同样的谱分析脚本对比。
3. **B 臂 vs A 臂在 step 5000 / 10000 的正式对照**：谱比 + 去噪 RMSE + val_edm。
4. **观察 24 帧 B0 的 `val_tvar`**：step 500 时是 **3.53**（模型帧间差异是真值的 3.5 倍），
   如果往 1.0 收敛说明时序在学；如果一路不降才是结构问题。
5. **排查 `pytest tests/` 挂起**（进程 3437015，与本次改动无关）。
6. 清理 `outputs/experiments/_smoke_val`（1 GB，`rm` 曾被权限拦，需用户执行）。

## 5. 关键约定与坑

- **`sigma_data` 必须等于 patch 尺度 0.294**，不是 1.0；manifest 里存的仍是旧值，
  训练靠 `--sigma-data` 覆盖，现在有断言兜底。
- **跨机器分叉/续跑**：`--resume` 只校验 norm/shape/窗口长度/步长，不比较缓存路径。
- **对照实验必须逐项对齐**：seed、batch、accum、world size。数据索引是
  `SeedSequence([seed, rank, index])` + `sampler=range(offset*accum*batch, ...)`，
  任何一项不同轨迹就岔开，比出来的差异不能归因。
- **无条件先验不能算"生成 vs 单张真值"的 RMSE**，只能算：(a) 固定 σ 的去噪 RMSE，
  (b) 分布/谱统计与 static/shuffled 基线对比。
- **本地 GPU 无余量**：stage A 占 0/5/6/7 共 22.6/24.5 GiB。评估只能用 1-4 卡
  （lzy 的任务，各剩 11 GiB，评估需 2-4 GiB），或等训练结束。GPU0 上跑评估会 OOM。
- **本会话无法 kill 进程、无法写远端**：`kill`/`rsync` 到远端/起远端进程都会被权限拦，
  需要用户自己执行（用 `!` 前缀）。
- **DPS guidance 与观测密度耦合**，不能固定一个值用到真实 JAXA 上。
- 谱损失的 λ 是命令行参数，**不要写进 config**，否则破坏 resume 断言。

## 6. 相关文件

- 谱损失：`training/uncond_edm.py::uncond_edm_loss_spectral`
- DPS 单帧演示：`scripts/dps_demo_single.py`
- 先验评估：`scripts/evaluate_uncond_prior.py`（含 `denoise_rmse`）
- 对照臂启动脚本：`scripts/remote_launch_spec_b.py`
- 诊断产物：`outputs/reports/20261210_uncond_single_v3_eval_gpu2/`（4 样本完整统计）、
  `outputs/reports/20261210_dps_demo_*`（DPS 谱比对照）
- 前一份交接：`docs/SESSION_HANDOFF_20261210_PRIOR.md`、`docs/LESSONS_20261210_PRIOR.md`
