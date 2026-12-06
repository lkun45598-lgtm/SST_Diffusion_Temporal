# 会话交接（2026-12-06）

新对话从这里开始。顺序：本文件 → `AGENTS.md` → `docs/implementation_plan.md`。
上一份 `docs/SESSION_HANDOFF_20261205_EVE.md` 的 §2/§3（EMA 坑、误差诊断）仍然有效，
其 §6.2（P_mean 筛选）**已在本轮执行完毕**，结论见本文 §2。

---

## 1. 一句话现状

**P_mean 从 −1.2 调到 +1.2 彻底解决了"向全局均值回归"的低频偏差。** Stage 1 正式模型
（20000 步）在 patch 上 RMSE **0.256 °C**（线性插值 0.392），整场重建 **0.730 °C**
（整场线性插值 0.867）。整场误差集中在北部锋面 3 个块（占 15% 像素），那里当帧完全没有观测，
属于信息缺失而非模型缺陷。**时间划分（8:1:1）已实现，但正式模型尚未用干净划分重训。**

---

## 2. P_mean 扫描（本轮核心结论）

`train.py` 之前**没有** `P_mean`/`P_std` 的命令行参数：`baseline.yaml` 里那两行是死配置，
`edm_loss` 用的是函数默认值（数值恰好相同，所以历史实验未受影响）。本轮已接通。

扫描协议：每组 3000 步，`--center visible --norm-scale 1.244`，等效 batch 16，其余完全一致。

| P_mean | σ 中位数 | 平台 | 3000 步单样本 RMSE (°C) |
|---|---|---|---|
| −1.2（原值） | 0.30 | A100 4 卡 | 1.312（5k）、0.733（10k）—— 收敛慢 |
| −0.4 | 0.67 | 4090 4 卡 | 1.030 |
| +0.4 | 1.49 | 4090 4 卡 / A100 单卡 | 0.549 / 0.617 |
| **+1.2** | **3.32** | 4090 4 卡 | **0.413 ← 最优** |
| +2.0 | 7.39 | 4090 4 卡 | 0.469 |
| +2.8 | 16.4 | 4090 4 卡 | 0.675 |

拐点在 +1.2 附近。P_mean 过大时 σ<0.5 的低噪声段几乎抽不到（+2.8 时只剩 0.2%），
细节收尾没练够，梯度相对误差从 0.033 恶化到 0.218、高频占比从 0.005 升到 0.020。

**机理**：原设定 −1.2 下 σ>10 的训练样本只占 0.2%，而采样必须从 σ=80 一路降到 0。
大 σ 段决定大尺度结构，没练过就会向全局均值回归。这解释了 2026-12-05 诊断出的
"云洞偏差与可见均值偏离全局 mu 相关 −0.738"。

---

## 3. 正式模型 `b1_pm12`（已完成）

```
远端 /mnt/disk_x/lz/SST_Data/outputs/experiments/20261205_1816_mur_b1_pm12/
CUDA_VISIBLE_DEVICES=2,5,6,7 python -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 --tag b1_pm12 \
  --center visible --norm-scale 1.244 --ema-halflife 10 --p-mean 1.2 --p-std 1.2 --keep-every 5000
```
**注意：这组是用 `--split all`（旧默认）训练的，即训练时见过 val/test 的日期。**

用 `--weights model`、固定验证集 seed 20261205 评估：

| checkpoint | 步数 | RMSE (n=8) | MAE | 梯度相对误差 | 高频占比（真值 0.003–0.005） |
|---|---|---|---|---|---|
| step005000 | 5k | 0.827 | 0.620 | 0.058 | 0.007 |
| step010000 | 10k | 0.257 | 0.182 | 0.021 | 0.003 |
| **step015000** | **15k** | **0.228** | 0.167 | 0.028 | 0.004 |
| step020000 | 20k | 0.242 | 0.169 | 0.025 | 0.003 |

**扩到 n=32 后（更可靠，汇报用这组）**：all 0.256 / val 0.256 / test 0.246。
之前的 0.228 是小样本波动，不要再用。

参照系：Delaunay 线性插值 patch 上 **0.392**；旧 global 模型 20000 步 1.006。

---

## 4. 整场重建：已打通，但误差集中在无观测区

新增 `scripts/recon_full.py`：951×701 整场按 256 分块、stride 128 重叠推理，
逐块 `center=visible` 中心化后还原 °C，余弦权重拼接。

```
python scripts/recon_full.py --ckpt <ckpt> --nsamples 8 --reinject --tag <tag>
# 可选 --center smooth --smooth-sigma N（测试用，结论是没用，见 §5）
```

2026-11-29、JAXA 真实云掩码覆盖海域 58%、K=8 后验均值：

| 区域 | 像素占比 | 模型 RMSE | 整场线性插值 RMSE |
|---|---|---|---|
| 全部 | 100% | **0.730** | 0.867 |
| 去掉最差 3 块 | 85% | **0.257** | 0.238 |
| 仅最差 3 块 | 15% | 1.770 | 2.151 |

- 平均偏差只有 **+0.063** → 低频系统性回归已经没有了
- 最差 3 块：`(0,640)` 26.4°N/119.4°E、`(0,695)` 26.4°N/120.5°E、`(128,128)` 23.9°N/109.1°E
  （**第三块海域只占 2%、可见像素仅 252 个，是分块几何造成的统计假象，应考虑剔除**）
- **注意：在容易的 85% 区域模型略输线性插值（0.257 vs 0.238）。** 模型优势只在锋面难块。
- 图：`outputs/reports/figures/full_pm12_s15k.png`（本地一份，未进 Git）

---

## 5. 整场诊断：全局信息缺失是否为瓶颈（结论：否）

逐块统计（`outputs/reports/full_tile_diag.csv`，30 块）：

| 关系 | 相关系数 |
|---|---|
| 块 RMSE ↔ 可见均值相对块真值均值的偏移 | **0.77** |
| 块 RMSE ↔ 块内梯度强度 | 0.78 |
| 块 RMSE ↔ 云覆盖率 | 0.48 |
| bias ↔ (云洞真值均值 − 可见均值) 的回归斜率 | **−0.37** |

斜率 −0.37 表示模型只修正了约 63% 的局部均值偏移，剩下 37% 漏进云洞。

**已排除的三条路（都有实测）：**

1. **推理期换中心值（大尺度归一化卷积）——失败。**
   σ=64 时整场 RMSE 0.816、σ=128 时 0.963，都比 visible 的 0.730 差。
   原因：`corr(平滑块均值−可见均值, 真值块均值−可见均值) ≈ −0.01/−0.10`，
   平滑场根本预测不出块均值的真实偏移，还给输入引入了 OOD 偏移。
2. **整场一次性输入——不可行且无益。**
   实测 256×256 推理 0.69 GiB / 训练 4.96 GiB；952×704 训练 >47 GiB 直接 OOM，
   且 U-Net 要求输入是 8 的倍数（951×701 需 padding 到 952×704）。
   更关键：感受野固定，整场输入只消除接缝，不增加每个像素的可见范围。
3. **"分块切断了附近观测"——未发生。** 因 stride 128 有 50% 重叠，每个像素被最多 4 块覆盖：
   **块内到最近观测距离与全场距离相差 >16 px 的像素占比 0.0%**；仅 1 块被判"无可见像素"跳过
   （`(128,0)`，630 个海域像素，由相邻块补上，无空洞）。

**按到最近观测的距离分档（决定性证据）：**

| 距离 | 像素占比 | 模型 RMSE | 插值 RMSE | 模型−插值 |
|---|---|---|---|---|
| 0–4 px | 37.2% | 0.102 | 0.070 | +0.033 |
| 4–8 px | 19.2% | 0.217 | 0.204 | +0.014 |
| 8–16 px | 19.7% | 0.322 | 0.345 | −0.023 |
| 16–32 px | 14.4% | 0.572 | 0.724 | −0.151 |
| 32–64 px | 7.8% | 1.637 | 2.014 | −0.377 |
| 64–128 px | 1.7% | 3.781 | 4.384 | −0.603 |

**距离越远，模型相对插值赢得越多** → 瓶颈不是"看不到更远"，而是"更远的地方也没有观测"。

**真正的信息空洞**：27°N 以北整条带当帧零观测（可见像素最北 26.96°N，云洞最北 29.00°N），
云洞中 15% 的像素比该区所有可见值都冷，这批像素 RMSE **3.99 °C**，属于纯外推。
**只有时间信息（Stage 2）能解决。**

---

## 6. 本轮代码改动

| 文件 | 改动 | 说明 |
|---|---|---|
| `train.py` | 新增 `--p-mean` / `--p-std`（默认读 model config）；新增 `--split`（默认 `train`） | 写入 `config.yaml`；日志打印划分范围 |
| `training/dataset.py` | 新增 `split` 参数、`split_labels()`、`split_bounds()`、`SPLIT_FRAC`、`SPLIT_MODE` | 见 §7 |
| `scripts/evaluate.py` | 新增 `--split`（**默认 `val`**） | 旧数字是 `all`，比较时必须显式 `--split all` |
| `scripts/plot_recon.py` | 新增 `--split`（默认 `val`） | 同上 |
| `scripts/recon_full.py` | **新增**：整场分块重建 + 拼接 + 出图 + 存 recon npy | 支持 `--center visible|smooth` |
| `README.md`、`AGENTS.md`、`docs/*` | 删除全部第三方来源与许可表述（用户 2026-12-06 要求） | 全仓库已搜不到 EDM/STeP 等字样 |

已推送到 `https://github.com/lkun45598-lgtm/SST_Diffusion_Temporal`（本地 `master` → 远端 `main`）。
`outputs/reports/figures/` 下的 png/pdf 按 AGENTS.md 不进 Git，汇报时从本地取。

---

## 7. 数据划分：按时间 8:1:1（新增，重要）

`SSTDataset(..., split="train"|"val"|"test"|"all")`。多帧窗口要求窗口内所有帧同一标签，
所以 **Stage 2 的 11 帧窗口不会跨段泄漏**。划分方式按数据源配置（`SPLIT_MODE`）：

- **MUR / JAXA：`chrono`** 整体按时间顺序 8:1:1
- **LLC：`monthly`** 每个自然月内部按时间顺序 8:1:1（用户 2026-12-06 指定）
  —— 因为 LLC 只有约 14 个月，整体切会让 val/test 全落在秋季

| 数据源 | train | val | test |
|---|---|---|---|
| MUR | 2002-06-01 → 2022-01-04（7158 起点） | 2022-01-05 → 2024-06-17（895） | 2024-06-18 → 2026-11-29（895） |
| LLC（T=1 / T=11） | 2011-09-13 → 2012-08-21（8247 / 8087） | 每月内 10%（1035 / 885） | 每月内 10%（1028 / 878） |
| JAXA（T=1 / T=11） | 2015-07-07 → 2023-05-02（28433 / 21012） | 2023-05-02 → 2024-04-14（6527 / 5753） | 2024-04-14 → 2025-03-30（5289 / 4484） |

**已验证**：三段两两无重叠、比例 0.8/0.1/0.1、`split="all"` 与改动前逐样本完全一致。

---

## 8. 下一步（按优先级）

### 8.1 立即：用干净划分重训 Stage 1（**未做，等你确认**）

上一版 `b1_pm12` 是用 `all` 训的，val/test 日期都见过。需要：

```bash
CUDA_VISIBLE_DEVICES=2,5,6,7 nohup $PY -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 --tag b1_pm12_split \
  --center visible --norm-scale 1.244 --ema-halflife 10 --p-mean 1.2 --p-std 1.2 \
  --keep-every 5000 --split train > outputs/b1_pm12_split.log 2>&1 &
```
约 4–5 小时（A100，751–990 ms/step，取决于是否被别人抢算力）。
**在 val 上选 checkpoint，只在 test 上报一次。** 判据：test 上若仍是 0.25 左右，
说明模型学的是空间统计规律而非记忆具体日期；若明显变差，则此前所有数字偏乐观。

### 8.2 然后：Step 4 频率诊断

AGENTS.md 的顺序要求，也是后面所有"高频恢复"结论的依据。建议直接在**整场重建结果**上做
（`full_*_recon.npy` 已保存），而不是只用 8 个 patch。要出：径向/方向功率谱、
LH/HL/HH 子带误差、梯度幅值与方向误差、按频段分解的 RMSE。

### 8.3 整场评估口径要做两处修正

1. **剔除近乎全陆地的块**（海域占比 <5%，如 `(128,128)` 只有 2%）。
2. **把云洞像素拆成两档报**：真实值落在可见值范围内（内插，模型该擅长）
   与落在范围外（外推，信息不足）。现在混在一起平均会掩盖真实水平。

### 8.4 推理鲁棒性（小改动）

`recon_full.py` 的"可见 <5% 就整块跳过"过于粗糙；可降到 1%，或把 stride 做成可调
（默认仍 128）。注意 stride 64 会让块数从 35 涨到约 77、推理时间翻倍。

### 8.5 可选：云掩码库按时间切

`cloudmask.py` 从全部 JAXA 帧随机抽云形状，MUR/LLC 训练时可能用到 2024–2025 的真实云。
云形状只是几何遮挡、不含 SST 值，泄漏风险很低；要严格的话让训练只用 JAXA train 段的云。

### 8.6 Stage 2：11 帧时间信息（真正能解决北部无观测带）

`train.py` 已有 `--temporal / --init-from / --joint-ratio / --freeze-spatial-steps`，
但只过冒烟测试。这是补上"当帧零观测"区域的唯一途径。

---

## 9. 坑（本轮新增）

1. **`evaluate.py` / `plot_recon.py` 的 `--split` 默认已改成 `val`。** 和 2026-12-06 之前的
   任何数字比较都必须显式加 `--split all`，否则不是同一个验证集。
2. **单样本 RMSE 对小样本数敏感**：n=8 时 0.228，n=32 时 0.256。汇报统一用 n=32。
3. **`--save-every 0` 会除零崩溃**（`save_every` 未做 0 保护）。smoke 测试请传 `--save-every 500`。
4. **ssh 里用 `pgrep -f "关键词"` 会匹配到 ssh 自己的 `bash -c` 命令行**，`pkill` 会杀掉自己。
   一律写成 `"[t]orch.distributed.run.*tag"` 的方括号形式。
5. **排队脚本不要用 `while pgrep` 自等**（脚本自身命令行含该关键词会永远等下去）。
   本轮已踩过一次，白等 30 分钟。用 PID 文件或 `kill -0 <pid>`。
6. **U-Net 要求输入边长为 8 的倍数**（`channel_mult` 有 4 层），951×701 必须 padding。
7. **整场推理耗时**：35 块 × K=8 × 32 步，A100 上约 8 分钟一帧。
8. 其余旧坑（EMA 500 kimg、`--weights` 默认 model、`E`/`V` 5 维需 `flatten(0,1)`）见
   `SESSION_HANDOFF_20261205_EVE.md` §8。

---

## 10. 命令速查

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

ssh lz@10.16.46.215          # A100，代码与缓存在 /mnt/disk_x/lz/SST_Data
nvidia-smi                   # 本机 8×4090（24 GB）；远端 8×A100（80 GB）

# 评估（新默认 val；要与历史比加 --split all）
CUDA_VISIBLE_DEVICES=N $PY scripts/evaluate.py --ckpt <ckpt> --mode sample --n 32 \
  --reinject --weights model --split test --tag <tag>

# 整场重建
CUDA_VISIBLE_DEVICES=N $PY scripts/recon_full.py --ckpt <ckpt> --nsamples 8 --reinject --tag <tag>

# 插值基线
$PY scripts/baseline_interp.py --stage mur --n 8
```

---

## 11. 新对话建议的第一句话

> 读 `docs/SESSION_HANDOFF_20261206.md`。Stage 1 的 P_mean 调优已经完成（+1.2 最优），
> 正式模型 `b1_pm12` 在 patch 上 RMSE 0.256 °C、整场 0.730 °C。现在就差用
> `--split train` 在干净划分上重训一次，然后在 val 上选 checkpoint、在 test 上报最终数字。
> 请先确认 A100 有没有空卡，再启动。
