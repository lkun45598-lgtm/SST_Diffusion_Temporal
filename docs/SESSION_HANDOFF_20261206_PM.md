# 会话交接（2026-12-06 下午/晚间）

新对话从这里开始。顺序：本文件 → `AGENTS.md` → `docs/implementation_plan.md`。
上一份 `docs/SESSION_HANDOFF_20261206.md` 的 §5（整场诊断）与 §7（数据划分）仍然有效，
但**其中来自 `evaluate.py` 的全部数字已作废**，原因见本文 §1。

---

## 1. 本轮最重要的事：评估脚本有单位 bug，历史数字偏乐观约 2 倍

`scripts/evaluate.py` 和 `scripts/plot_recon.py` 建 `SSTDataset` 时**没有传入 `norm_scale`**：

- 数据集按 `norm.yaml` 的全局 std **3.325** 归一化；
- 还原 °C 时却用 checkpoint 里的 `norm_scale = 1.244`。

等于把真值压扁了 `3.325 / 1.244 = 2.67` 倍再去和预测比。实测验证：同一批样本，修正前真值
std 0.388、修正后 1.038，正好 2.67 倍。

**影响**：交接文档里所有来自 `evaluate.py` 的数字（Stage 1 patch RMSE 0.256、零样本 LLC
0.301、P_mean 扫描表）全部系统性偏乐观。`recon_full.py` **不受影响**（它自己读原始 °C 场，
归一化和还原用的是同一个 scale），所以整场 0.730 vs 插值 0.867 那组仍然有效。

已修，`scripts/evaluate.py:174` 现在传 `scale=scale`。

---

## 2. 修正口径后的实测结论（MUR val，n=32，同一批像素配对比较）

| 场景 | 方法 | RMSE (°C) | 梯度相对误差 | 方向误差 |
|---|---|---|---|---|
| 全部云洞 | 模型 K=1 | 0.543 | 0.031 | 18.13° |
| | 线性插值 | **0.336** | **0.020** | 19.39° |
| 大面积云洞（≥500 px） | 模型 K=1 | 0.553 | 0.039 | 19.36° |
| | 线性插值 | **0.345** | **0.026** | 20.66° |
| 大面积云洞 | 模型 **K=8 后验均值** | 0.418 | **0.025** | **18.05°** |
| | 线性插值 | **0.345** | 0.026 | 20.66° |

三条要点：

1. **K=1 时模型明显输给插值**（0.553 vs 0.345）。单样本采样噪声是主因之一。
2. **K=8 把差距从 0.553 缩到 0.418（−18%）**，但**仍未反超**。剩下的差距是**偏差**，不是方差。
3. **结构指标上模型已经反超**（梯度 0.025 < 0.026，方向 18.05° < 20.66°），高频占比
   0.003 vs 真值 0.002（略微过量）。方向是对的，量还太小。

### 2.1 整场口径（951×701，58% 缺失，K=8）

| 方法 | RMSE | 平均偏差 |
|---|---|---|
| 扩散模型 | **0.730** | **+0.063** |
| 整场线性插值（全分辨率 Delaunay） | 0.867 | +0.152 |

**整场上模型赢 16%**，与 patch 口径结论相反。原因：patch 内插值有充足局部支撑；整场上大范围
无观测区让插值必须外推，直接崩。**主指标应报整场口径**。

### 2.2 σ_max 扫描（否掉了一个假设）

| 推理 σ_max | 模型 RMSE |
|---|---|
| **80（原设定）** | **0.509** |
| 20 | 0.734 |
| 10 | 0.988 |

单调变差。**σ_max=80 是对的**，不要动。"训练没覆盖 σ>20 所以起手就错"这个判断被数据否定。

### 2.3 分布/标定排查（已排除）

- 归一化后 patch 内可见像素 std = **0.916**，config 里 `sigma_data = 1.0`，**对得上**；
- `scale`、`center=visible` 在训练/评估之间现已一致。
- 所以"数据分布没处理对"这条**不成立**。

---

## 3. 时序（Stage 2）的前期调查

### 3.1 时序信息增益（`scripts/check_temporal_gain.py`，纯 CPU）

T=11，各 40 个窗口：

| | LLC | MUR |
|---|---|---|
| 某帧云洞在其它帧可见的比例 | 62–68% | 63–69% |
| 整个窗口任何一帧都看不见 | 20.6% | 19.4% |

**近 2/3 的云洞像素在相邻帧有真实观测** → 时序有实打实的信息。约 20% 是 T=11 也救不了的真空洞。

### 3.2 时间基线（LLC，T=11，n=12）

| 方法 | RMSE | MAE |
|---|---|---|
| linear（空间 Delaunay） | 0.444 | 0.255 |
| **temporal（同像素取邻近帧）** | **0.353** | 0.175 |
| **temporal + linear** | **0.333** | 0.164 |

**时间信息单独就把误差降 25%**，给出了 Stage 2 必须跨过的门槛 **0.333**（零参数）。

### 3.3 时间持续性（决定时序任务难度）

| 数据 | 场 std | lag1 | lag5 | lag10 |
|---|---|---|---|---|
| LLC（逐小时） | 0.40 | 0.029 | 0.090 | 0.080 °C |
| MUR（逐日） | 0.33 | 0.135 | 0.261 | 0.375 °C |

**LLC 逐小时场几乎不动**（lag10 只有 0.08 °C），所以 LLC 上的 T=11 是很简单的任务，零参数
的"抄邻近帧"接近最优。这也意味着 LLC 上的时序实验容易得出"漂亮但没意义"的数字。

### 3.4 已完成但不作结论的

`20261206_0621_llc_t11_adapter`：LLC 11 帧 + Temporal Adapter @32×32，init 自 b1_pm12，
2000 步。**只证明了流程通，步数远不够，不能下任何结论。**

已查明：`--temporal-levels` 默认值里的 `16x16` 在网络里**不存在**（只有 256/128/64/32 四层），
一直被静默忽略，实际只在最粗的 32×32 做了时序混合。

---

## 4. 缺失率与"全局信息"

### 4.1 真实 JAXA 覆盖率分布（150 帧抽样，相对海域）

| 分位 | 5% | 25% | 50% | 75% | 90% | 95% |
|---|---|---|---|---|---|---|
| 覆盖率 | 0.285 | 0.544 | **0.72** | 0.851 | 0.941 | 0.969 |

**真实中位数就是 72%**，之前实验用的 (0.1, 0.8) 覆盖不到这个区间的高端。

### 4.2 92% 缺失那组结果作废

`full_hi_winter`（2025-01-15，92% 缺失）一度得到模型 1.798 vs 插值 2.313，**但不可用**：
`recon_full.py` 的"可见 <5% 整块跳过"规则导致**模型有 71,009 个海洋像素（占海洋 23%）没有
输出**，而插值覆盖全部像素——两边比的不是同一批像素。已修（见 §5），**需要用修后的脚本重跑**。

### 4.3 判断：模型的根本缺陷是拿不到全局信息

`center=visible` 会减掉每块自己的可见均值，模型因此**不知道这块整体是 18 还是 28 °C**；
加上没有位置信息、感受野只有 2.56°（整域 9.5°×7.0°），所以它只学到局部结构统计。
证据：块偏差对"云洞真值均值 − 可见均值"的回归斜率 −0.37（只修正 63%）、北部无观测带
RMSE 3.99 °C、92% 缺失偏差 −0.74 °C。

**已采用的对策（用户 2026-12-06 拍板）：只加第 4 个条件通道——整场粗尺度场，不做 EOF、不加
经纬度、不做级联扩散。**

---

## 5. 本轮代码改动（commit `f960ec9`，已推 origin/main）

| 文件 | 改动 |
|---|---|
| `training/dataset.py` | 新增 `global_ctx` 第 4 通道：整张 951×701 上只用可见像素算 96×72 粗尺度场（`coarse_grid` / `crop_coarse`），按**全局** mu 归一化以保留绝对量级；`MIN_VIS=0.01`/`MIN_VIS_PX=64` 最低观测门槛 + 重抽 20 次；修 `coarse_grid` 在 d2≈0 时退化成 0 °C 的问题（只接受 d2>1e-3 的格子，留给更大尺度） |
| `training/cloudmask.py` | `sample(..., return_index=True)` 返回所用 JAXA 帧号；`cons_pool(T)` 只从连续小时起点抽，**杜绝 2.3% 的"静止云"退化** |
| `train.py` | `--global-ctx` / `--gctx-gy` / `--gctx-gx`，`cond_channels` 随之 3→4；修 `--freeze-spatial-steps` 与 `--joint-ratio` 同开时 loss 无 `grad_fn` 的崩溃（冻结阶段跳过单帧 batch，随机数照耗） |
| `training/cond_edm.py` | `heun_sample` 透传 `frames` |
| `scripts/evaluate.py` | **修 scale bug**；新增 `--frames`（多帧只算中间帧）、`--stage`（跨域）、`--baseline`（同批像素配对基线）、`--min-hole`（大面积缺失连通域）、`--k`（后验均值）；sample 报表改为按方法分组（之前模型与基线混在一起平均） |
| `scripts/plot_recon.py` | **修 scale bug**；加整场/线性插值对比面板与两侧误差图；修 `_rmse` 对 2D 场重复按样本索引；接推理缓存 |
| `scripts/recon_full.py` | 新增 `--from-npy`（读已存重建跳过推理）与整场线性插值对照列；修"可见<5% 跳过"造成的整场 NaN；推理侧同步算全局通道 |
| `scripts/baseline_interp.py` | `--frames` + `temporal` / `temporal+linear` 时间基线 |
| `scripts/infer_cache.py` | **新增**：按配置哈希缓存采样结果，第二/三次运行直接命中 |
| `scripts/check_temporal_gain.py` | **新增**：量化时序信息增益 |

验证过的检查：G 形状与物理范围（12.2–31.0 °C）、**零泄漏**（把云下真值改成 99 °C 后粗场逐位
不变）、损失有限、第一层卷积对全局通道有非零梯度、`global_ctx=False` 时仍是 3 通道。

---

## 6. 正在跑的训练

```
远端 /mnt/disk_x/lz/SST_Data/outputs/experiments/20261206_0915_mur_b2_gctx/
日志 /mnt/disk_x/lz/SST_Data/outputs/b2_gctx.log
CUDA_VISIBLE_DEVICES=2,3,4,5 python -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 --tag b2_gctx \
  --center visible --norm-scale 1.244 --ema-halflife 10 --p-mean 1.2 --p-std 1.2 \
  --keep-every 5000 --split train --global-ctx --ratio-min 0 --ratio-max 1.0
```

- 4 条件通道（观测 / 观测掩码 / 海域 / 整场粗尺度场 96×72）
- 缺失率 **JAXA 原样**（`ratio (0,1)`，不筛上限）
- 553 ms/step，**约 3 小时**，每 5000 步存点

**对照组 `20261206_0601_mur_b1_pm12_split` 已完成**（3 通道、干净划分、20k 步、ratio 0.1–0.8）。

⚠️ 注意：`b2_gctx` 相对对照组**同时变了两处**（通道数 + 缺失率），不是单变量 A/B。
评估时必须这样拆：在**同一批 JAXA 掩码**上比两者 → 看全局通道的净效果；各自分布再比一次
→ 看更高缺失率值不值。

---

## 7. 立即待办（按优先级）

### 7.1 等 `b2_gctx` 跑完，做三组配对评估

1. `b1_pm12_split`（3 通道）vs `b2_gctx`（4 通道），**同一批掩码**、`--split val`、`--k 8`、
   `--min-hole 500`；
2. 整场口径 58% 与 **92%** 两档（92% 必须用修好的脚本重跑，见 §4.2）；
3. 按"到最近观测距离"分档，重点看 32–128 px 段（现在模型唯一大幅领先插值的地方）是否扩大。

### 7.2 决策待定：最低观测门槛

数据侧 `MIN_VIS=0.01` / `MIN_VIS_PX=64` 会剔除"几乎没有本地观测"的 patch，但推理时这种块
照样出现 → **训练/推理不一致**，削弱全局通道在最难场景的作用。

- 选项 A：把门槛降到 ≥1 像素，让模型真的练过"纯靠全局通道"的情形（**建议**，但需重训）；
- 选项 B：保留门槛，推理时把这类块单独统计、单独报，不混进总分。

`b2_gctx` 用的是门槛版本。等它出数字后再定。

### 7.3 K 与 steps 不要动

K=8、steps=32 是当前唯一能和确定性插值对等的比较口径。提速优先用 `stride`、`batch`，
以及等独占卡；**不建议**为了快而降 K。

---

## 8. 坑（本轮新增）

1. **`evaluate.py` / `plot_recon.py` 必须传 `scale` 给 `SSTDataset`**，否则重演 §1 的 bug。
2. **`--min-hole` 的连通域是按 patch 内算的**，patch 尺寸变了阈值含义就变。
3. **`denoise` 模式不能和填空基线配对**：denoise 的输入是"真值+噪声"（云洞里有真值），
   基线只能从可见像素推理，任务不同。**只有 `sample` 模式可以配对。**
4. **`plots` 里 `_rmse` 是按 `(n,H,W)` 写的**，传 2D 场要用 `_rmse2`，否则会算成单行误差
   （曾经把插值 RMSE 0.52 算成 2.93）。
5. **`coarse_grid` 的归一化卷积在 d2≈0 处会退化成 0 °C**，会被双线性混进 patch；
   已限制只接受 d2>1e-3。
6. **GPU6 长期被别人占用**（38 GB / 92%），共享时 batch 只能开到 3。
7. 旧坑（EMA 500 kimg、`--save-every 0` 崩溃、`pgrep` 匹配到 ssh 自身、U-Net 要求边长 8 的倍数、
   整场推理 35 块 × K=8 × 32 步 ≈ 8 分钟一帧）见 `SESSION_HANDOFF_20261206.md` §9。

---

## 9. 命令速查

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

ssh lz@10.16.46.215          # A100，代码与缓存在 /mnt/disk_x/lz/SST_Data
nvidia-smi                   # 本机 8×4090；远端 8×A100（80 GB）

# 配对评估（模型 vs 线性插值，同批像素，大面积云洞，K=8）
CUDA_VISIBLE_DEVICES=N $PY scripts/evaluate.py --ckpt <ckpt> --mode sample --n 32 \
  --reinject --weights model --split val --baseline linear --min-hole 500 --k 8 --tag <tag>

# 4 通道模型评估（多帧/跨域同理）
CUDA_VISIBLE_DEVICES=N $PY scripts/evaluate.py --ckpt <ckpt> --mode sample --n 32 --reinject \
  --weights model --split val --stage mur --tag <tag>

# 整场重建（首次推理；之后可用 --from-npy 复用）
CUDA_VISIBLE_DEVICES=N $PY scripts/recon_full.py --ckpt <ckpt> --date 2025-01-15 \
  --cloud-frac 0.85 0.95 --nsamples 8 --batch 3 --tag hi_winter
CUDA_VISIBLE_DEVICES=N $PY scripts/recon_full.py --ckpt <ckpt> --from-npy \
  outputs/reports/figures/full_<tag>_recon.npy --tag <tag>_vs_linear

# 时间基线
$PY scripts/baseline_interp.py --stage llc --frames 11 --n 12

# 时序信息增益（纯 CPU）
$PY scripts/check_temporal_gain.py --stage llc --n 40
```

---

## 10. 新对话建议的第一句话

> 读 `docs/SESSION_HANDOFF_20261206_PM.md`。本轮查出一个评估单位 bug（真值被压扁 2.67 倍），
> 历史 patch 数字全部作废，修正后模型 K=8 在大面积云洞上是 0.418、线性插值 0.345，**还没反超**，
> 但结构指标已经赢了。判断根因是模型拿不到全局信息，已加第 4 个条件通道（整场粗尺度场）并用
> JAXA 原样缺失率重训 `b2_gctx`（约 3 小时）。等它跑完做配对评估，另外要决定是否放开门槛
> `MIN_VIS` 让模型真练过"零本地观测"的情形。
