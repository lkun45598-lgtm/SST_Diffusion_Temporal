# 会话交接（2026-12-05）

新对话从这里开始。顺序：本文件 → `AGENTS.md` → `docs/implementation_plan.md` → `docs/edm_reuse.md`。
上一份交接 `docs/SESSION_HANDOFF_20261204_FINAL.md` 仍有效，但其 §7（STeP 许可）**已过期**，见本文件 §7。

---

## 1. 一句话现状

Stage 1 参数已定稿、GPU 冒烟早已通过，但**20000 步正式训练仍未启动**。
本轮补齐了两块基础设施：**`train.py` 的 DDP 多卡支持**和**完全缺失的评估脚本**；
并把 MUR 抽点下采样这件事彻底查清（结论：抽点没问题，但 MUR 没有细尺度信号）。
**A100 上还没有任何数据**——MUR 一个字节都没传过去。

---

## 2. 本轮（2026-12-05 下午）做了什么

### 2.1 传输状态核实

| 项 | 实测 |
|---|---|
| 远端已收 | 153.2 GiB / 307 GiB |
| 实测速率 | **7.30 MiB/s** |
| `cache/mur` 状态 | **空目录**，一个字节都没传 |
| 原因 | rsync 按目录遍历顺序先传 `jaxa`（260 GiB 的大头） |
| JAXA 还差 | ~107 GiB → 约 **4.2 小时** |
| MUR 单独传 | 23 GiB → 约 **54 分钟** |
| 按现有顺序等 MUR 到手 | **5.5 小时以上** |
| 远端磁盘 | `/mnt/disk_x` 7.0 T，已用 1.4 T，余 5.2 T |

rsync 进程正常（PID 3973850），带 `--partial --timeout=120`，无需干预。
用户本轮决定：**不动它，等自然跑完。**

（若日后想抢时间：Stage 1 只需要 `cache/mur` + `cache/target_mask.npz` + 代码，不需要 JAXA。
可另起一个只传 MUR 的 rsync，与现有进程不冲突——因为现有 rsync 还要 4 小时才轮到 mur 目录。）

### 2.2 A100 环境核实 —— **已完成，可从待办划掉**

```
/home/lz/miniconda3/envs/pytorch/bin/python
torch 2.6.0+cu124 | cuda 12.4 | cuda.is_available() True | device_count 8
8 × NVIDIA A100-SXM4-80GB，CPU 152 核，内存 1 TB
```

GPU 占用（本轮实测）：**2、3、5 全空**；6、7 各被占 6.1 GB；0、1、4 忙。
4 卡训练建议 `CUDA_VISIBLE_DEVICES=2,3,5,6`（或 7）。
`LD_LIBRARY_PATH=/home/lz/miniconda3/lib` 仍需要。

### 2.3 `train.py` 加 DDP 多卡支持

原文件是纯单卡脚本，`DistributedDataParallel` / `init_process_group` / `torchrun` / `LOCAL_RANK` 一个都没有。
`WORLD_SIZE<=1` 时走原单卡路径，行为不变。

| 改动 | 原因 |
|---|---|
| `init_dist()` 按 `RANK`/`LOCAL_RANK` 建 NCCL（`--device cpu` 用 gloo，供不占 GPU 的自检） | 不加 `sys.path` 污染，不引新依赖 |
| `SSTDataset(..., seed=rank)`、`seed=12345+rank` | **不能用 `DistributedSampler`**：这是无限流式按 `(seed, k)` 哈希采样，不是索引式 map dataset |
| 梯度累积：前 `accum-1` 次进 `no_sync()`，最后一次触发 all-reduce | 避免每步 all-reduce 5 次 |
| 联合微调 batch **挪到累积循环之前**并包进 `no_sync()` | 单帧正规化里 adapter 无梯度，若由它触发 all-reduce 会报 unused parameters |
| EMA / checkpoint 用 `inner`（DDP 内层），EMA 衰减按**全局** batch | 避免 `module.` 前缀；否则 halflife 被 4 卡拉长 4 倍 |
| 输出目录由 rank0 生成后 `broadcast_object_list` | 各进程 `datetime.now()` 不同，会各自建目录 |
| log / summary / ckpt 只 rank0 落盘 | 4 进程同写会坏文件 |
| `torch.manual_seed(42+rank)`、`np.random.seed(42+rank)` | 各 rank 的 σ 与扩散噪声独立采样 |
| DDP 下 `--freeze-spatial-steps` 直接拒绝 | DDP 构造后再改 `requires_grad` 会让梯度同步死锁 |

**坑（务必别改回去）**：训练循环里判断是否触发联合微调用的 `rng = np.random.default_rng(0)`
必须**各 rank 相同**，否则步调不一致会死锁。它和上面那个 per-rank 全局种子是两回事，别"统一"掉。

### 2.4 修掉一个真 bug（`training/cond_edm.py`）

```python
# 原：DDP 包装后 net 是 DDP 实例，它不代理自定义属性 → AttributeError，4 卡第一步就崩
sd = net.sigma_data if sigma_data is None else sigma_data
# 改：
sd = getattr(net, "module", net).sigma_data if sigma_data is None else sigma_data
```

单卡测不出这个 bug，是 `scripts/check_ddp.py` 当场抓到的。

### 2.5 `scripts/check_ddp.py`（新增）

CPU/gloo 跑，不占 GPU：`torchrun --nproc_per_node=2 scripts/check_ddp.py`。
三项检查（本轮全部通过）：

```
各 rank x.sum: [-1878.472, -3836.551] → 互不相同
DDP 梯度 vs 手动 all-reduce 平均：最大差 0.00e+00，范数 2.353e+00
各 rank 权重最大差: 0.0
```

### 2.6 `training/plotstyle.py` 对齐 `SST_Data_Imputation`（用户指定为工程参考）

- **修掉过期常数**：原 `EXTENT=(111,118,15,24)`、刻度 111–117/15–23 是旧 JAXA 提取区的值，
  而目标网格是 104–123°E / 15–29°N。现在从 `training/grids.py` 派生，网格再变也不会静默画错。
  实测：`EXTENT=(104.0, 123.0, 15.0, 29.0)`、`LON_T=[104,108,112,116,120]`、`LAT_T=[16,20,24,28]`。
- 新增 `apply_paper_style()`（含 `pdf.fonttype=42`）、`save_fig()`（300 dpi + 可选 PDF）、
  `annotate_panel()`、`annotate_metric()`，字号收口到模块级 `FS` 字典。
- 不调 `apply_paper_style()` 时保持旧观感，现有 check 图不会因这次改动变样。
- 参考项目自己文档与代码冲突（`CLAUDE.md` 要求刻度朝外，其 `style.py` 写 `"in"`），
  本项目按**规范文字**执行朝外。
- 保留本项目的 `gray_base()` / `compose()`（陆地 tan 与缺失灰分层叠放）和 `cbar_slot()`，
  参考项目的 `style.py` 没有对应实现。

### 2.7 `scripts/evaluate.py`（新增）—— 之前完全缺失

指标口径照 `/data1/user/lz/SST_Data_Imputation/Data_Imputation/inference/evaluate.py::calculate_metrics`：
只在 L（被遮挡且有真值）区、转 °C，输出 `mae / rmse / vrmse / max_error / gt_std / num_pixels`。

两个模式：
- `--mode denoise`：固定 σ 网格（`SIGMAS=[0.03,0.1,0.3,1,3,10,30]`），量化 `D(x+σn)` 各噪声等级的恢复能力
- `--mode sample`：Heun 端到端采样

频率诊断（按 `AGENTS.md` Step 4）：径向 PSD 的低/中/高频占比、`pywt` 一层小波 LH/HL/HH 子带能量、
梯度幅值相对误差与方向误差（方向差折叠到 `[0°,90°]`，相差 180° 的锋面不算错）。

验证集由 `VAL_SEED=20261205` + 下标完全确定，跨 checkpoint 可比。

**用随机初始化 checkpoint 冒烟通过**（denoise 7 个 σ 层全出数，sample 4 步跑通），
数字无意义但链路证明完整。用完的临时 ckpt 与报告均已删除，`outputs/experiments/` 仍为空。

**未定标的一处**：频段分界 `0.08 / 0.2 cycles/pixel` 是拍的，没有物理依据。
Step 4 出正式数字前应按实际网格（0.02°，Nyquist = 25 cycles/degree）重新定，需要用户拍板。

---

## 3. 本轮的科学结论：MUR 抽点下采样

### 3.1 问题

MUR 原生 0.01°（Nyquist 50 c/deg），目标网格 0.02°（Nyquist 25 c/deg）。
`grids.mur_crop` 直接抽点，没有抗混叠低通，理论上 25–50 c/deg 会折叠回带内。

### 3.2 先说一处自我更正（**重要，别重踩**）

第一版测量用「全局 FFT + `np.nanmean` 填陆地」作理想低通参考，得出折叠 **0.161 °C**、
占最细倍频程 **84%**。**这个数字是错的。**

错因：陆地被填成约 22 °C 后做全局 FFT，陆地和 104–123°E 边界环绕的伪影全被算进"混叠误差"，
把真实值夸大约 **50 倍**。

正确做法：**局部、掩码感知的归一化卷积高斯滤波**，不做全局 FFT、不填陆地。
`脚本 scripts/check_mur_subsample.py` 已按此重写，报告 `outputs/reports/mur_subsample.md` 已重生成。

### 3.3 正确数字（8 帧，2018–2024 跨四季）

σ 与截止频率：`H(f)=exp(−2π²σ²f²)`，`f_c=sqrt(ln2/(2π²σ²))`
→ σ=0.7 ↔ 25 c/deg（0.02° 的 Nyquist），σ=1.5 ↔ 12.5 c/deg。

| 量 | 值 |
|---|---|
| 折叠能量（>25 c/deg） | **0.0033 °C** |
| 目标信号（12.5–25 c/deg） | 0.0093 °C |
| 比值 | 35.6% |
| 占全场 std 比例 | 约 0.2% |

**结论：直接抽点即可，不做抗混叠低通。**
0.0033 °C 是同类工作 SOTA RMSE（0.43 °C）的 0.8%，比任何误差预算小约三个量级。
2×2 块平均同样无效（2×2 盒式滤波对刚过 Nyquist 的能量抑制很弱），不值得为它引入额外处理。

代码曾一度改成高斯抗混叠，**已回退**。回退后验证 `sstdata.read_mur` 与现有 23 GB 缓存
**逐点完全一致**（最大差 `0.000e+00`），所以缓存不需要重建、也不需要重传。

### 3.4 但发现了更要紧的事

**MUR 在 12.5–25 c/deg 的幅值只有 0.0093 °C。**

这不是混叠造成的，是 MUR 本身在该频段几乎没有信号——与 `outputs/reports/alignment/psd.png`
里 3–9 c/deg 就出现的噪声底一致。

对论文的直接含义（**主动写进方法部分，别等审稿人问**）：

1. MUR 标称 0.01° **显著高估其有效分辨率**；它是 L4 分析产品，高频端主要是分析/插值误差。
2. **细尺度结论不能建立在 MUR 上。** MUR 只做 Stage 1 预训练。
3. Step 4 的频率诊断与论文的细尺度论断必须基于 **Stage 3 的 JAXA 真实卫星观测**。

### 3.5 参考论文对照（用户提供的 PDF）

Su et al., 2026, *ISPRS J. Photogrammetry and Remote Sensing* 237: 253–270,
"Physically-aware deep learning for reconstructing gap-free sea surface temperature in the South China Sea"。

- 主输入 Himawari-8 SST **本身就是 0.02°**，即目标分辨率；SWR(0.05°)、ERA5(0.25°) 都是**双线性上采样**到 0.02°。
- 全文只有 "resampled to 0.02°" 一句，**没有低通、没有保守重映射、没有 Nyquist 讨论**。
- 原因：它的所有源都比目标网格粗，**只做上采样，天然不存在混叠**。
  → 它既不是抽点的正面先例，也不是反面先例：这个问题在它的设置里根本不出现。
- 可用的**量纲锚点**：其最佳模型 **RMSE 0.43 °C / MAE 0.29 °C / SSIM 0.98**。
- 有用的旁证："The largest performance degradation occurred in regions characterized by intense
  submesoscale variability" —— 退化最严重的正是我们关心的次中尺度强变率区。

---

## 4. 本轮改动文件清单

| 文件 | 状态 | 说明 |
|---|---|---|
| `train.py` | 改 | DDP 支持；单卡路径行为不变 |
| `training/cond_edm.py` | 改 | 一行：`getattr(net,"module",net).sigma_data` |
| `training/plotstyle.py` | 重写 | EXTENT 从 grids 派生 + 4 个 helper + FS 字号字典 |
| `training/grids.py` | 仅 docstring | `mur_crop` 逻辑**未变**，补了"为什么直接抽点"的实测依据 |
| `training/sstdata.py` | 仅 docstring | 同上 |
| `scripts/check_ddp.py` | 新增 | DDP 三项自检，CPU/gloo |
| `scripts/evaluate.py` | 新增 | 评估 + Step 4 频率诊断 |
| `scripts/check_mur_subsample.py` | 新增 | MUR 下采样评估，可复跑 |
| `outputs/reports/mur_subsample.md` | 新增 | 上者的报告 |

另：写入了一条长期记忆
`~/.claude/projects/-data1-user-lz-SST-Diffusion-Temperol/memory/reference-project-sst-data-imputation.md`
——记录用户指定 `SST_Data_Imputation` 为工程写法参考。

---

## 5. 验证记录（本轮）

| 检查 | 结果 |
|---|---|
| `train.py` 单卡 CPU 1 步 | loss 0.9704，summary 正常，等效 batch 标注正确 |
| `check_ddp.py` 双进程 | 三项全过：样本互异 / 梯度差 0.00e+00 / 权重差 0.0 |
| `evaluate.py --mode denoise` | 7 个 σ 层全出数；σ→0 时 D≈x、σ 大时退化为均值（随机权重下的正确行为） |
| `evaluate.py --mode sample` | Heun 4 步跑通，PSD/子带/梯度全出 |
| `plotstyle` 派生常数 | `EXTENT=(104,123,15,29)`，刻度正确 |
| `read_mur` vs 现有缓存 | 逐点最大差 **0.000e+00**（回退验证） |
| MUR 混叠 | 折叠 0.0033 °C，占目标信号 35.6% |

---

## 6. 待办（按优先级）

1. **NCCL 多卡冒烟 —— 完全未做。** gloo/CPU 只证明同步逻辑对，不证明 NCCL、`device_ids`、
   多进程 DataLoader worker 在 GPU 上不出问题。本机可用 GPU 4、6（各被占 4.1/7.4 GB，利用率 0%）：
   ```bash
   CUDA_VISIBLE_DEVICES=4,6 /home/lz/miniconda3/envs/pytorch/bin/torchrun \
     --nproc_per_node=2 train.py --stage mur --patch 256 --batch 2 --accum 2 \
     --steps 100 --tag ddp_smoke
   ```
   **需要用户点明 GPU**（`AGENTS.md` §4.6）。
2. **Stage 1 正式训练**（MUR 单帧，20000 步）。等 MUR 传到 A100 后，
   `torchrun --nproc_per_node=4`，建议 `CUDA_VISIBLE_DEVICES=2,3,5,6`。
   注意 A100-80GB 单卡显存远超 4090，batch 3 是 4090 的历史约束，可在 A100 上放大（先小规模试）。
3. **JAXA 归一化复核**：`norm.yaml` 的 JAXA 统计是缓存未建完时算的（实测 std 3.47 对旧值 3.168，
   差 10%）。mu/scale 三阶段共用暂不改，**Stage 3 前必须复核并在报告里注明**。
4. **Step 4 频率诊断**：脚本已就绪（`scripts/evaluate.py`），只等真实 checkpoint。
   注意先给它定`频段分界`（现在 `0.08/0.2 cycles/pixel` 是拍的）。
5. **Step 5 频率模块 A/B/C**：逐模块实现 + Check，不要同时开工。
6. **Stage 2/3 真实数据验证**：`--freeze-spatial-steps` 在 DDP 下已被禁用，若要用需单卡。
7. **清理旧交接文档 §7**：`docs/SESSION_HANDOFF_20261204_FINAL.md` 的 §7 说「STeP 不得复制代码、
   已改回」，但当前 `AGENTS.md` §3 写的是「可直接参考、复用代码（用户 2026-12-05 决定）」。
   §7 是残留段落，与 §0 矛盾，应删除或标注已解决。
8. **`check_baseline.py` 过拟合判据不稳**：用末步单点 loss（每步随机抽 σ），100 步会假报 FAIL。
   应改成末 3 点均值（未改）。

---

## 7. 坑与新发现

1. **`import train` 会导错**：`training/cond_edm.py` 把 `vendor/edm` 插进了 `sys.path` 前面，
   `from train import make_cond` 会命中 `vendor/edm/train.py`。按路径用
   `importlib.util.spec_from_file_location` 加载（`scripts/check_ddp.py`、`scripts/evaluate.py` 都这么做）。
2. **DDP 不代理自定义属性**：`net.sigma_data` 在 DDP 包装后取不到，必须 `net.module` 或 `getattr`。
   这类 bug 单卡测不出来。
3. **全局 FFT 做混叠评估是错的**：陆地填值 + 边界环绕会把误差夸大约 50 倍。
   做谱/混叠分析一律用局部掩码感知滤波。
4. **MUR 没有细尺度信号**（12.5–25 c/deg 幅值 0.0093 °C）。这是本轮最重要的科学结论。
5. `outputs/reports/alignment/quicklook.png` 是三源可视化（另有 `.pdf`）；
   同目录还有 `psd.png`、`mask.png`、`grid_alignment.png`；`outputs/reports/cloudmask/masks.png` 是云洞形态。

---

## 8. 命令速查

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

# 传输进度（rsync 由后台任务启动，不再写 transfer.log）
ssh lz@10.16.46.215 'du -sh /mnt/disk_x/lz/SST_Data/cache/*'

# DDP 自检（不占 GPU）
CUDA_VISIBLE_DEVICES="" $PY -m torchrun --nproc_per_node=2 scripts/check_ddp.py

# MUR 下采样评估（可复跑）
$PY scripts/check_mur_subsample.py

# 评估（需要真实 ckpt）
$PY scripts/evaluate.py --ckpt <ckpt_last.pt> --mode denoise --n 8
$PY scripts/evaluate.py --ckpt <ckpt_last.pt> --mode sample  --n 8 --steps 32

# Stage 1（单卡；未点明 GPU 不训练）
CUDA_VISIBLE_DEVICES=4 $PY train.py --stage mur --patch 256 --batch 3 --accum 5 --steps 20000 --tag baseline

# Stage 1（A100 4 卡 DDP）
torchrun --nproc_per_node=4 train.py --stage mur --patch 256 --batch 4 --accum 2 --steps 20000 --tag baseline
```
