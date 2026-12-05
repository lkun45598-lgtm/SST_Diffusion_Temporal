# 会话交接（2026-12-05 下午 → 晚间）

新对话从这里开始。顺序：本文件 → `AGENTS.md` → `docs/implementation_plan.md`。

上一份 `docs/SESSION_HANDOFF_20261205.md` 的 §1–§5 仍有效，但其待办 §6.1（NCCL 冒烟）、§6.2（Stage 1 训练）
**已在本轮完成**，见下。§6.3（JAXA 归一化）已复核。

---

## 1. 一句话现状

**Stage 1 的 20000 步正式训练已在 A100 上跑完，loss 0.80 → 0.018，但端到端重建效果不合格：**
单样本云洞 RMSE 约 3.0–3.45 °C，后验均值也只有 1.3–2.9 °C，且云洞区布满空间不相关的高频斑点。
对比旧仓库 `/data1/user/lz/SST_Diffusion`，发现**三处关键配置差异**（§6），
新对话的第一件事是判断这些差异是不是原因。

---

## 2. 本轮完成的事

### 2.1 环境：关闭多余插件（省上下文）

用户确认后，`~/.claude/settings.json` 的 `enabledPlugins` 只保留 `claude-mem` 和 `claude-hud`，
其余（gsd 83 skills + 33 agents、codex、karpathy、frontend-design、claude-md-management）全部 `false`。
开局固定成本估算从约 4.7k token 降到约 0.7k。**重启 Claude Code 后生效。**

### 2.2 待办 3 三项（上一份 handoff §6 遗留）

| 项 | 结果 |
|---|---|
| 旧交接 §7（STeP 许可） | `SESSION_HANDOFF_20261204_FINAL.md` §7 已标"已解决（2026-12-05）"，保留历史记录 |
| `check_baseline.py` 过拟合判据 | 末步单点 loss → **最后 3 个记录点的均值**；仅 py_compile，未重跑 `--overfit`（需 GPU） |
| JAXA 归一化复核 | 缓存已建完（83441/83441 帧）。n=400 两次抽样 std 3.302/3.484，**n=1200 为 3.220**；mean ≈ 27.2（MUR 26.565）。**结论：`mu`/`scale` 不改**，std 差 3% 在抽样噪声内；`norm.yaml` 的 jaxa 统计块是否用 n=1200 刷新**仍待用户拍板**（未改） |

### 2.3 传输（用户选择"按原命令续传全部"）

- 发现原 rsync 进程（PID 3973850）**已死**，远端 5 分钟无新写入，jaxa 停在 141G/260G，mur 为空。
- 原命令未留存，**按目录结构重建**：`rsync -a --partial --inplace --timeout=120 --info=progress2 cache/ lz@10.16.46.215:/mnt/disk_x/lz/SST_Data/cache/`，后台跑完（6h33m，11 MB/s）。
- **完整性核对：19 个文件、本地与远端大小逐一一致。**

### 2.4 A100 环境补齐

远端缺两个 Python 包，装上即可，**未改 vendor 代码**：

| 包 | 触发点 |
|---|---|
| `requests 2.34.2` | `vendor/edm/dnnlib/util.py` 顶层 import（EDM 下载用，训练不用） |
| `PyWavelets` | `scripts/evaluate.py` 的小波诊断 |

### 2.5 四卡 DDP：先失败、修好、通过

第一次冒烟 4 rank 全 exit 1，根因是上面的 `requests`。修复后：

```
EXIT=0，100 步，约 650 ms/step，10.8 GiB/卡，等效 batch 16
loss 0.7850 → 0.3097 → 0.2151 → 0.1489 → 0.1126
```

**遗留 warning（不阻塞）**：`Grad strides do not match bucket view strides`，
`grad.sizes()=[256,256,1,1]` 的权重（SongUNet 上采样/1×1）grad 非连续布局。
PyTorch 明示"not an error"，只可能影响速度。

### 2.6 batch 试探（用户要求调大）

| 单卡 batch | accum | 等效全局 | 显存/卡 | ms/step | 样本/秒 |
|---|---|---|---|---|---|
| 2 | 2 | 16 | 10.8 GiB | 650 | 24.6 |
| 4 | 1 | 16 | 20.0 GiB | 663 | 24.1 |
| 6 | 1 | 24 | 29.4 GiB | 893 | 26.9 |

**结论：GPU 已算满，调大 batch 不换速度**，只影响梯度噪声/学习率。用户拍板用**等效 16**。

### 2.7 Stage 1 正式训练（已完成）

```
CUDA_VISIBLE_DEVICES=2,5,6,7 torchrun --nproc_per_node=4 --standalone \
  train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 --tag baseline
```

- 20000 步跑完，`loss 0.80 → 0.018`，后半程 0.016–0.020 平稳，无发散。
- 约 900 ms/step（卡 7、6 与他人共用），20 GiB/卡。
- 产物：远端 `/mnt/disk_x/lz/SST_Data/outputs/experiments/20261205_0507_mur_baseline/`（`ckpt_last.pt`、`config.yaml`、`train.log`、`experiment_summary.md`）。

### 2.8 评估与采样排查（本轮重点）

**denoise 模式（正常）**：

| σ | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 | 30 |
|---|---|---|---|---|---|---|---|
| RMSE (°C) | 0.089 | 0.256 | 0.648 | 1.415 | 2.043 | 2.496 | 2.622 |

**sample 模式（异常）**：RMSE 3.450 °C，高频占比 0.342（真值 0.003）。

排查过程与结论：

1. **新增 G1/G2 采样开关**（`training/cond_edm.py::heun_sample`，见 §3）。
   - 无 → G1 → G1+G2(3)：RMSE 3.450 → 3.319 → **2.942**，高频占比 0.342 → 0.279 → 0.159。
2. **确认采样器实现正确**：观测区 V 钉住后在最后一步**精确收敛到 0**。
   （中途一度误判"钉住反而更差"，是我调试脚本把 `1-V`（含陆地/界外）当观测区算错了，`heun_sample` 无问题。）
3. **确认单样本误差是后验方差的正常表现**：4 帧 × 8 样本，
   `sigma_max=80`：单样本 RMSE 0.816、均值 0.583、**比值 1.40 ≈ √2**；
   `sigma_max=20`：0.818 / 0.585、比值也是 1.40。
   → **`sigma_max` 从 80 降到 20 完全没有变化**，之前"主因是 sigma_max"的判断**是错的**。
   （原因：EDM `c_skip≈0`，任何大 σ 起步都只输出条件均值。）
4. **可视化（新脚本 `scripts/plot_recon.py`）**：
   - 单样本云洞里是**空间不相关的斑点**（后验不确定性），不是偏差；
   - **后验均值 K=8** 明显更好：三帧 RMSE 2.68 → 1.88、2.20 → 1.30、3.49 → 2.92 °C。

**当前判断**：采样链路没有 bug，`sigma_max` 不是原因；剩余误差来自模型本身对云洞的推断能力。
**用户明确表示"这个完全没有训练好"**，要求对照旧仓库找原因 → §6。

---

## 3. 本轮改动文件清单

| 文件 | 状态 | 说明 |
|---|---|---|
| `training/cond_edm.py` | 改 | `heun_sample` 加 `reinject`（G1）/`resample`（G2）；默认全关，默认路径行为不变 |
| `scripts/evaluate.py` | 改 | 加 `--reinject` / `--resample`；sample 调用传入；**sample 模式仍是逐样本串行，未批量化** |
| `scripts/plot_recon.py` | 新增 | 观测/真值/单样本/后验均值/误差 五列可视化，**采样已按 batch 跑** |
| `scripts/check_baseline.py` | 改 | 过拟合判据改末 3 点均值 |
| `docs/SESSION_HANDOFF_20261204_FINAL.md` | 改 | §7 标注已解决 |

**未改动**：`configs/data/norm.yaml`（JAXA 统计块待定）、`train.py`、`training/temporal.py`、所有 vendor 代码。

---

## 4. 验证记录

| 检查 | 结果 |
|---|---|
| 传输完整性 | 19 文件本地/远端大小逐一一致 |
| DDP 四卡冒烟 | EXIT=0，650 ms/step |
| Stage 1 训练 | 20000 步，loss 0.80→0.018 |
| denoise 评估 | 7 个 σ 全出数，单调合理 |
| G1 观测钉住 | V 区 RMSE 收敛到 0.0 |
| √2 关系 | 1.40（理论 1.414） |
| `sigma_max` 敏感性 | 80 vs 20：0.816 vs 0.818（无差别） |
| 可视化脚本 | 三帧、K=8 均值，图已出（`outputs/reports/figures/recon_mur_g1_k8.png/.pdf`） |

---

## 5. 待办（按优先级）

1. **【最高】诊断 Stage 1 为什么不如旧仓库**。已发现的三处差异见 §6，先逐条核对，不要盲目重训。
2. **把 sample 评估改成批量**：`evaluate.py` 现在逐样本串行，用户已指出太慢；`plot_recon.py` 已按 batch 实现，可照搬。
3. **确定评估口径**：单样本 RMSE 不可作为模型精度指标（√2 效应），应统一报**后验均值**（K≥8），并同时报样本间离散度。
4. **建立简单基线对照**：云洞用周围均值/双线性插值填充的 RMSE。没有这个参照，"3 °C 是好是坏"无法判断。
5. **`norm.yaml` 的 jaxa 统计块**是否用 n=1200 刷新（`mu`/`scale` 不动）。
6. **旧仓库 §6 差异逐条验证后**，再决定是否重训 Stage 1（约 3.5 h / 次）。
7. Step 4 频率诊断：频段分界 `0.08/0.2 cycles/pixel` 仍是拍的，需按 0.02° 网格重新定。
8. DDP grad-stride warning：可选优化，不影响正确性。

---

## 6. 与旧仓库 `/data1/user/lz/SST_Diffusion` 的关键差异（本轮新发现）

用户指出旧仓库训练效果好。对照 `code/edm.py`，三处结构性差异：

| 项 | 旧仓库 `SST_Diffusion/code/edm.py` | 本项目 |
|---|---|---|
| **归一化中心** | **`mu_V` = 每个样本可见像素的均值**（`visible_mean(x, V)`，逐样本） | 全局常数 `mu=26.565`（`configs/data/norm.yaml`） |
| **条件通道** | `[y·V, V, E, **coords**]`，**4 通道**（含经纬度坐标） | `[y·V, V, E]`，3 通道 |
| **sigma_data** | **0.5** | **1.0** |
| 骨干 | `UFNO`（谱卷积，25.52M，94% 参数在 SpectralConv2d） | EDM `SongUNet`（61.8M） |
| 损失区 | 只在 `H`（hidden，即云洞）计损 | 只在 `L` 计损（一致） |
| 噪声注入 | `xt = (xn + s·noise) * E` | 相同 |
| 采样器 | Heun + `reinject`/`resample` | 本轮已对齐（G1/G2） |

**最可疑的是前两条**：

- 逐样本 `visible_mean` 归一化：每个 patch 中心化到 0，输入分布更稳定，且条件 `y·V` 的尺度随样本自适应。我们用全局常数，不同海域/季节的 patch 会有系统性偏移。
- 坐标通道：给网络提供绝对位置信息，帮助学区域气候态差异（南海南北温差大）。
- `sigma_data=0.5` 与 `sigma_max=80` 的组合对应 EDM 原版（σ_max=160×σd），我们是 80×σd，训练/采样的噪声覆盖区间不同。

**注意**：旧仓库是 UFNO，我们是 SongUNet，架构不同，不能直接把旧仓库数字当目标；但上面三条是**与架构无关的配置差异**，应当先对齐或做 A/B。

---

## 7. 坑与新发现

1. **`torch.randn(x.shape[1:])` 会丢通道维**：`x` 为 `(B,1,H,W)` 时 `shape[1:]=(1,H,W)`，
   cat 多个样本后变成 `(N,H,W)`，随后 `c_in * x` 广播成 `(N,3,H,W)` → 输入 6 通道报错。
   正确写法：`torch.randn((1,) + tuple(x.shape[1:]))`。
2. **`items` 的 `E`/`V` 是 5 维**（dataset 返回 4 维，加 `[None]` 后 5 维），
   绘图索引前必须 `flatten(0,1)`，否则得到 `(1,H,W)` 触发 matplotlib `Invalid shape`。
3. **单样本 RMSE ≠ 模型精度**：后验采样下单样本误差是后验均值的 √2 倍。
   任何"效果"结论都必须说明是单样本还是多采样均值。
4. **`sigma_max` 不是采样差的原因**：已验证 80 vs 20 无差别。
5. **A100 远端环境比本机少包**：`requests`、`pywt`，新环境先跑一次 `evaluate.py` 冒烟。
6. **旧仓库采样器命名**：G1 = `reinject`，G2 = `resample`；其文档明确"G2 只在 G1 验证后做，
   若未稳定改善则保留 G1-only"。我们的 G1+G2 确实有改善（3.45→2.94），但幅度不足以解决主因。

---

## 8. 命令速查

```bash
# 本地
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

# A100
ssh lz@10.16.46.215
cd /mnt/disk_x/lz/SST_Data

# 训练进度 / 产物
grep "step " outputs/experiments/20261205_0507_mur_baseline/train.log | tail -3

# denoise 评估（正常）
CUDA_VISIBLE_DEVICES=2 $PY scripts/evaluate.py \
  --ckpt outputs/experiments/20261205_0507_mur_baseline/ckpt_last.pt --mode denoise --n 8

# 采样评估：三档对比
CUDA_VISIBLE_DEVICES=2 $PY scripts/evaluate.py --ckpt <ckpt> --mode sample --n 8 --tag off
CUDA_VISIBLE_DEVICES=2 $PY scripts/evaluate.py --ckpt <ckpt> --mode sample --n 8 --reinject --tag g1
CUDA_VISIBLE_DEVICES=2 $PY scripts/evaluate.py --ckpt <ckpt> --mode sample --n 8 --reinject --resample 3 --tag g1g2

# 可视化（批量采样 + 后验均值）
CUDA_VISIBLE_DEVICES=2 $PY scripts/plot_recon.py --ckpt <ckpt> --n 3 --nsamples 8 --reinject --tag mur_g1_k8

# 重训 Stage 1（用户点明 GPU 后）
CUDA_VISIBLE_DEVICES=2,5,6,7 torchrun --nproc_per_node=4 --standalone \
  train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 --tag baseline2
```

---

## 9. 新对话建议的第一句话

> 读这个文件，然后先对比 `/data1/user/lz/SST_Diffusion/code/edm.py` 的
> 逐样本 `visible_mean` 归一化和坐标通道，判断要不要在本项目复现，再决定是否重训 Stage 1。
