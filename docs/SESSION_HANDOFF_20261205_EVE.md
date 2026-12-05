# 会话交接（2026-12-05 晚）

新对话从这里开始。顺序：本文件 → `AGENTS.md` → `docs/implementation_plan.md`。
上一份 `docs/SESSION_HANDOFF_20261205_PM.md` 的 §1 结论（"Stage 1 完全没有训练好"）
**已被本文件推翻**，其余章节（环境、传输、DDP 记录）仍有效。

---

## 1. 一句话现状

**Stage 1 其实训练得不错，之前的"没训练好"是评估取错权重造成的。** 换成 `model` 权重后
重建误差从 2.94 °C 降到 1.72 °C，云洞斑点消失。**但真实水平是 1.006 °C，仍比线性插值的
0.392 °C 差 2.6 倍**——这才是现在要解决的问题。逐样本中心化（B1）正在 4 卡训练。

---

## 2. 本轮推翻的三条旧结论

根因：`train.py` 的 EMA 半衰期照抄 EDM 的 500 kimg，而等效 batch 只有 16（EDM 是 512），
衰减率 0.5^(16/500000)≈0.999978、平均窗口约 45000 步。Stage 1 只跑 20000 步，
结束时 EMA 里仍有 **64% 是随机初始化权重**（实测 ‖ema−model‖/‖model‖=0.198）。
而 `evaluate.py` / `plot_recon.py` 原本**优先加载 EMA**。

| 旧结论 | 实情 |
|---|---|
| sample RMSE 3.45 °C，云洞满屏空间不相关斑点 | 那是 2/3 未训练的 EMA。model 权重：**1.719 °C**（单样本）、高频占比 0.007（真值 0.003） |
| σ_max 80 vs 20 无差别 → "σ_max 不是原因" | model 权重下 **σ_max 越大越好**：80→1.006、30→1.025、10→1.300、5→1.660 |
| G1+G2(resample=3) 从 3.45 改善到 2.94 | model 权重下 G2 **有害**：1.006 → 1.719 |
| denoise 分层表（σ=0.03 时 0.089 °C 等） | 全部作废，已用 model 权重重测，见 §3 |

**推论：2026-12-05 之前所有基于 EMA 的数字都不可作为结论。**

---

## 3. 参照系（本轮最重要的新东西）

全部用 `ckpt_last.pt` 的 `model` 权重，固定验证集 seed 20261205 前 8 个 patch，
指标只在 L（云洞且有真值）区、单位 °C。

### 3.1 非学习基线（`scripts/baseline_interp.py`，CPU）

| 方法 | RMSE | MAE |
|---|---|---|
| 填 patch 可见均值 | 1.442 | 1.228 |
| 最近邻 | 0.438 | 0.292 |
| **Delaunay 线性** | **0.392** | 0.257 |
| 归一化高斯卷积 | 0.832 | 0.588 |

云洞占海域 30%–74%，但 SST 在 0.01° 上极平滑，线性插值只要 0.392 °C。

### 3.2 扩散模型

| 设置 | RMSE |
|---|---|
| denoise σ=0.03 / 1 / 10 / 30 | 0.026 / 0.171 / **0.393** / 0.557 |
| sample σ_max=80，仅 G1 | **1.006** |
| sample σ_max=80，G1+G2(3) | 1.719 |

**网络的单步条件去噪是合格的**（σ=10 时 0.393，与线性插值持平）；
差距出在 σ=80→0 的整条采样轨迹上。

### 3.3 误差性质诊断

逐样本统计云洞平均偏差 vs 该 patch 可见均值偏离全局 `mu` 的量：

| 样本 | 云洞偏差 | 可见均值偏离全局 mu |
|---|---|---|
| 7 | **+2.79** | **−11.10** |
| 13 | +1.95 | −6.55 |
| 15 | +1.41 | −6.42 |
| 10 | −1.43 | −2.58 |
| 4 | −0.06 | +3.51 |

**相关系数 −0.738**；云洞偏差 RMS 1.011，而整体 RMSE 1.006。
→ 误差几乎全部是"向全局中心 26.565 回归"造成的系统偏差，不是随机误差。
→ 这是 B1（逐样本中心化）的直接依据。

---

## 4. 本轮代码改动

| 文件 | 改动 | 说明 |
|---|---|---|
| `training/dataset.py` | 新增 `center="global"\|"visible"`、`scale=None`；返回 `mu` 字段 | visible = 按本样本 V 内观测均值中心化（对应旧仓库 `visible_mean`），只用观测像素，不泄漏云洞 |
| `train.py` | 新增 `--center`（默认 visible）、`--norm-scale`、`--ema-halflife`（默认 10 kimg）、`--keep-every`（默认 5000）；日志首行打印归一化参数 | `--keep-every` 另存 `ckpt_stepXXXXXX.pt`，用来画验证曲线 |
| `scripts/evaluate.py` | 新增 `--weights {model,ema}`（**默认 model**）、`--sigma-max`、`--sigma-min`；按 ckpt 的 `center`/`norm_scale` 建验证集并逐样本还原 °C | 旧 ckpt 无 `center` 字段 → 自动回落到 global，历史结果仍可复现 |
| `scripts/plot_recon.py` | 同上；`mu` 改为逐样本数组 | |
| `scripts/baseline_interp.py` | **新增**：非学习插值基线 | CPU，几分钟 |
| `outputs/reports/baseline_interp.md` | **新增**：本节 §3 的完整记录 | |

`configs/data/norm.yaml` **未改**（三阶段共享的物理量）。B1 的 `norm_scale=1.244` 记在
实验目录的 `config.yaml` 里。

### 为什么 B1 还要改 scale

逐样本中心化后只剩 patch 内变化。实测 200 个 patch：patch 内观测 std 均值 1.01 °C、
RMS **1.244 °C**。若沿用全局 `scale=3.325`，归一化后信号 std 只有 0.30，
而 `sigma_data=1.0` 是按 1.0 设计的，预条件与损失权重都会失配。
改成 1.244 后归一化 std≈1.14（另一次抽样），与 1.0 基本匹配。

---

## 5. 正在跑的实验

```
远端 /mnt/disk_x/lz/SST_Data/outputs/experiments/20261205_1407_mur_b1_vc_s1244/
CUDA_VISIBLE_DEVICES=2,5,6,7 torchrun --nproc_per_node=4 --standalone train.py \
  --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 \
  --tag b1_vc_s1244 --center visible --norm-scale 1.244 --ema-halflife 10 --keep-every 5000
```

- 2026-12-05 14:07 启动，约 720 ms/step，预计约 4 小时（约 18:00 结束）。
- 交接时进度 2820/20000，loss 0.0513，20 GiB/卡，无报错（DDP grad-stride warning 无害）。
- 会在 5000/10000/15000/20000 各留一份 `ckpt_stepXXXXXX.pt`。
- **A100 上只有 2、5、6、7 可用**；0/1/3/4 被别人占满（4 号曾占 73.5 GB，直接起会 OOM）。

---

## 6. 下一步（已与用户商定方向，未执行）

### 6.1 立即：评估 B1

用 `--weights model` 评四个 checkpoint，画出 RMSE 随步数的曲线，同时和 0.392 对比：

```bash
CUDA_VISIBLE_DEVICES=2 $PY scripts/evaluate.py --ckpt <dir>/ckpt_step005000.pt \
  --mode sample --n 8 --reinject --weights model --tag b1_s5k
# 依次 s10k / s15k / s20k，最后跑 plot_recon --n 3 --nsamples 8 看后验均值
```

判据：20k 处 RMSE 相比 15k 是否还在明显下降（>3%/5k 步）。是则 `--resume` 续训；
已平则说明步数不是瓶颈。

### 6.2 然后：短周期参数筛选（用户同意的主线）

不要用 4 小时的正式训练做 A/B。改为：

- 每组 **3000 步**，约 35 分钟；单卡一组，四组并行。
- 评估只用固定验证集的 8 个样本 + K=8 后验均值 RMSE，几分钟。
- **一次只改一个变量**，每轮 3–4 组。
- 筛出最优组合后再跑**一次** 20000 步正式训练。

第一轮候选（按可疑程度）：

| 参数 | 候选值 | 依据 |
|---|---|---|
| `P_mean` | −1.2 / −0.4 / +0.4 | 现有值为推理决定、未验证；σ>10 只占 0.2%，而采样必须穿过大 σ 区 |
| `--lr` | 1e-4 / 3e-5 | EDM 是 1e-3@batch512，线性缩放到 batch 16 应为 3.1e-5；现用 1e-4 约 3.2 倍 |

**注意**：`outputs/reports/stage1_params.md` §3 对 P_mean 保留 −1.2 的理由是"多训低噪声有利于
高频恢复"，但本轮测出误差几乎全是低频系统偏差，这个理由已不成立。

### 6.3 更后面：回归损失项（CorrDiff 式）

若后验均值仍是主要瓶颈（打不过 0.392），这是最有希望的改动：
确定性分支直接拟合条件均值 + 扩散只学残差。不违反 EDM 约束（预条件/loss/采样器都不动）。
用户已认可方向，未动手。**等 §6.1 结果再决定。**

---

## 7. 文献调研结论（2026-12-05，用户提出）

用户对 RePaint/DPS/CoPaint/DAPS/TD-Paint 做过系统调研，结论已讨论：

1. **方向 A（noise-level-aware RePaint）本项目已实现**，就是 `heun_sample` 的 `reinject`(G1) 与
   `resample`(G2)。开放的问题是**调度**（哪些 σ 重采样、几遍），不是机制本身。
   注意：G2 在 model 权重下是有害的（见 §2），调度必须重做。
2. **DPS 在无噪声观测下是重复约束**——条件模型已在 `y·V` 上给出观测值。真正有价值的场合是
   **Stage 3 的真实 JAXA 观测（有 0.3–0.5 K 反演误差）**。
3. **DDNM/DDRM 在掩码算子下退化为恒等投影**，可移植点只有"确定性注入 vs 我们现在的随机注入"。
4. **TD-Paint 的逐像素噪声等级**最贴合本项目研究问题，但需要训练时改动，排在 Stage 2 之后。
5. **EDM2（Karras 2024）**：ImageNet-512 FID 8.00→2.56，但收益在大模型/latent/大 batch 下取得；
   对我们直接有用的只有 **post-hoc EMA**（离线合成任意半衰期，正好治本轮踩的坑）和
   "先调噪声分布与 lr 再动架构"这条经验。改骨干层违反 AGENTS.md，放最后。
6. **CorrDiff（Mardani 2024, NVIDIA）**：回归 + 残差扩散两阶段，最对症，见 §6.3。
7. 时序轨迹类工作（Trajectory-Stabilized 等）**必须等 Stage 2 训出来才有对象**。

---

## 8. 坑

1. **EMA 必须按 batch 缩放**：半衰期 kimg 是"千张图"，不是"千步"。小 batch 下照抄 EDM 会得到
   一个几乎没训过的平均权重。新默认 10 kimg（窗口约 900 步）。
2. **`--weights` 默认已改成 `model`**，历史 EMA 数字不可与之后数字混用。
3. `torch.randn(x.shape[1:])` 会丢通道维（旧坑，未复现，仍有效）。
4. `items` 的 `E`/`V` 是 5 维，绘图索引前必须 `flatten(0,1)`。
5. **单样本 RMSE ≠ 模型精度**：后验采样下单样本 ≈ 后验均值的 √2 倍，必须说明是哪个。
6. **远程 GPU 4 常年被别人占 73 GB**，起训练前先 `nvidia-smi`，需要约 20 GB/卡。
7. `torchrun` 要在远端 `nohup ... &` 起，直接 ssh 前台跑会被本地超时打断。

---

## 9. 命令速查

```bash
# 本地
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

# A100
ssh lz@10.16.46.215
cd /mnt/disk_x/lz/SST_Data

# 训练进度
tail -3 outputs/experiments/20261205_1407_mur_b1_vc_s1244/train.log

# 评估（model 权重）
CUDA_VISIBLE_DEVICES=2 $PY scripts/evaluate.py --ckpt <ckpt> \
  --mode sample --n 8 --reinject --weights model --tag <tag>

# 可视化（批量采样 + K=8 后验均值）
CUDA_VISIBLE_DEVICES=2 $PY scripts/plot_recon.py --ckpt <ckpt> --n 3 --nsamples 8 \
  --reinject --weights model --tag <tag>

# 插值基线（CPU）
$PY scripts/baseline_interp.py --stage mur --n 8

# 重训 / 筛选（4 卡；筛选时改成单卡 nproc_per_node=1 + 不同 CUDA_VISIBLE_DEVICES）
CUDA_VISIBLE_DEVICES=2,5,6,7 nohup $PY -m torch.distributed.run --nproc_per_node=4 \
  --standalone train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 \
  --tag <tag> --center visible --norm-scale 1.244 --ema-halflife 10 --keep-every 5000 \
  > outputs/<tag>.log 2>&1 &
```

---

## 10. 新对话建议的第一句话

> 读 `docs/SESSION_HANDOFF_20261205_EVE.md`。B1（`20261205_1407_mur_b1_vc_s1244`）应该已经跑完，
> 先用 `--weights model` 评 5k/10k/15k/20k 四个 checkpoint，看 RMSE 曲线是否还在降，
> 再决定是续训还是转入 §6.2 的参数筛选。
