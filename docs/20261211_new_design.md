# SST Diffusion Prior：完整场空间先验与 23→1 时空条件扩散实施方案

- 日期：2026-12-11
- 项目：SST Diffusion Temporal
- 执行对象：Claude Code / Codex
- 硬件：4 × NVIDIA A100 80GB
- 目标：建立高质量完整 SST 空间先验，并迁移为历史时序条件下的当前时刻 SST 重建模型。

---

# 0. 首要执行要求

请先完整理解现有仓库，再实施。不要直接重写模型。

## 0.1 当前技术路线

本项目采用四阶段路线：

**Stage 0：数据表示与气候背景诊断**

- 检查 LLC、MUR、OSTIA、JAXA 的数据定义、网格、时间和统计差异。
- 比较 LLC 自身年谐波背景与 MUR 多年气候态。
- 确定统一的 SST 距平定义和标准化参数。

**Stage A：单帧完整场无条件 EDM 先验**

- 使用 LLC4320 Hourly SST。
- 完整 951×701 场训练，不使用独立 256×256 Patch。
- 学习标准化 SST 距平的空间概率分布。
- 使用 SongUNet + EDM。

**Stage B：23→1 时空条件扩散**

- 从 Stage A checkpoint 初始化。
- 输入过去 23 小时 SST 及其观测掩码。
- 只对当前目标帧进行 EDM 加噪和去噪。
- 学习历史条件下当前时刻完整 SST 的条件概率分布。

**Stage C/D：真实卫星适配与后验重建**

- JAXA H08/H09 真实 Skin SST 目标域验证。
- 根据实际域差异决定是否进行自监督适配。
- 最终使用当前时刻有效观测，通过 DPS 进行后验约束。

本次首先完成 Stage 0、A、B。Stage C/D 只保留接口和设计文档，不提前实现未经验证的训练目标。

## 0.2 必须保留的现有工程

仓库：

`SST_Diffusion_Temporal`

优先检查：

- `AGENTS.md`
- `README.md`
- `docs/SESSION_HANDOFF_20261207.md`
- `docs/design_information_horizon.md`
- `docs/data_protocol.md`
- `docs/edm_reuse.md`
- `training/temporal.py`
- `training/cond_edm.py`
- `training/dataset.py`
- `train.py`
- `configs/model/uncond_edm_anom.yaml`
- `scripts/diag_llc_hourly_climatology.py`
- `scripts/build_llc_anomaly_cache.py`

现有实验：

`outputs/experiments/20261211_llc_uncond_anom_b2_500`

现有统计报告：

- `outputs/reports/20261211_llc_hourly_climatology/`
- `outputs/reports/20261211_llc_anom/`

必须检查当前训练进程、checkpoint 和工作区修改。

以下内容必须保留：

1. 原有 12 帧条件残差扩散代码。
2. 已有 SongUNet、EDM、TemporalAdapter 实现。
3. 旧 checkpoint 和实验结果。
4. 当前正在运行的训练任务。
5. 已有数据缓存和预处理结果。

不得删除、覆盖或重命名已有实验。

之前的 `LLC_24h_Unconditional_Spatiotemporal_EDM_Implementation_Plan.md` 作为历史方案保留，不直接照搬其中的 24→24 Patch 设计。

---

# 1. 数据与距平定义

## 1.1 数据分工

| 数据 | 时间分辨率 | 温度定义 | 用途 |
|---|---|---|---|
| LLC4320 | Hourly | 模式表层温度，需核实层深 | Stage A/B 训练 |
| MUR | Daily | Foundation SST | 多年气候态候选 |
| OSTIA | Daily | Foundation SST | 气候态交叉验证 |
| JAXA H08/H09 | Hourly | Skin SST | 真实目标域和观测约束 |

严禁：

- 把 Daily 数据重复 24 次当作 Hourly 真值。
- 把 Foundation SST 直接视为 Skin SST。
- 把 MUR 或 OSTIA 直接作为 LLC 完整场训练标签。
- 未经诊断就混合不同数据源训练。

## 1.2 气候态方案

比较两种主要背景：

A. LLC 自身年、半年谐波背景。

B. MUR 多年 Daily SST 计算的日历日气候态。

定义：

\[
C_{\mathrm{MUR}}(x,d)
=
\operatorname{Climatology}_{\mathrm{MUR}}(x,d)
\]

候选距平：

\[
A_{\mathrm{LLC}}(x,t)
=
T_{\mathrm{LLC}}(x,t)
-
C_{\mathrm{MUR}}(x,d_t)
\]

JAXA 使用同一参考：

\[
A_{\mathrm{JAXA}}(x,t)
=
T_{\mathrm{JAXA}}(x,t)
-
C_{\mathrm{MUR}}(x,d_t)
\]

标准化：

\[
\widetilde A=\frac{A}{s_A}
\]

其中 \(s_A\) 只根据 LLC 训练集有效海洋像素统计。

要求：

1. MUR 使用实际 `analysed_sst` 变量，核对单位、缺测和时间覆盖。
2. 气候态采用多年逐日统计，处理闰年和日历日边界。
3. 记录气候态基准年份和计算窗口。
4. 不使用验证、测试年份的数据构建对应的评估气候态。
5. MUR 插值至 LLC/JAXA 目标网格时，记录插值方式。
6. OSTIA 仅用于敏感性对照，不进入第一版 EDM 训练。
7. 核实 LLC `layer_01` 的 `RC[0]`、`drF[0]`。
8. JAXA 的 `standard_name` 已确认是 `sea_surface_skin_temperature`，不要把它标记为 Foundation SST。

特别注意：MUR Foundation SST 与 LLC 模式表层温度、JAXA Skin SST 之间可能存在系统偏差。减去同一个气候态并不会自动消除这些偏差。

### 必须完成的对照

比较：

- LLC 自身谐波背景；
- MUR 多年气候态；
- OSTIA 多年气候态。

报告：

- 各月份残差均值和标准差；
- 空间分布；
- 残差功率谱；
- 温度梯度统计；
- LLC/JAXA 重叠日期上的残差差异。

如果 MUR 气候态明显不适合 LLC/JAXA 共同表示，不得强行采用。

最终选定一个背景方案，并固定其配置、路径和版本。

不做逐月独立标准化，不得通过分别标准化各月份人为消除真实的季节差异。

## 1.3 数据划分

采用连续时间块划分。

要求：

- 不随机拆分相邻小时。
- 不让同一时间段同时出现在 train/val/test。
- Stage B 的 24 小时窗口必须完全处于同一个 split。
- 时间边界至少留出 23 小时 embargo。
- 记录各 split 的具体日期、样本数和季节覆盖。

LLC 只有约一年多的数据，不能把大量重叠时间窗口误认为大量独立样本。

---

# 2. Stage A：完整场单帧无条件 EDM

## 2.1 研究目标

学习：

\[
p_\theta(A_t\mid E)
\]

其中：

- \(A_t\)：标准化 SST 距平。
- \(E\)：固定海洋域掩码。

这一阶段不使用动态观测条件，不进行时间联合建模。

目的：先让模型学会完整海温场的大尺度空间结构、局部锋面和高频纹理。

## 2.2 数据

原始空间：

\[
H\times W=701\times951
\]

填充到：

\[
704\times952
\]

要求：

- 保留完整区域。
- 不使用独立随机 Patch。
- 海洋有效域参与训练。
- 陆地和域外位置通过固定掩码排除。
- NaN 不得进入模型。
- 填充值不能参与损失。

## 2.3 模型

优先复用当前：

`SongUNet + EDM`

初始配置：

```yaml
model:
  backbone: songunet
  base_channels: 96
  channel_mult: [1, 2, 2, 2]
  input_channels: 2
  output_channels: 1
  attention: lowest_resolution

data:
  height: 704
  width: 952
  original_height: 701
  original_width: 951
  full_field: true

edm:
  sigma_data: 1.0
  sigma_min: 0.001
  sigma_max: 5.0
  P_mean: -1.2
  P_std: 1.0
  rho: 7.0
  sampling_steps: 32
```

以上噪声参数是当前距平方案的初始配置，不是最终标定结果。

必须从实际训练配置和 checkpoint 中核对参数。不要直接套用旧 24→24 方案中的 `sigma_max=80`、`P_std=1.2`。

`sigma_data` 必须与标准化后的训练集统计一致。

## 2.4 训练

使用标准 EDM：

\[
X_\sigma=X+\sigma\epsilon
\]

\[
\mathcal L_{\mathrm{EDM}}
=
\mathbb E[
w(\sigma)
\|D_\theta(X_\sigma,\sigma,E)-X\|_E^2
]
\]

第一版只用标准 EDM Loss。

不加入：

- PSD Loss；
- Wavelet Loss；
- Gradient Loss；
- 高频增强模块；
- 额外的 GlobalCoarseNet；
- 额外的 Transformer。

先建立可靠的纯 EDM baseline。

## 2.5 A100 配置

硬件：

```yaml
hardware:
  num_gpus: 4
  gpu_memory: 80GB
  distributed: DDP
  precision: bf16
```

推荐测试：

| 配置 | Batch/GPU | Accumulation | Global Batch |
|---|---:|---:|---:|
| 保守 | 2 | 4 | 32 |
| 推荐候选 | 4 | 2 | 32 |
| 高吞吐测试 | 8 | 1 | 32 |

先测 Batch 2，再测 Batch 4，最后才测试 Batch 8。

不以显存占用率为目标，优先选择吞吐量稳定、梯度稳定的配置。

初始学习率沿用 `1e-4`，但要检查有效 Batch 改变后是否需要调整。

## 2.6 Stage A 验收

固定 64 个完整验证场。

评价：

1. EDM Loss 及不同 sigma 区间的 Loss。
2. SST 距平均值、标准差和分位数。
3. 生成场与真实场的二维/径向功率谱。
4. 不同频带能量比例。
5. 梯度幅值和锋面统计。
6. 空间结构函数。
7. 生成样本之间的多样性。
8. 不同月份的生成统计。

禁止仅凭生成图片视觉效果判断模型成功。

随机无条件生成样本不得与任意真实样本直接计算 RMSE 并作为重建精度。

Stage A 必须通过验收后，才能进入 Stage B。

---

# 3. Stage B：23→1 时空条件扩散

## 3.1 研究目标

模型学习：

\[
\boxed{
p_\theta(A_t\mid H_t,E)
}
\]

历史条件：

\[
H_t=
\left\{
A_{t-23:t-1}\odot M_{t-23:t-1},
M_{t-23:t-1}
\right\}
\]

输入为：

- 前 23 帧 SST 距平。
- 前 23 帧动态有效观测掩码。
- 固定海洋域掩码。

输出：

- 当前时刻 \(t\) 的完整 SST 距平场。

时间窗口严格为：

\[
[t-23h,t]
\]

不使用任何晚于目标时刻的数据。

## 3.2 数据组织

训练样本：

```text
history:
    A[t-23], M[t-23]
    A[t-22], M[t-22]
    ...
    A[t-1],  M[t-1]

target:
    A[t]
```

张量：

```python
history = [B, 23, 2, 704, 952]
target  = [B,  1, 1, 704, 952]
ocean   = [B,  1, 1, 704, 952]
```

历史 SST 缺失位置填 0，同时提供对应 Mask。

训练时：

- LLC 提供完整 target。
- 历史 LLC 场使用真实 JAXA 连续云掩码模拟缺失。
- 目标帧不使用云缺失标签作为训练真值。
- EDM 噪声只加在 target 上。
- EDM Loss 在完整 LLC 海洋有效域计算。

必须保证历史 Mask 保留时间和空间相关性。

优先复用现有 JAXA mask bank 和连续时间掩码缓存。不要把 23 帧的 Mask 独立随机生成后声称其模拟了真实云遮挡时空结构。

如果缺少连续 Mask 数据，先报告缺失内容和可行的替代方案，不要静默更改训练定义。

## 3.3 网络结构

第一版采用：

**Pretrained SongUNet + Shared History Encoder + Temporal Fusion Adapters**

历史编码器：

```yaml
history_encoder:
  type: shared_2d
  input_channels: 2
  channels: [32, 64, 128]
  frames: 23
```

即 23 帧共享一套空间编码器权重。

特征尺度：

- 1/2：提取局部空间特征。
- 1/4：进行轻量时间卷积或门控融合。
- 1/8：进行时间维 Attention。

Temporal Attention 只沿 23 个历史时间位置进行，不对全部空间位置构建全局时空 Attention 矩阵。

特征注入：

```yaml
temporal_fusion:
  scales: [4, 8]
  scale_4: temporal_conv
  scale_8: temporal_attention
  attention_heads: 4
  residual_adapter: true
  zero_init: true
```

使用零初始化残差适配器，使新增条件分支初始时不破坏 Stage A 预训练网络。

目标分支：

- 继续使用 Stage A 的 SongUNet。
- 当前目标 SST 距平加入 EDM 噪声。
- 在多尺度特征层接收历史条件。
- 输出当前目标帧去噪结果。

不采用：

- 直接把 23 帧拼接成 46 个原始输入通道；
- 完整 3D U-Net；
- 全分辨率时空 Attention；
- VAE 或 Latent Diffusion；
- 无必要的大规模 Transformer。

先检查现有 `training/temporal.py` 的 TemporalAdapter。可以复用其稳定组件，但不能强行把面向 24→24 联合去噪的接口直接套在 23→1 模型上。

如果需要新的历史编码器，单独实现，不要破坏已有 TemporalAdapter 和条件扩散模型。

## 3.4 Stage A 权重迁移

Stage B 初始化：

- 使用 Stage A EMA 权重初始化空间去噪骨干。
- 新增历史编码器随机初始化。
- 新增条件融合适配器零初始化。
- 新建 Stage B optimizer。
- 新建 Stage B EMA。
- 不继承 Stage A optimizer 状态。

学习率初始建议：

```yaml
training:
  backbone_lr: 2.0e-5
  condition_encoder_lr: 5.0e-5
```

所有参数是否训练由配置明确控制。

重点监测 Stage A 已学到的空间结构是否在 Stage B 微调中退化。

## 3.5 Stage B EDM 训练

当前目标帧：

\[
A_t^\sigma=A_t+\sigma\epsilon
\]

条件历史：

\[
H_t=\{A_{t-23:t-1}\odot M,M\}
\]

模型：

\[
\hat A_t=
D_\theta(A_t^\sigma,\sigma,H_t,E)
\]

Loss：

\[
\mathcal L_{\mathrm{EDM}}
=
\mathbb E[
w(\sigma)\|\hat A_t-A_t\|_E^2
]
\]

不增加额外频谱损失。

先证明历史条件确实改善重建，再研究其他损失。

## 3.6 Stage B 显存配置

初始配置：

```yaml
training:
  batch_per_gpu: 1
  gradient_accumulation: 8
  effective_global_batch: 32
  precision: bf16
  gradient_checkpointing: true
```

测试 Batch 2：

```yaml
training:
  batch_per_gpu: 2
  gradient_accumulation: 4
  effective_global_batch: 32
```

如果 Batch 2 峰值显存超过 65 GiB，退回 Batch 1。

重点检查：

- 23 帧历史编码器激活。
- 多尺度条件特征是否被重复保存。
- Attention 中间矩阵。
- 梯度检查点是否生效。
- 是否存在不必要的张量复制。

不要通过裁剪 Patch 解决显存问题。

---

# 4. Stage C：JAXA 真实目标域适配

本阶段不立即启动训练。

JAXA 的变量为 Skin SST，MUR/OSTIA 为 Foundation SST，LLC 表层温度也需要核实实际层深。

首先进行：

1. LLC 与 JAXA 的一阶统计比较。
2. 不同月份的距平分布比较。
3. 空间功率谱和梯度比较。
4. 不同当地太阳时的残差分布比较。
5. JAXA 历史 23 帧的真实云掩码分布比较。

先使用 Stage B 原始权重进行目标域验证。

如果模型在真实 JAXA 上存在明显域差异，再设计自监督适配。

特别禁止：

- 将云下缺失像素当作真实标签。
- 直接对零填充的 JAXA 全场计算普通 EDM Loss。
- 未经验证就使用所有有效观测像素做全场微调。
- 在模型中重复计算当前观测似然。

如果自监督适配目标尚未明确，停止在实验设计阶段，先提交方案，不得擅自启动训练。

Stage A/B checkpoint 必须始终保留。

---

# 5. Stage D：当前时刻 DPS 后验重建

最终模型：

\[
p(A_t\mid H_t,Y_t,M_t)
\propto
p_\theta(A_t\mid H_t,E)
p(Y_t\mid A_t,M_t)
\]

其中：

- Stage B 提供历史条件先验。
- 当前 JAXA 观测提供似然约束。
- DPS 在采样过程中引入观测梯度。

当前观测只通过 DPS 进入，不重复放入历史条件分支。

观测似然需要考虑实际卫星观测误差，不能无依据地固定 `sigma_obs`。

最终恢复：

\[
T_{\mathrm{recon}}
=
C_{\mathrm{MUR}}+\sigma_A\hat A_t
\]

如果最终方案采用了其他背景 \(C\)，这里同步替换。

最终有效观测像素应满足数据一致性要求。

本阶段暂不实现。

---

# 6. 工程实施顺序与 Check

严格执行以下顺序。

## T0：项目和硬件检查

- [ ] 检查 Git 工作区。
- [ ] 检查当前运行的训练任务。
- [ ] 检查 `nvidia-smi`。
- [ ] 检查 4 张 A100 是否全部可用。
- [ ] 检查 Python、PyTorch、CUDA 和 NCCL。
- [ ] 检查数据路径和缓存完整性。

输出：

`outputs/reports/YYYYMMDD_T0_environment/`

## T1：数据与气候态检查

- [ ] 检查 LLC 时间戳和连续小时数量。
- [ ] 检查 LLC 完整海洋域。
- [ ] 检查 MUR Daily 数据变量和时间覆盖。
- [ ] 检查 OSTIA Daily 数据变量。
- [ ] 检查 JAXA Skin SST 定义。
- [ ] 检查 LLC 第一层深度。
- [ ] 生成 LLC/MUR/OSTIA 背景对照。
- [ ] 确定唯一的距平参考背景。
- [ ] 计算训练集标准化参数。
- [ ] 生成严格时间块划分清单。

输出：

`outputs/reports/YYYYMMDD_T1_climatology/`

T1 不通过，不启动正式 Stage A。

## T2：Stage A 模型检查

- [ ] 完整场尺寸正确。
- [ ] Padding 正确。
- [ ] 海洋掩码正确。
- [ ] EDM Preconditioning 正确。
- [ ] Loss 有限。
- [ ] 梯度有限。
- [ ] EMA 正常。
- [ ] Heun 采样正常。
- [ ] 不使用 Patch Dataset。

## T3：Stage A A100 Profiling

先测试：

- Batch 2。
- Batch 4。
- Batch 8。

记录：

- 峰值 allocated/reserved 显存。
- Forward 时间。
- Backward 时间。
- 每秒处理样本数。
- GPU 利用率。
- OOM 情况。

确定正式配置后运行 100–500 step Smoke Test。

## T4：Stage A 训练

完成短程验证后再提交正式训练配置。

保存：

- model；
- EMA；
- optimizer；
- step；
- config；
- seed；
- data manifest；
- Git commit。

## T5：Stage A 先验评价

至少完成：

- EDM Loss。
- 全局距平统计。
- 分区域统计。
- 径向和方向 PSD。
- 梯度分布。
- 结构函数。
- 生成多样性。
- 不同频带能量。

不合格则先定位问题，不直接进入 Stage B。

## T6：Stage B 数据检查

- [ ] 每个样本包含连续 23 小时历史。
- [ ] 最后一帧是唯一目标。
- [ ] 无未来信息。
- [ ] Mask 与 SST 空间位置完全对应。
- [ ] 历史缺失值正确处理。
- [ ] 历史时间戳严格递增。
- [ ] 不跨越 split 边界。

## T7：Stage B 模型和显存检查

- [ ] Stage A 权重加载正确。
- [ ] 新增条件分支注册正确。
- [ ] 零初始化时原空间骨干输出保持一致。
- [ ] 历史信息能够影响目标帧输出。
- [ ] 打乱历史顺序会产生可检测的变化。
- [ ] 不同样本之间没有时间维串扰。
- [ ] 所有新增模块有梯度。
- [ ] Batch 1 和 Batch 2 完成 A100 Profiling。

完成后运行 100–500 step Smoke Test。

## T8：Stage B 条件先验评价

至少比较：

1. Stage A 单帧先验。
2. Stage B 正常历史条件。
3. Stage B 历史条件置空。
4. Stage B 历史顺序打乱。

在相同 LLC 验证样本和掩码下，比较：

- RMSE；
- MAE；
- CRPS；
- 频带 MSE；
- PSD；
- 梯度；
- 结构函数；
- 生成集合的 Spread-Skill。

特别需要验证：时序信息是否真正提高了当前目标帧的缺失重建能力，而不只是降低训练 Loss。

---

# 7. 实验管理规范

实验目录使用：

```text
outputs/experiments/
    YYYYMMDD_HHMM_stage_a_fullfield_edm/
    YYYYMMDD_HHMM_stage_b_temporal_23to1/
```

报告目录使用：

```text
outputs/reports/
    YYYYMMDD_T0_environment/
    YYYYMMDD_T1_climatology/
    YYYYMMDD_T3_memory_profile/
    YYYYMMDD_T5_stage_a_evaluation/
    YYYYMMDD_T8_stage_b_evaluation/
```

每个实验至少保存：

```text
config.yaml
train.log
data_manifest.json
checkpoint/
metrics.json
visualizations/
experiment_summary.md
```

新增或修改的代码必须有对应 Check。

每天更新：

`docs/SST_DIFFUSION_ROUTE_AND_STATUS.md`

记录：

- 当前进度；
- 已完成工作；
- Check 结果；
- 当前问题；
- 下一步计划。

不写无意义的大段描述，保持简洁、可复现。

---

# 8. PyTorch 分布式训练规范

采用：

- `torchrun`；
- 4 个 DDP 进程；
- NCCL；
- 每进程绑定一张 GPU；
- BF16；
- `DistributedSampler`；
- 梯度累积；
- EMA 只在各 rank 同步更新。

梯度检查点使用：

`use_reentrant=False`

DDP 包装之前必须完成所有模型模块注册，不能包装之后再动态增加 Adapter。

保存 checkpoint 由 rank 0 执行。

必须测试：

- 4 卡参数同步；
- DDP 梯度一致性；
- resume；
- EMA 恢复；
- 中断后重新启动；
- 数据 sampler 是否重复或遗漏。

---

# 9. 本次明确禁止的操作

1. 不得直接恢复旧的 24→24 Patch 方案。
2. 不得退回独立 256×256 Patch 训练。
3. 不得擅自换掉 SongUNet。
4. 不得同时增加多个新的网络分支。
5. 不得把 MUR/OSTIA Daily 数据伪装成 Hourly。
6. 不得将 Foundation SST 当作 Skin SST 真值。
7. 不得引入未经验证的频谱辅助损失。
8. 不得在 Stage A 未通过时直接进入 Stage B。
9. 不得在 Stage B 未通过时直接进入 JAXA 微调。
10. 不得删除已有 checkpoint 和历史实验。
11. 不得自动重建大型数据缓存。
12. 不得在没有报告的情况下启动长时间正式训练。

---

# 10. 最终交付

请先完成代码审查和实施，再向用户提交：

1. 当前仓库结构及已有代码复用分析。
2. 当前数据可用性和气候态诊断。
3. Stage A 完整场 EDM 实现。
4. Stage B 23→1 条件 EDM 实现。
5. A100 Batch 1/2/4/8 显存测试结果（只测试适用的配置）。
6. 单卡和四卡训练命令。
7. 全部 Check 结果。
8. 新增和修改文件清单。
9. 配置、checkpoint 和报告的实际路径。
10. 尚未解决的问题及下一步建议。

## 执行终止条件

本次任务完成到：

- Stage A 代码实现和短程验证通过；
- Stage B 代码实现和短程验证通过；
- 4 张 A100 的显存配置经过实测；
- 完整实施文档更新。

**暂时停止，不要自动启动长时间正式训练。先把上述结果和建议的正式训练配置提交给用户确认。**