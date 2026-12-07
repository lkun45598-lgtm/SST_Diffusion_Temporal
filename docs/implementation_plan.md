# 实施方案（Implementation Plan）

2026-12-07 当前主入口为连续 12 个逐小时 LLC 观测的融合式条件扩散，重建第 12 帧，全局粗场与局部分支联合训练。运行命令、环境及缓存约定见 README.md。下文保留早期实施计划，供实验追溯。

目标：在 NVIDIA EDM 的 pixel-space 条件扩散框架上，做出可复现的 SST 缺测重建系统，
并在诊断支撑下加入频率感知模块。本文档只写到当前阶段能确定的部分，后续按 Check 结果更新。

## 1. 总体结构

```
X (完整 SST)  M (观测掩码)  Y = M·X
噪声变量      X_sigma = X + sigma·eps
模型          eps_theta / D_theta(X_sigma; Y, M, sigma)
训练损失      EDM 加权 MSE + lambda_wavelet · L1(Haar DWT 子带)
采样          Heun（保留 EDM 原采样器）+ 可选后验引导
```

三阶段数据与任务：

| 阶段 | 数据 | 时间步 | 监督位置 | 备注 |
|---|---|---|---|---|
| 1 | MUR 逐日 SST | 1 帧 | 全部海洋像素（人工遮挡 + 全图） | 模式输出无云，可整场作标签 |
| 2 | LLC4320 表层 | 11 帧 | 同上 | Temporal Adapter 零初始化，单帧/多帧混合 |
| 3 | JAXA L3C | 11 帧（用户 2026-12-04 确认） | 仅人工遮挡且真实有效的位置 | 真实云下未知，绝不入损 |

## 2. 数据与网格决策（2026-12-04 已定）

目标网格：**104–123°E，15–29°N，0.02°，951×701（666,651 点），第 0 行在北**。
边界取整数是为了同时精确落在 JAXA 0.02° 与 MUR 0.01° 的格点上：

- JAXA L3C 网格 lat = 60−0.02n、lon = 80+0.02m，104 = 80+0.02×1200、123 = 80+0.02×2150、
  15 = 60−0.02×2250、29 = 60−0.02×1550 → **直接裁剪，零插值**。
- MUR 0.01° 网格的偶数点即目标格点 → **抽取，零插值、零模糊**。
- LLC4320 face 5 的 Δlon = 0.02084°、Δlat ≈ 0.01778°（随纬度 0.0169–0.0185），
  与目标格点 0% 重合、中位距离 0.0077° → **唯一需要双线性重采样的源**，
  两边格距比约 1.03，平滑很小。

其它约定：

- Stage 1 用 **MUR**；NSCS ROMS 数据本轮不使用（仅作后备与物理对照）。
- JAXA 用 `jaxa_raw_data_L2/` 里的 L3C（全球盘 6001×6001），不用只覆盖 111–118°E 的提取版。
- JAXA 有效观测定义为 `isfinite(sst) & quality_level >= 4`。
- 所有源转 °C；缺失用 NaN + 掩码，禁止以 0 表示缺失；域外单独编码为"未知"，不得标成陆地。
- 重采样只在 LLC 上发生，mask 与温度用同一套权重，陆地不参与加权（不跨陆插值）。


## 3. 代码复用清单

见 `docs/edm_reuse.md`。摘要：

- 直接复用：`torch_utils/{misc,persistence,distributed,training_stats}.py`、
  `training/{loss,networks}.py` 的 `SongUNet`、EDM preconditioning 公式、Heun 采样器、
  EMA、`training_loop.py` 的分布式与日志骨架。
- 修改：`training/dataset.py` → SST patch dataset；`train.py` → 三段式入口 + 条件通道。
- 新增：`training/{conditioning,temporal,frequency,wavelet,plotstyle}.py`。

## 4. Baseline（Step 3）

- 输入 `[B,1,H,W]`：`X_sigma`；条件 `[B,3,H,W]`：`y·V`、`V`、`E`（沿用旧项目已验证的
  E / V 语义：E 参与扩散海域，V 可见观测，H=E\V 计损失）。
- 输出单通道干净场，preconditioning 只作用于 `X_sigma`，条件通道不进 `c_skip/c_out`。
- 缺失填充值一律 0 且由 mask 通道区分，不以数值 0 作为缺测标记。
- 验证：前向/反向、梯度有限、checkpoint 存取、单批采样、8–16 样本过拟合到接近 0 损失。

## 5. 频率诊断（Step 4，先于任何频率模块）

固定验证样本与随机种子，用完整 LLC 场构造接近 JAXA 云洞形态的人工掩码，统计：

- 按 sigma 分层：低频/中频/高频误差、LH/HL/HH 子带误差、PSD 误差、梯度幅值与方向误差；
- 按缺测率分层（如 0.1/0.3/0.5/0.7）与按局部观测支持 q_s 分层；
- 输出到 `outputs/reports/freq_diag/`，图按场图规范。

结论用于决定：模块插入层、子带权重、是否值得做方向性处理。

## 6. 频率模块（Step 5，逐个加入）

- Module A：Noise-level Adaptive Frequency Modulation。固定 Haar DWT 分解中间特征，
  以 sigma embedding 产生 LH/HL/HH 三方向门控，`F_o ← F_o + g_o·ΔF_o`，输出投影零初始化。
  首版只插 1–2 个中高分辨率层。
- Module B：Observation-aware Cross-band Interaction。由 LL/LH/HL/HH 与 q_s（局部观测比例，
  由 mask 多尺度平均得到）共同产生 ΔF_o；轻量卷积，不用 attention；缺失区不关闭高频生成。
- Module C：Multi-scale Wavelet Supervision。`L_total = L_EDM + λ·Σ α_{s,o}·L1(Ŵ, W)`，
  JAXA 阶段用系数级有效掩码，避免跨越未知区。

每个模块单独 Check（形状、初始化近似恒等、梯度、损失有限、单批前反向）后再加下一个。

## 7. 时空扩展（Step 6）

- 输入 `[B,T,1,H,W]`，B·T 合并进空间网络；在 1–2 个中低分辨率层把特征 reshape 回
  `[B,T,C,h,w]`，做 `TemporalConv1d`（沿 t），`h ← h + alpha·conv(h)`，alpha 与输出投影零初始化。
- OFF 模式必须与 Stage 1 输出逐位接近（容差内）；ON 模式维度正确。
- 单帧/多帧混合比例可配；不混合 MUR 日尺度与 LLC/JAXA 小时尺度。

## 8. 三阶段训练（Step 7）

- Stage 1：MUR，完整场 + 真实 JAXA 缺失掩码形状作为人工遮挡，在被遮挡的海洋像素计损。
- Stage 2：载入 Stage 1 权重，冻结/低 lr 微调策略按稳定性决定；先训新参数再联合微调。
- Stage 3：JAXA，`M_real` 真实有效掩码，`S` 抽自 `M_real`，`V = M_real − S`，
  仅 `S` 位置计损；真实缺测像素既不进像素损失也不进小波损失。要写显式断言检查。

## 9. 实验与指标

E0–E6 见任务书。指标：RMSE/MAE、PSD 误差、子带误差、梯度幅值/方向误差、Ensemble Spread、
CRPS（若多样本）。分层：全域 / 人工遮挡区 / 缺测率 / 频段 / 方向。
另加"参数量相当的非谱残差块"对照，排除容量效应。

## 10. 里程碑与 Check 门

| Step | 交付 | Check |
|---|---|---|
| 0 | 环境/仓库 | 版本、GPU、commit 记录 |
| 1 | 数据清单 | 四源字段、时间、单位、缺测比例 |
| 2 | Dataset | 单帧/11 帧形状、掩码、归一化、可视化 |
| 3 | Baseline | 前向/反向/采样/过拟合 |
| 4 | 频率诊断 | 分层误差表与图 |
| 5 | A/B/C 模块 | 逐模块恒等初始化与梯度 |
| 6 | Temporal Adapter | OFF 一致、ON 维度、t 维卷积 |
| 7 | 三阶段 | 权重迁移、JAXA 无泄漏断言 |
| 8 | 参数调试 | 损失下降、显存、速度 |
| 9 | 正式实验 | 配置可复现、指标表 |
