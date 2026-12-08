# 会话交接 2026-12-09：整场时间线图、出图规范、E1 因果诊断、RSS MW_OI 核实

接手前先读：本文件 → `AGENTS.md`（§4.9、§5 有本次新增约束）→
`docs/SESSION_HANDOFF_20261208.md` → `README.md`。
本文件只记录**本次会话新增的状态**，旧结论以仓库代码和既有报告为准。

## 0. 一句话状态

无训练/推理任务在跑。整场时间线图（12 帧掩码 + 真值/重建/粗场/线性/误差）已出齐 6 个 case；
出图路径与纬度方向已定死为规范；E1 因果诊断完成（12 帧增益全部来自观测覆盖，不是演变）；
新数据源 RSS MW_OI v5.1 已核实可用并出了对比图。**代码全部未提交 Git。**

## 1. 整场时间线图（本次新增）

`scripts/recon_full_llc.py` 新增：

- `--view timeline`：上 2×6 = 12 个连续小时的**整场**观测掩码（可见 SST / 灰云 / 黄褐陆地，
  角标海域可见率），下两排 (a) 真值 t · (b) 重建 · (c) 粗场 c · (d) 线性插值 ·
  (e)/(f) 两条 |误差|，各带 RMSE。
- `--replot <npz>`：只读已存结果重出图，**不重跑推理**（秒级）。
- npz 新增 `obs_frames`（12 帧观测，°C，不可见 NaN）与 `linear`（全场 Delaunay 插值，
  约 3 s）；metadata 新增 `linear` 指标。旧 npz 缺这两项时 replot 会用
  `source_start_index/cloud_index` 重取掩码、现算线性插值。

已出图（K=2，全部整场 951×701）：

| case | 日期 | 云覆盖 | 扩散 | 粗场 | linear |
|---|---|---|---|---|---|
| 160 | 2012-04-30 | 33% | 0.11 | 0.22 | 1.10 |
| 400 | 2012-09-30 | 91% | 0.18 | 0.24 | – |
| 640 | 2011-09-30 | 60% | 0.32 | 0.33 | – |
| 520 | 2012-02-29 | 91% | 0.39 | 0.43 | 2.19 |
| 760 | 2012-10-31 | 87% | 0.24 | 0.24 | – |
| 40 | 2011-11-29 | 98% | 0.39 | 0.38 | – |

路径：`outputs/reports/figures/20261208_0543_llc_full_b1_resjoint_pmm0.6/timeline/full_case*_<日期>_k2.png/.pdf`

注意：`scripts/plot_recon.py` 里也有一个 patch 版 `--view timeline`，用户 2026-12-09 明确
**只要全场图，不要 patch 图**；该模式是否删除待用户决定（未删）。

## 2. 出图规范（已写入 AGENTS.md，必须遵守）

- 路径：`plotstyle.fig_path(run, kind, stem)` →
  `outputs/reports/figures/<实验目录名>/<图类型>/<类>_case<id>_<YYYYMMDD>_k<K>.png`；
  `run` 从 checkpoint 目录自动推导；数组数据（npz/npy）不进 `figures/`。
- 纬度：`plotstyle.draw()` 固定 `origin='upper'`，**数组行 0 必须是北**。新数据源（MW_OI、
  FY-3D 等源文件多为南→北递增）**必须先翻成北→南再画**，否则静默上下翻转（本次踩过）。

## 3. E1 因果诊断（已完成）

`scripts/diag_causal.py`，45k ckpt，16 个固定 case（`ids16.json`），K=4、32 步、`--reinject`，
同一种子配对。只改输入帧组织方式：

| 变体 | 均值 RMSE | 中位 | 与 full 的配对差 | 赢 full |
|---|---|---|---|---|
| full（12 帧） | **0.429** | 0.428 | — | — |
| last（只喂第 12 帧） | 1.403 | 1.148 | +0.974 | 0/16 |
| reverse（前 11 帧倒序） | 0.455 | 0.429 | +0.026 | 5/16 |
| shuffled（随机置换） | 0.441 | 0.401 | +0.012 | 3/16 |

分档：全空 9 个 case 0.607/2.024/0.625/0.617；>20% 可见 4 个 case 0.151/0.404/0.220/0.199。

**结论**：12 帧的增益几乎全部来自**额外观测覆盖**；帧序在全空档完全无用（0.607 vs 0.617），
只在目标帧自身观测充足时起作用（0.151→0.220，+46%）。当前模型是**时空邻域聚合器，不是
演变外推器**，这与方向误差 23.6° 的缺口一致。

结果：`outputs/reports/20261208_e1_causal/{per_case.json,summary.json}`。

**口径坑（已修）**：该 ckpt 的 `config['norm_scale']` 是 `None`，任何脚本都要回落到
`configs/data/norm.yaml` 的 `scale=3.082`；写成 `or 1.0` 会把 °C 指标放大 3 倍
（首轮 E1 结果因此全错，排序不受影响）。

## 4. 新数据源：RSS MW_OI SST v5.1（已核实）

路径 `/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/rss_mw_oi_sst_v5.1/`
（`raw/YYYYMM/DD/*.nc`、`lists/`、`geo/`）。

| 项 | 事实 |
|---|---|
| 产品 | REMSS L4 MW_OI，微波 OI 融合（AMSR2 / TMI / WindSat） |
| 时空 | 日平均（12:00 UTC 时标）、全球 0.25°（720×1440）、**2011-01 – 2025-12，5479 个文件逐日无缺** |
| 变量 | `analysed_sst`(K)、`analysis_error`(K)、`sea_ice_fraction`、`mask`（位掩码） |
| mask 位 | 1=water, 2=land, 4=lake, 8=sea_ice, 16=river, 32=IR_data, 64=MW_data |
| 关键性质 | **开阔海域无缺测**（OI 已补满）；模型域内有效像素逐日恒定，近岸水陆混格（mask=3）被剔除，占 "water" 像素的 33% |
| 与 LLC 对比 | 2012-06-30 12:00，0.25° 块平均：corr 0.708，bias −0.23 °C，RMSE 0.54 °C（1288 块） |
| 与 JAXA 对比 | 2020-06-30 12:00：corr 0.545，bias −0.61 °C，RMSE 0.88 °C（352 块，JAXA 云区无值） |

滚动脚本：`scripts/plot_mwoi.py`（`--fields <dates>`、`--compare llc:YYYYMMDD jaxa:YYYYMMDD`、`--coverage`）；
图在 `outputs/reports/figures/mw_oi_v5.1/{fields,compare,coverage}/`。

**判断**：它时间上同时覆盖 LLC 段与 JAXA 段，且无缺测，适合当**全局粗场分支的每日低频
背景通道**（值 + analysis_error）。但它已被 OI 补满，**无法告诉模型"哪里真被微波看到"**，
所以替代不了 FY-3D MWRI 的真观测条带；偏差有空间结构（中央海盆偏冷、近岸偏暖），大概率要做
偏差订正。

## 5. 待办（按优先级）

1. **git 未提交**：`AGENTS.md`、`scripts/plot_recon.py`、`scripts/recon_full_llc.py`、
   `scripts/summarize_fulltest.py`、`training/plotstyle.py`、`scripts/diag_causal.py`（新）、
   `scripts/plot_mwoi.py`（新）、`docs/SESSION_HANDOFF_2026120{8,9}.md`。
2. **清理旧图**：`outputs/reports/figures/` 根目录还有本次产生的 20 个平铺旧图（删除被
   auto mode 拦下，需用户执行）：
   `rm outputs/reports/figures/timeline_case*_c0.* outputs/reports/figures/timeline_full_case*.p* outputs/reports/figures/timeline_tl_test_c0.*`
   另有 111 个历史平铺文件（混有 `.npy`），迁移映射表待用户确认后再动。
3. **MW_OI 多天统计**：每月抽若干天、跨 2011–2025，量化 bias/RMSE 的季节与空间稳定性，
   决定是否做偏差订正、能否直接进粗场通道。
4. **FY-3D MWRI 最小验证**（未做）：裁域、云洞时段有效观测率、`Data Quality` 分布、
   与同期 JAXA 偏差。
5. **E7 微波进粗场分支**：设计为 (值, mask, 时龄) 三通道 + 随机丢弃 p≈0.2 + 质量加权 +
   分阶段加入 + 去掉该通道的配对消融。
6. **方向误差缺口**（全空 23.6°）：E1 已说明当前模型不做演变外推，这是"按尺度/按方向
   自适应"的真缺口。
7. `scripts/plot_recon.py` 的 patch 版 timeline 模式是否删除，待用户决定。

## 6. 命令速查

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
D=outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6

# 整场时间线图（从已存 npz 重出，秒级）
$PY scripts/recon_full_llc.py --replot outputs/reports/full_llc_show/full_case160.npz

# 新 case：推理 + 落盘 + 出图（K=8，31 tile，约 30–40 分钟）
CUDA_VISIBLE_DEVICES=N $PY scripts/recon_full_llc.py --ckpt $D/ckpt_last.pt \
  --sample 160 --split test --k 8 --view timeline --out outputs/reports/full_llc_k8

# E1 因果诊断
CUDA_VISIBLE_DEVICES=N $PY scripts/diag_causal.py --ckpt $D/ckpt_last.pt \
  --n 16 --k 4 --steps 32 --reinject

# MW_OI 出图与对比
$PY scripts/plot_mwoi.py --fields 20111129 20120630 20200630
$PY scripts/plot_mwoi.py --fields --compare llc:20120630 jaxa:20200630
```

## 7. 坑与约束提醒

- 训练前先 `nvidia-smi`；本机 8×4090 多人共用。
- 只用 `/home/lz/miniconda3/envs/pytorch/bin/python`；大日志写 `/data1`。
- `rm` 常被权限分类器拦，必要时请用户在输入框执行 `! rm ...`。
- **推理结果必须落盘**（AGENTS.md §4.9）：整场走 `full_case*.npz`，patch 走 `infer_cache`；
  换版式一律 `--replot`，禁止重跑采样。
