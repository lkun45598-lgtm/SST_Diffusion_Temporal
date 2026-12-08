# 会话交接 2026-12-08：完整训练、全测试集评估、可视化与数据源核实

接手前先读：本文件 → `AGENTS.md` → `docs/SESSION_HANDOFF_20261207.md` → `README.md`。
本文件只记录**本次会话新增的状态**，旧结论以仓库里的代码和报告为准。

## 0. 一句话状态

45000 步残差模型已训练完成，固定 16 case 与**全测试集 863/863** 均已评估完毕。
可视化脚本已支持融合+残差，RMSE 标注与 `evaluate.py` 不一致的 bug **已定位并修复**
（漏传 `ratio`，见第 5.1 节）。当前无训练/推理任务在跑。

## 1. 运行状态（已全部结束）

补充分片与合并已完成，**当前没有进程在跑**。

| 项 | 内容 |
|---|---|
| 补充分片 | `evaluate.py` × 4（PID 3335333–3335336，GPU 0/1/4/5），tag `ft8_s3_0..3` |
| 目的 | 补 g3 分片的 108 个 case（原进程 3239041 在 GPU 3 上被他人任务压住，用户已 kill） |
| 启动时间 | 约 07:20 前（`etime` 7 分钟时记录），预计 10–15 分钟一个分片 |
| 结果目录 | `outputs/reports/eval/ft8_s3_*.json` |

```bash
ls outputs/reports/eval/ft8_s3_*.json | wc -l     # 到 4 就可合并
ps -eo pid,etime,cmd | grep "[e]valuate.py"
```

**注意**：PID 3239041 若仍在（用户 kill 可能未生效），它也会写 `ft8_g3.json`，与补充分片重复。
种子由样本下标确定性生成，两者结果应当一致，不会矛盾。

## 2. 训练结果

`outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6`

- 45000 步，等效 batch 12（6 卡 × batch 2），lr 1.22e-4，254.3 min
- 残差、`sigma_data=0.22`、`P_mean=-0.6`、`P_std=1.2`，`--fusion --residual`
- 损失 0.5237 → 0.0573
- checkpoint：`ckpt_step015000/030000/045000.pt`、`ckpt_last.pt`

**坑（已修）**：`run_pipeline.sh` 阶段 4 曾因 `read -r TAG ISRES SIG SD PM` 多读一个变量
（python 只打印 4 个字段）导致 `--p-mean` 拿到空值，训练启动即崩、`PIPELINE_DONE` 是假信号。
已改为 4 个变量并加非空断言。

## 3. 评估结果

### 3.1 固定 16 case（K=8，32 步，`split test`，`--reinject`）

RMSE °C，按目标帧可见率分档：

| 模型 | 全空 (9) | (0,5%] (3) | >20% (4) |
|---|---|---|---|
| **45k 残差 pmm0.6** | **0.560** | **0.243** | **0.144** |
| 10k 残差（同臂） | 0.742 | 0.456 | 0.251 |
| 10k 绝对场对照 | 0.992 | 0.755 | 0.359 |
| 45k 绝对场 baseline | 0.699 | – | 0.169 |
| 粗场 | 0.542 | 0.252 | 0.256 |
| 非学习 linear | 3.044 | 0.721 | 0.320 |

细尺度（45k 残差）：梯度相对误差 0.229 / 0.062 / 0.027；方向误差 23.7° / 18.0° / 11.9°；
高频占比 0.0007 vs 真值 0.0006（不再过冲，10k 绝对场曾 0.0029 vs 0.0016）。

### 3.2 全测试集（863 起点，K=8，**已全部完成**）

| 方法 | RMSE | MAE | 梯度相对误差 | 方向误差 | 高频占比 | 真值高频 |
|---|---|---|---|---|---|---|
| 扩散模型 | **0.231** | 0.160 | 0.052 | 15.3° | 0.0048 | 0.0048 |
| 粗场 c | 0.293 | 0.218 | 0.059 | 16.9° | 0.0047 | 0.0048 |
| linear | 0.795 | 0.566 | 0.096 | 26.5° | 0.0051 | 0.0048 |

按可见率分档：

| 方法 | =0 (32) | (0,5%] (163) | (5%,20%] (204) | >20% (464) |
|---|---|---|---|---|
| 扩散模型 | 0.473 | 0.371 | 0.267 | 0.150 |
| 粗场 c | **0.433** | 0.386 | 0.321 | 0.239 |

- 模型 RMSE 中位数 0.190，p90 0.459，最大 0.908，**无 case 超过 1 °C**（0/863）
- **唯一输给粗场的是全空档**（0.462 vs 0.430）——这是额外数据（微波）要补的地方
- 5–20% 档首次有样本（174），模型优势明确（0.271 vs 0.324）
- 方向误差全空档 23.6°，仍是最大短板

报告：`outputs/reports/20261208_fulltest/summary.md`、`full_test_merged.json`

## 4. 可视化

### 4.1 全场重建

`scripts/recon_full_llc.py`（本次新增残差支持、`--k` 参数、出图）

| case | 日期 | 云覆盖 | 扩散 RMSE | 粗场 RMSE | 图 |
|---|---|---|---|---|---|
| 1 | 2012-06-30 | 47% | 0.327 | 0.331 | `full_llc_case1.png` |
| 3 | 2011-12-30 | 100% | 0.540 | **0.460** | `full_llc_case3.png` |
| 4 | 2012-08-31 | 60% | **0.178** | 0.200 | `full_llc_case4.png` |
| 160 | 2012-04-30 | 33% | **0.114** | 0.220 | `full_llc_case160.png` |
| 640 | 2011-09-30 | 60% | **0.322** | 0.329 | `full_llc_case640.png` |
| 520 | 2012-02-29 | 91% | **0.385** | 0.428 | `full_llc_case520.png` |
| 400 | 2012-09-30 | 91% | **0.183** | 0.239 | `full_llc_case400.png` |
| 760 | 2012-10-31 | 87% | 0.240 | **0.235** | `full_llc_case760.png` |
| 40 | 2011-11-29 | 98% | 0.386 | **0.379** | `full_llc_case40.png` |

后六张（`full_llc_case{40,160,400,520,640,760}`）是 6 卡并行、K=8 跑的，数据在
`outputs/reports/full_llc_show/`。观察：云量不是唯一决定因素（91% 云的两张分别赢 23% 和 10%），
云量 >85% 后基本打平并出现系统偏差（+0.14 / −0.10 °C）。

K 的影响（同 case 4）：K=2 → 0.178，**K=8 → 0.148（−17%）**。K 只降采样方差，不修正全空块的
系统偏差。

### 4.2 patch 图

`scripts/plot_recon.py` 已扩到融合+残差，多出「粗场 c」一列，支持 `SST_EVAL_IDS` 指定 case。
图：`outputs/reports/figures/recon_full45k.png`。

图上的 RMSE 标注已与 `evaluate.py` 对齐（见 5.1）。

## 5. 已解决的问题（留档，避免重踩）

### 5.1 `plot_recon.py` 的 RMSE 标注与 `evaluate.py` 不一致（已修）

**根因**：`plot_recon.py` 构造 `SSTDataset` 时**漏传 `ratio`**，用了默认云量区间而非 checkpoint
里的 `(0.0, 1.0)`。同一个样本下标因此取到**同一天、但不同云掩码**的数据，日期对得上、
掩码像素数对不上（例：case 3 是 21491 vs 65524）。

**修法**：加 `ratio=tuple(cfg.get("ratio") or (0.1, 0.8))`。修复后四个 case 的 L 掩码像素数为
24101 / 24733 / 65524 / 38953，与 `evaluate.py` 完全一致。

残留差异只剩 K=8 的采样方差（空块上换种子 0.44–0.59 的幅度），属于方法本身，不是 bug。

### 5.2 缓存 key 曾漏掉 case 列表（已修）

`infer_cache.make_key` 原先不含 `ids`，换一批 case 会命中旧缓存。已在 `plot_recon.py` 里
把 `ids=ids` 加进 key。

## 6. 数据源核实结论（重要，已写入 AGENTS.md §2）

| 源 | 结论 |
|---|---|
| **模型域** | **104–123°E / 15–29°N，951×701，0.02°**（`training/grids.py`）。旧文档写的 111–118/15–24 是 `jaxa_extract_L3` 的盒子，不是模型域 |
| JAXA 训练源 | `jaxa_data/jaxa_raw_data_L2`，全球 Himawari-8 AHI L3C 逐小时 0.02°，201507–202502，按模型域裁 |
| JAXA extract | `jaxa_data/jaxa_extract_L3`，451×351，111–118/15–24，是子盒，**不是训练网格** |
| **FY-3D MWRI** | **真微波**。全球 0.25°（720×1440），201904–202512，升/降轨各一次；int16×0.01=K，缺测 −9999；带 `Data Quality`、`Solar_Flare`。云下可穿（非降水云） |
| FY-3E MERSI | **红外，不是微波**。1 km 条带，**仅 202312**；`cut/*.npz` 已裁 15–24/111–118，只覆盖模型域中部约 1/4，权限已开（0777） |

FY-3D 在模型域上约 **76×56 个格点**，天然只能进全局粗场分支。

## 7. 待办（按优先级）

1. ~~合并补充分片~~（已完成）：注意 `ft8_s3_*` 与 `ft8_g3` 样本重复，合并只用
   `--pattern 'ft8_g[0-7].json'`。
2. ~~查清 5.1 的掩码不一致~~（已修：漏传 `ratio`）。
3. **FY-3D MWRI 最小验证**：裁到 104–123/15–29；统计云洞时段有效观测率、`Data Quality` 分布、
   与同期 JAXA SST 偏差。三项决定它能否直接进条件通道。
4. **E7：微波进粗场分支**。设计要点：额外通道配 (data, mask, 时龄) 三件套；随机丢弃 p≈0.2；
   按质量标记加权；分阶段加入（气候态 → 前一日 L4 → 微波），每步做去掉该通道的配对消融。
5. **E1 因果诊断**：同一 ckpt，喂满 12 帧 / 只喂最后 1 帧 / 打乱帧序，回答"用覆盖还是用演变"。
6. **方向误差**（全空 23.6°）六臂、K、训练量都改不动，是"按尺度/按方向自适应"的真缺口。
7. **git 未提交**：`AGENTS.md`、`scripts/plot_recon.py`、`scripts/recon_full_llc.py`、
   `scripts/summarize_fulltest.py`（新增）。

## 8. 命令速查

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
D=outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6

# 全测试集汇总（分片齐全后）
$PY scripts/summarize_fulltest.py --pattern 'ft8_*.json' --out outputs/reports/20261208_fulltest

# 单 patch 重建图（4 个 case）
SST_EVAL_IDS=outputs/reports/20261207_b1_joint/ids_vis.json CUDA_VISIBLE_DEVICES=N \
  $PY scripts/plot_recon.py --ckpt $D/ckpt_last.pt --n 4 --nsamples 8 --steps 32 --reinject \
  --split test --tag full45k

# 全场重建（单 case，K=8）
CUDA_VISIBLE_DEVICES=N $PY scripts/recon_full_llc.py --ckpt $D/ckpt_last.pt \
  --sample 4 --split test --k 8 --out outputs/reports/full_llc_k8

# E0 非学习基线（纯 CPU）
SST_EVAL_IDS=outputs/reports/20261207_b1_joint/ids16.json $PY \
  scripts/diag_spacetime_baseline.py --ckpt $D/ckpt_last.pt --out outputs/reports/20261208_e0_baseline

# 残差自检（CPU）
$PY scripts/check_residual.py
```

## 9.5 整场时间线图（2026-12-08 下午新增）

`scripts/recon_full_llc.py` 新增 `--view timeline` 与 `--replot`：

- 图内容：上 2×6 = 12 个连续小时的**整场**观测掩码（可见 SST / 灰云 / 黄褐陆地，角标可见率），
  下两排 (a) 真值 t · (b) 重建 · (c) 粗场 c · (d) 线性插值 · (e)/(f) 两条 |误差|，各带 RMSE。
- `--replot outputs/reports/full_llc_show/full_case<id>.npz`：只读已存结果重出图，秒级。
- npz 新增 `obs_frames`（12 帧观测，°C，不可见 NaN）与 `linear`（全场 Delaunay 线性插值）；
  metadata 新增 `linear` 指标。旧 npz 缺这两项时，replot 会用 `source_start_index` 重取掩码、
  现算线性插值（全场约 3 s），不需要重跑采样。
- **出图路径规则（2026-12-08 下午定，代码在 `plotstyle.fig_path`）**：
  `outputs/reports/figures/<实验目录名>/<图类型>/<类>_case<id>_<YYYYMMDD>_k<K>.png`
  - `<实验目录名>` 从 checkpoint 路径推导，图跟着模型走；
  - `<图类型>` = `timeline` / `patches` / `full`；
  - 数组数据（npz/npy）不进 `figures/`，留在 `full_llc*` / `eval` 等结果目录；
  - 不再手填 `--tag` 决定目录，`--tag` 只作附加标识。
- 已出图：`figures/20261208_0543_llc_full_b1_resjoint_pmm0.6/timeline/full_case{40,160,400,520,640,760}_<日期>_k2.png/.pdf`。

**约束（已写入 AGENTS.md §4.9）**：推理结果必须落盘，禁止为了换版式重跑采样。

## 9.6 E1 因果诊断结果（2026-12-08 晚，已完成）

`scripts/diag_causal.py`，45k ckpt，16 个固定 case，K=4、32 步、`--reinject`，同一组种子配对。
四种输入组织方式（只改条件，真值/计损区/可见掩码逐位相同）：

| 变体 | 均值 RMSE | 中位 | 与 full 的配对差 | 赢 full 的 case |
|---|---|---|---|---|
| full（12 帧） | **0.429** | 0.428 | — | — |
| last（只喂第 12 帧） | 1.403 | 1.148 | +0.974 | 0/16 |
| reverse（前 11 帧倒序） | 0.455 | 0.429 | +0.026 | 5/16 |
| shuffled（前 11 帧随机置换） | 0.441 | 0.401 | +0.012 | 3/16 |

按目标帧可见率分档：

| 可见率 | n | full | last | reverse | shuffled |
|---|---|---|---|---|---|
| =0 | 9 | 0.607 | 2.024 | 0.625 | 0.617 |
| (0,20%] | 3 | 0.264 | 0.873 | 0.259 | 0.238 |
| >20% | 4 | **0.151** | 0.404 | 0.220 | 0.199 |

**结论**：
1. 12 帧的主要增益是**额外观测覆盖**（去掉 11 帧后全空档退化 3.3 倍），不是时间演变。
2. **全空档与帧序无关**（0.607 / 0.625 / 0.617），说明云下没观测时，模型没有从过去的
   云外观测推出演变的能力。
3. 只有在目标帧自身观测充分（>20%）时，帧序才起作用：打乱后 0.151→0.220（+46%）。
   即时间结构目前只用于"对齐已有观测"，不用于"填补无观测"。
4. 与方向误差 23.6° 的缺口一致：当前模型是时空邻域聚合器，不是演变外推器。

**口径坑（已修）**：本 ckpt 的 `config['norm_scale']` 是 `None`，脚本一律要回落到
`configs/data/norm.yaml` 的 `scale=3.082`；直接 `or 1.0` 会把所有 °C 指标放大 3 倍
（首轮结果因此全错，排序不受影响）。

## 9. 坑与约束提醒

- 训练前先 `nvidia-smi`；本机多人共用，随时可能被别人占满（今天被 hyt 的 5 个 ComfyUI 占过 4 张卡）。
- 只用 `/home/lz/miniconda3/envs/pytorch/bin/python`；大日志写 `/data1`，不要 `/tmp`。
- `kill` 常被权限分类器拦，必要时请用户在输入框执行 `! kill <pid>`。
- 全场重建 K=8 比 K=2 慢 4 倍，31 个 tile 约 30–40 分钟。
- 评估口径固定：16 case / K=8 / 32 步 / `--reinject` / `split test` / `ratio 0 1`。
