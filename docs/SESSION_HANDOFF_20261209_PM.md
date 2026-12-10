# 会话交接：辅助信息排查 + 全空区诊断 + 地形通道接入

接手先读：本文件 → `AGENTS.md` → `README.md` → `docs/SESSION_HANDOFF_20261209.md`

本文件只记录本轮新增的状态与结论。旧结论以仓库代码和既有报告为准。

## 0. 一句话状态

微波与流场两条「外部信息」路线都已用数字否掉；诊断把问题定位到**全空区（12 帧全无观测）**
和**监督信号过平滑**；地形静态通道已接入并通过全部 Check，
配对消融（控制组 vs 地形组）正在 GPU 0,5,6,7 上跑。**代码未提交 Git。**

## 1. 已完成

### 1.1 提交与清理

- 提交 `3dc175b`：`AGENTS.md`、`plotstyle.py`、`recon_full_llc.py`、`plot_recon.py`、
  `summarize_fulltest.py`、`diag_causal.py`、`plot_mwoi.py`、两份 handoff。
- `plot_recon.py` 删除 patch 版 `--view timeline`（用户只要整场图）；
  同时修掉一个潜伏 bug：`--weights` 的 help 文字里有裸 `%`，argparse 做 `%` 格式化会崩。
- **未完成**：`figures/` 根目录 20 个平铺旧图的 `rm` 被 auto mode 拦截，需用户执行：
  ```
  ! rm -f outputs/reports/figures/timeline_case0_c0.* outputs/reports/figures/timeline_case4_c0.* \
      outputs/reports/figures/timeline_case8_c0.* outputs/reports/figures/timeline_full_case*.png \
      outputs/reports/figures/timeline_full_case*.pdf outputs/reports/figures/timeline_tl_test_c0.*
  ```
  另有 111 个历史平铺文件（含 `.npy`）需要映射表，未动。

### 1.2 RSS MW_OI v5.1：核实 + 全量统计

`scripts/plot_mwoi.py --stats`，结果 `outputs/reports/mwoi_stats/`。

| 源 | 天数 | bias 均值/中位 | RMSE 均值/中位 |
|---|---|---|---|
| vs LLC | 430 | −0.132 / −0.122 | 0.651 / 0.614 |
| vs JAXA | 896 | +0.007 / −0.020 | 0.573 / 0.531 |

**口径更正**：交接文档写的「开阔海域无缺测（OI 已补满）」是错的。实测 `analysed_sst`
只在 `MW_data(64)` 位上有值，**固定 1291/1928 = 67% 海域格，逐日完全相同**——这是微波
足迹几何，不是每日 OI 补满。

三个排除性测试：
- 逐格偏差订正几乎无效：LLC 段 0.614→0.586，JAXA 段 0.531→0.518；
- 平均尺度 0.25→2°：MW 0.613→0.371，模型 0.215→0.130，每个尺度 MW 都输；
- 时标/日平均化：12 UTC 0.630 / 日平均 0.615 / 上午 0.606 / 夜间 0.631 —— 不是主因。

### 1.3 微波天花板诊断 → E7 否决

`scripts/diag_mwoi_ceiling.py`，`outputs/reports/mwoi_ceiling/`。

云洞内、0.25° 块：**MW_OI 0.613，模型 0.215，粗场 0.237**。按离最近观测距离分档，
>150 km 也是 MW 输。事先定的判据（≲0.52）未通过。

**结论**：MW_OI 不能当输入通道，也不能当 DPS / 块一致性的后验约束。观测误差（0.6 °C）
大于先验不确定度（云洞内 0.2 °C），`1/σ²` 加权是净损失。

### 1.4 流场 / 运动补偿诊断 → 否决

`scripts/diag_flow_ceiling.py`，`outputs/reports/flow_ceiling/`。

| 方法 | 洞内 RMSE |
|---|---|
| 静止时间平均 | 0.155 |
| 线性插值 | 0.628 |
| 平流（真运动） | 0.159 |
| 平流（估计运动） | 0.159 |

原因不是估计器坏，而是 **SST 图案基本不平流**：11 小时时距只测到 0.10 px 位移
（若随 0.3 m/s 漂流应为 5.5 px），0→11 小时 |ΔSST| 中位仅 0.123 °C。SST 被地形与热通量
钉在原地。

数据事实：本地 LLC 只有 `theta` 没有 U/V；`/data/ECCO_llc4320/U|V` 是空的测试下载；
真正的流速源在 `/data/global_ocean_surface_velocity`、`/data/copernicus_uv_data`（未用）。

### 1.5 无学习基线 vs 模型（口径纠错）

`scripts/eval_static_baseline.py`，`outputs/reports/static_baseline/`。

**共同子集**（洞内所有方法都有值的像素）中位 RMSE：

| 模型 | 持久性 | 时间平均 | 粗场 c | 线性 |
|---|---|---|---|---|
| **0.104** | 0.139 | 0.160 | 0.200 | 0.709 |

模型站得住（比持久性好约 25%）。

**踩过的坑**：第一次按各方法自身覆盖率比较，得到「时间平均 0.160 完胜模型 0.281」的
错误结论——难 case 上平均法只覆盖洞的 7–39%，等于只挑容易像素算分。**任何基线比较必须
限制到共同子集。**

**12 帧全无观测的像素**（洞的 48–91%）：模型 0.400/0.258/0.214/0.470/0.356/0.251，
粗场 0.391/0.352/0.262/0.488/0.353/0.239 —— 3 胜 1 平 2 负，在噪声量级内，
**没有实质增量**。

### 1.6 全空区误差结构

`scripts/diag_empty_region.py`，`outputs/reports/empty_region/`。

误差 vs 到最近观测的距离（6 case 合并，1,412,318 px）：

| 距离 | 像素 | 模型 | 粗场 | 最优融合 w | 融合后 |
|---|---|---|---|---|---|
| 0–2 km | 387,517 | 0.133 | 0.236 | 1.01 | 0.133 |
| 5–10 | 78,927 | 0.217 | 0.303 | 0.93 | 0.216 |
| 10–20 | 112,396 | 0.270 | 0.330 | 0.87 | 0.269 |
| 20–50 | 201,544 | 0.347 | 0.359 | 0.64 | 0.342 |
| **>50** | **502,050 (36%)** | **0.410** | **0.382** | **0.05** | **0.382** |

- 超 50 km 模型**反而不如粗场**；最优融合权重随距离单调下降。
- oracle 融合总计改善 **4.76%**（0.3052→0.2907），这是上限（权重按真值拟合）。
- 全空区 `|pred−coarse|` 是 `|误差|` 的 0.40–1.00 倍：网络在远处确实改，只是改错方向。

### 1.7 高频 / 粗糙度诊断

`scripts/diag_roughness.py`，`outputs/reports/roughness/`。
指标：结构函数 `sqrt(E[(f(x+L)−f(x))²])`，单位 °C。

**（a）模型只恢复真值 60% 的细尺度能量**（L=1：0.0393 / 0.0655），L=16 时 0.85。

**（b）LLC 真值本身比真实 JAXA 平滑约 3 倍**（L=1：0.0379 vs 0.1150；L=16：0.277 vs 0.528）。
→ **监督信号的瓶颈**：模型不可能学到训练数据里没有的细结构。这解释了为什么 LLC 上指标
好看而整场图发平。

**（c）离散度只有实际误差的 0.30 倍** → 过度自信，直接报后验区间会低估不确定性 3 倍。

**（d）K=1 vs K=8**（case 160）：K=1 的 L=1 为 0.0697（K=8 为 0.0628），更接近真值，
但 RMSE 0.155 vs 0.114。K 平均确实抹掉约 10% 高频，但**不是主因**——难 case 上即便
K=1 仍明显偏平。汇报口径：高频用单样本评估，精度用 K 平均，两者分开报。

### 1.8 地形静态通道（已接入并过 Check）

数据：`scripts/build_static_geo.py` → `cache/static/geo.npz`（depth / dist / slope / ocean）。
源用 CMEMS GLO-MFC 001_030 全球 1/12° 水深——ROMS 的 `h` 只覆盖 104.84–122.74°E /
15.31–28.02°N，北边整个纬度缺失。已用已知地点核对：中央海盆 3505 m、台湾海峡 44 m、
珠江口外 42 m、吕宋海峡 1939 m，行号随纬度递减（行 0 = 北）。

代码改动：
- `training/dataset.py`：新增 `static_geo=False`；三项各自归一化到 [0,1] 并 clip；
  返回 `P (1,3,P,P)`。
- `train.py`：`make_cond` 在有 `P` 时拼到条件通道；`--static-geo` 开关；
  `cond_channels` 自动 +3；热启动按语义对齐拷贝（`[x,C,P,bg]` 的 bg 在最后）。
- `scripts/check_static_geo.py`：C1 形状/取值、C2 初始化恒等、C3 损失/梯度有限。
  **C2 输出最大差 0.00e+00**，可从 45k ckpt 直接热启动。

修掉的三个 bug：
1. 坡度归一化越界（最大 1.14）→ 统一 clip；
2. `vendor` 的 `Conv2d` 是包装类，通道顺序 `[x, C(25), P(3), bg]`，整段拷贝会把 bg 挤到地形位；
3. 热启动最初命中「单帧→12 帧」分支，把已训练的 12 帧权重打乱 → 加形状校验，
   不匹配且无规则时直接报错。

### 1.9 配置不符更正 + 夜间队列（2026-12-08 21:30 起）

**发现**：§2 的 `ft5k_ctrl` / `ft5k_geo` 两支微调**不是** 45k 基线的干净对照。实际 config 与基线
差了 3 项（`--residual` / `--sigma-data 0.22` / `--no-min-vis` 全部漏写），而交接原话是
「同一超参、唯一差别是地形通道」。三个 smoke 目录同样是旧配置，说明地形通道只在
`sigma_data=1.0、residual=false` 下验证过。

| 项 | 45k 基线 | 12-08 21:09 的 ft5k 两支 |
|---|---|---|
| residual | true | false |
| sigma_data | 0.22 | 1.0 |
| min_vis | false | true |
| 等效 batch | 12（6 卡） | 8（4 卡） |

ctrl 与 geo 之间仍配对，但**不能和 45k 基线比较**，且用 `sigma_data=1.0` 的预条件去热启动
一个 `sigma_data=0.22` 的残差模型本身就有破坏性。这两支的 ckpt 保留、标记为无效对照。

**夜间队列** `scripts/overnight_20261209.sh`（PID 见 `outputs/reports/overnight_20261209.log`）：

0. 等旧链自然退出 → 冒烟 200 步（residual + static-geo 热启动，失败即终止队列）
1. 干净 5k 对照 `ft5k_ctrl_b1` / `ft5k_geo_b1`（基线全部原参数，只差 `--static-geo`）
2. 两臂各跑 6 case 整场推理 K=8 + `diag_roughness` / `diag_empty_region` / `eval_static_baseline`
3. 地形全量训练 `full45k_geo_b1`（45k 从头，同基线超参，`--keep-every 5000`）
4. 梯度匹配损失 5k ×2：`ft5k_gw01_b1` / `ft5k_gw05_b1`（`--grad-weight 0.1/0.5`）
5. 新 ckpt 单 case 快评（case 160，K=4）

**代码改动**：`training/cond_edm.py::edm_loss` 新增 `grad_weight`（默认 0，逐位等于旧行为）：
对去噪估计 `D` 与真值做 lag∈{1,2} 的有限差分梯度匹配，复用同一 `weight` 与 `region`。
`train.py` 新增 `--grad-weight`，写入 config，主损失与联合单帧分支都传参。
数值检查：`grad_weight=0` 逐位一致；`>0` 损失有限；完全平的预测得到正的梯度项。

**诊断脚本**：`diag_empty_region.py`、`eval_static_baseline.py` 新增 `--dir/--out`，
`diag_roughness.py` 原本就有 `--dir/--tag`，用于 ctrl/geo 分开落盘。

## 2. 正在跑

`ft5k_ctrl` 与 `ft5k_geo`：各 5000 步，同一 45k ckpt 热启动、同一超参
（batch 2、lr 1.22e-4、P_mean −0.6、bf16、EMA halflife 10），唯一差别是地形通道。
日志 `outputs/reports/ft5k_{ctrl,geo}.log`。

跑完后在同一 6 个 case 上比三组：
- `empty12` 子集 RMSE（尤其 >50 km 档）
- 结构函数 L=1..16
- 梯度方向误差（基线 23.6°）

## 3. 待办（按优先级）

1. **消融出数后判断**：地形若只压方向误差、RMSE 变化不大，属于符合预期的结果
   （地形不提供温度量级，只提供结构）。
2. **改 AGENTS.md §1.5**：用户已决定做 JAXA 监督微调。建议措辞改为「不做云下自监督
   伪标签」，明确放开「用真实观测像素当标签」的监督微调。
3. **决定主指标**：训练目标是 MSE、评价是 RMSE，但研究问题是高频结构——两者冲突
   （RMSE 的最优解必然平滑）。必须定下「高频用结构函数/谱，精度用 RMSE」的双轨口径，
   否则微调后 RMSE 一涨会被误判为失败。
4. **目标函数**：若要真提升高频，需要显式细尺度项（梯度/结构张量或频域加权）。
   这是目前最根本、也最未解决的一条。
5. **观测支撑门控**：把「到最近观测的距离」作为门控（后处理先用，再考虑学进模型）。
   上限 4.76%。
6. **提交本轮代码**：`build_static_geo.py`、`check_static_geo.py`、`diag_*` 系列、
   `eval_static_baseline.py`、`dataset.py`/`train.py` 改动、`outputs/reports/*`。
7. 不确定度校准：离散度低估 3 倍，若要用后验区间必须先校准。
8. FY-3D MWRI 最小验证：优先级下调（同为 0.25° 级、单轨覆盖更差）。
9. 清图（见 §1.1）。

## 4. 复现命令

```bash
PY=/home/lz/miniconda3/envs/pytorch/bin/python
cd /data1/user/lz/SST_Diffusion_Temperol

$PY scripts/build_static_geo.py              # 地形静态场
$PY scripts/check_static_geo.py              # 通道接入 Check
$PY scripts/diag_mwoi_ceiling.py             # 微波天花板
$PY scripts/diag_flow_ceiling.py --n 8       # 流场/平流天花板
$PY scripts/eval_static_baseline.py          # 无学习基线配对
$PY scripts/diag_empty_region.py             # 误差-距离结构
$PY scripts/diag_roughness.py                # 高频/粗糙度
$PY scripts/plot_mwoi.py --fields --stats    # MW_OI 全量统计

# 地形消融（已跑）
CUDA_VISIBLE_DEVICES=0,5,6,7 $PY -m torch.distributed.run --nproc_per_node=4 --standalone train.py \
  --stage llc --frames 12 --fusion --target last --center global --static-geo \
  --init-from outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6/ckpt_last.pt \
  --batch 2 --accum 1 --lr 0.000122 --p-mean -0.6 --bf16 --ema-halflife 10 --joint-ratio 0.2 \
  --steps 5000 --tag ft5k_geo
```

## 5. 坑与约束提醒

- 只看整体 RMSE 会被「有观测区已经很好」稀释；**必须单列 `empty12` 与 >50 km 档**。
- 任何基线比较限制在共同子集，否则覆盖率差异会造出假结论（本轮踩过）。
- 整场缩略图看不出高频，判断平滑要靠结构函数或局部放大。
- LLC 真值本身比真实海温平滑 3 倍，不要拿它当高频能力的参照。
- `rm` 常被 auto mode 拦，必要时请用户在输入框执行 `! rm ...`。

### 1.10 v1 队列的失误与 v2（2026-12-09 05:00）

12-08 夜间 v1 队列（`scripts/overnight_20261209.sh`）**全部结果作废**。原因：重发命令只补了
`--residual/--sigma-data/--no-min-vis`，仍漏了
`SST_SHARE_FEATURES=1` 与 `--ratio-min 0 --ratio-max 1`。基线 `share_features=True`
会挂 `context_projection`（全局 U-Net 特征注入，权重 absmax 0.267），v1 训练出的 ckpt
完全不含该模块，等于把基线模型的全局注入通路拆掉后再训。

可复核的证据：case 40 洞内 RMSE 基线 0.386 → `ctrl_b1` 1.280，粗场 0.379 → 0.572；
而训练损失照常从 0.19 降到 0.056，只有评估能发现。`ft5k_ctrl_b1` 的 state_dict 里
`context_projection.*` 键为空。

v1 的 5k 两对、`full45k_geo_b1`、`ft5k_gw01_b1/ft5k_gw05_b1` 一律标记无效，ckpt 保留不删。

v2 队列 `scripts/overnight_v2_20261209.sh`：按基线 `config.yaml` 逐项对齐
（含 `SST_SHARE_FEATURES=1`、`--ratio-min 0 --ratio-max 1`），冒烟 200 步通过后依次跑
`ft5k_ctrl_v2` / `ft5k_geo_v2` → 两臂 6 case K=8 评估 + 三套诊断 →
`full45k_geo_v2`（45k 从头）→ `ft5k_gw01_v2` / `ft5k_gw05_v2`。
与基线唯一已知差异：4 卡（等效 batch 8）vs 基线 6 卡（12）。

**改动记录**：`recon_full_llc.py` 改为按首层卷积通道数（27/30）自动识别地形通道，
并把 `ds.geo` 拼进条件（此前不支持 30 通道 ckpt，导致 geo 臂整场推理直接崩）；
`train.py` 的 config 现在记录 `static_geo`。

## 6. 状态更新（2026-12-09 06:50 UTC）

- v2 队列进行中（PID 752190，GPU 0,5,6,7）：冒烟通过；`ft5k_ctrl_v2` 已结束（5000/5000，exit 0，
  loss ≈0.077）；`ft5k_geo_v2` 在 3820/5000，约 10 分钟后结束；之后自动：两臂 6 case K=8 评估 +
  三套诊断 → `full45k_geo_v2`（45k，约 6.5 小时）→ `ft5k_gw01_v2/gw05_v2`。
- **尚无 v2 评估数字**，ctrl/geo 谁更好未知；训练损失不能当结论依据。
- 本轮代码（`train.py`、`cond_edm.py`、`dataset.py`、`recon_full_llc.py`、`plot_mwoi.py`、
  `build_static_geo.py`、`check_static_geo.py`、`diag_*`、`eval_static_baseline.py`、overnight 脚本）**仍未提交**。
- `AGENTS.md` 已同步：新增「当前进展」节，§1.5 放开真实观测像素的 JAXA 监督微调（待办 2 完成）。
- 下一步：① 等 `empty_region_{ctrl,geo}_v2` 出数，按 empty12 / >50 km / 结构函数 / 梯度方向误差三组配对
  （基线 / ctrl / geo）；② 定双轨主指标；③ 提交代码；④ 清 `figures/` 根目录旧图（需用户 `! rm`）。
