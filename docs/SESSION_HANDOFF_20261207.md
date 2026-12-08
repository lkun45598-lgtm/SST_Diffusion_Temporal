# 会话交接 2026-12-07：残差扩散 baseline 化

接手前先读：本文件 → `AGENTS.md` → `docs/design_information_horizon.md` → `README.md`。
本文件只记录**本次会话新增的状态**，旧结论以仓库里的代码和报告为准。

## 0. 一句话状态

正在从头联合训练 6 个残差/对照臂（10000 步选参），跑完由流水线自动推理、选优、启动
45000 步完整训练。**不要手动启动或杀掉新任务，先看第 1 节的进程状态。**

## 1. 正在运行的东西（2026-12-07 18:00 起）

| 项 | 内容 |
|---|---|
| 流水线进程 | `bash outputs/reports/20261207_b1_joint/run_pipeline.sh`（PID 记录见下方命令） |
| 阶段 | 1/4 等训练（六臂在 800–900/10000 步，约 1.2–1.5 s/step） |
| GPU | 1,2,3,4,5,7 各一个训练进程；0 和 6 被别人占用 |
| 日志 | `outputs/reports/20261207_b1_joint/pipeline.log`、`logs/<tag>_gpu<N>.log` |

```bash
ps -eo pid,etime,cmd | grep -E "run_pipeline|train.py --stage" | grep -v grep
tail -3 outputs/reports/20261207_b1_joint/pipeline.log
for f in outputs/reports/20261207_b1_joint/logs/*.log; do echo "$f: $(tail -1 $f)"; done
```

流水线四个阶段：
1. 等 `run.log` 出现 `ALL_DONE`；
2. 六臂并行推理（16 个固定 case、K=8、32 步、`--reinject`）；
3. `select_winner.py` 按**事先固定**的准则选优 → 写 `winner.json`；
4. 选中臂用 6 卡 DDP 跑 45000 步（有效 batch 12、lr 1.22e-4）。

失败情形：某卡被抢占导致阶段 2 少结果时，`select_winner.py` 会报错退出而不是硬选。
此时手动补齐该臂推理，再单独跑阶段 3、4（命令见第 8 节）。

## 2. 本次会话做了什么

### 2.1 同步远端
- GitHub `origin/main` 快进合并（提交 `33f54d5`），本地新增 `recon_full_llc.py`、
  `requirements.txt`、`share_features` 等。`AGENTS.md` 手工合并：保留远端"当前版本入口"
  一节，同时补回 12-06 定的单阶段方案、Cross-Attention 放开、T1–T8 顺序。
- 远端 `outputs/` 用 rsync 拉回本地（72 GiB，exit 0）。远端仍有 `full_test_20261207`
  队列在跑，那批结果**未**拉回。用户已说明：**以后只在本机 4090 跑实验**。

### 2.2 第一步诊断：持续缺测与历史观测有效性
脚本 `scripts/diag_persistence.py`（纯 CPU），结果 `outputs/reports/20261207_diag_persistence/`。

真实 JAXA（24 段 × 7 天，671 个目标时刻，平均可见率 29.2%）：

| 缺测像素过去 N 小时内有观测 | 11 h | 23 h | 41 h | 71 h |
|---|---|---|---|---|
| 比例 | 39.3% | 54.6% | 67.3% | 80.2% |

距上次观测时长分位：25% 5 h，50% 19 h，75% 57 h，90% 147 h。
256 patch：12 h 全空占 1.07%；扩到 24/42/72 h 平均覆盖 2.2% / 22.5% / 70.7%。

LLC 去相关（60 个参考时刻，大尺度 = 高斯 σ=10 px≈20 km，细尺度 = 残差，去均值空间相关）：

| 区域 / 尺度 | 6 h | 24 h | 42 h | 72 h |
|---|---|---|---|---|
| 大尺度（三区） | ≥0.994 | ≥0.988 | ≥0.974 | ≥0.963 |
| 开阔海 细尺度 | 0.772 | 0.617 | 0.437 | 0.354 |
| 锋面 细尺度 | 0.704 | 0.625 | 0.435 | 0.399 |
| 沿岸 细尺度 | 0.964 | 0.963 | 0.924 | 0.908 |

结论：长窗口的老观测只够支撑大尺度；细尺度可用窗口约 6 h；沿岸异常稳定，原因未查清。

### 2.3 设计文档
`docs/design_information_horizon.md`：多尺度信息寿命框架、5 条可证伪预测（P1–P5）、
实验表 E0–E6、评价补丁、反证条件。**尚未加入 E7（条件消融）与 4 倍粗场细节。**

### 2.4 B0：评估加固
16 个固定 test case（8 整窗全空 + 8 有观测），K=1 与 K=8 配对，结果
`outputs/reports/20261207_b0_eval/`。按**目标帧可见率**分组比"整窗是否全空"更有分辨力：

| 目标帧可见率 | n | 粗场 | 45k K=1 | 45k K=8 |
|---|---|---|---|---|
| = 0 | 9 | 0.542 | 0.784 | 0.699 |
| (0, 5%] | 3 | 0.252 | 0.514 | 0.381 |
| > 20% | 4 | 0.256 | 0.228 | 0.169 |

结论：K=8 均值处处优于单次；有观测时扩散反超粗场；无观测时仍有 0.157 的系统偏差。

### 2.5 残差参数化（本会话核心代码改动）

| 文件 | 改动 |
|---|---|
| `training/cond_edm.py` | 新增 `residual_base()`；`forward` 中 `detach_base` 时背景通道 detach；`heun_sample(..., reinject_base=None)` 支持残差下的观测回填 |
| `train.py` | 新增 `--residual`（联合从头训练，粗场靠辅助 loss 学，c 对扩散 detach）与 `--residual-frozen-base`（冻结 `--init-from` 的粗场，热启动用）；`attach_coarse` 在 `init_from` 之后执行，故补载 `coarse_net.*` 与 `context_projection.*` |
| `scripts/evaluate.py` | 读取 cfg 的 `residual`；采样前算 `base`，传给 `reinject_base`，输出后加回 |
| `scripts/check_residual.py` | 9 项 Check：形状、detach、c 与真值无关、损失/梯度有限、冻结无梯度、联合模式梯度方向 |

Check 全部通过（`python scripts/check_residual.py`）。实测残差标准差 **0.21–0.22**（归一化单位，
L 区），因此 `sigma_data` 必须从 1.0 改为 0.22。

### 2.6 修掉的 bug（重要，别重复踩）

1. **`--reinject` 量纲错误**：残差模式下状态是 `r`，观测却按绝对温度回填，导致有观测块
   RMSE 从 0.05 涨到 0.8。已加 `reinject_base`。
2. **`init_from` 早于 `attach_coarse`**：45k 的 `coarse_net.*` 权重没被加载，粗场是随机的。
   已在 residual 分支补载。
3. **第一轮 1000 步扫描配置与 baseline 不一致**：`min_vis`（误开）、`ratio`（0.1–0.8）、
   `share_features`（未开）。该轮结果**作废**，不要引用。
4. **`select_winner.py` 路径拼接错误**（`OUT.parent`），自测发现已修。

## 3. 已有的数字（可用于对比，但注意口径）

- 45k 绝对场 baseline：全空 0.699 / 有观测 0.376（K=2、24 case，旧口径）；
  16 case K=8 见 2.4。
- 热启动 1000 步残差（配置已修正、reinject bug 已修）：

| 目标帧可见率 | 粗场 | 45k K=8 | 残差六档范围 | 最好 |
|---|---|---|---|---|
| = 0 | 0.542 | 0.699 | 0.506–0.544 | 0.506（P_mean −1.5） |
| ≤ 5% | 0.252 | 0.381 | 0.340–0.466 | 0.340（−0.6/−0.9） |
| > 20% | 0.256 | 0.169 | 0.169–0.187 | 0.169（−0.6） |

**这组数是热启动，不能作为"残差更好"的证据**，只说明方向和量级。

- 粗格表示误差下限（40 帧 LLC，真值块平均再插回）：

| 下采样 | 全区 | 开阔海 | 锋面 | 沿岸 |
|---|---|---|---|---|
| 8 倍（88×120） | 0.133 | 0.086 | 0.240 | 0.231 |
| 4 倍（176×240） | 0.079 | 0.049 | 0.141 | 0.142 |

## 4. 结论性判断（有数字支撑的部分）

1. 历史窗口拉长主要增加"老观测"覆盖，细尺度已过期；细尺度有效窗口约 6 h。
2. 扩散在有 ≥20% 新鲜观测时优于粗场；全空块上是系统偏差，不是采样方差。
3. 8 倍粗场的分辨率只贡献全空块约 7% 的误差平方，换 4 倍预计收益很小；
   4 倍要有意义必须**加一级下采样**保持瓶颈 11×15，否则感受野缩小。

## 5. 待办

按优先级：

1. **等流水线**（第 1 节）。完成后核对 `winner.json` 与完整训练日志。
2. **完整训练的评估**：同一套 16 case、K=8、按可见率分档，与 45k baseline 和粗场配对。
   如果残差模型在全空组不超过粗场，需要回头检查 `sigma_data`、`aux_weight` 与粗场质量。
3. **E1 时序对照**：8 帧 × 间隔 {1,3,6} h；推理时去掉历史帧、打乱帧序（诊断"用覆盖还是用演变"）。
4. **E3 粗场分辨率**：4 倍 + 增加一级下采样，其余不变。
5. **E7 条件消融**（用户提出，尚未写入设计文档）：气候态 → 前一天 L4 → 微波，逐个加入。
   本机**没有**可读的微波 SST；`Jaxa_Vaild/fy3e_sst` 权限 `drwx------ hjc`，需对方授权。
   `ostia_cut` 只覆盖珠江口小块（20.9–23.1°N，112.3–115.7°E），不能当全区域 L4。
6. **DPS**：与残差兼容，但 ζ 必须在残差尺度重标定；若微波只走 DPS 不进粗场，注意
   残差对大尺度修正的表达能力有限。
7. **评价补丁 E0/E6**：信息范围相近的整场时空基线；连续时段留出；真实 JAXA 留出检验。
8. **设计文档补充**：E7、4 倍细节、两层时间窗口（局部 12 h 逐小时 + 粗场 42–72 h 稀疏）。

## 6. 尚未提交的改动

`git status`：`AGENTS.md`、`train.py`、`training/cond_edm.py`、`scripts/evaluate.py` 已修改；
新增 `docs/design_information_horizon.md`、`scripts/check_residual.py`、`scripts/diag_persistence.py`。
`outputs/` 下的报告与脚本按约定不进 Git。

## 7. 坑与约束提醒

- 训练前先 `nvidia-smi`；本机多人共用，0 和 6 号常被占满。
- 只用 `/home/lz/miniconda3/envs/pytorch/bin/python`。
- 输出重定向到 `/data1`，不要写 `/tmp`。
- 有效 batch 要固定为 8（选参）或 12（6 卡 DDP），改动会破坏与 baseline 的对比。
- 评估口径固定：16 个 case、K=8、32 步、`--reinject`、`split test`、`--no-min-vis`、
  `ratio 0 1`；`SST_EVAL_IDS` 指定 case 列表。
- 残差的 `sigma_data` 必须与目标尺度匹配；换目标（整场→残差）就要重扫 P_mean。

## 8. 命令速查

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python

# 残差 Check（CPU）
$PY scripts/check_residual.py

# 单卡从头联合训练（残差，示例）
SST_SHARE_FEATURES=1 CUDA_VISIBLE_DEVICES=1 $PY train.py --stage llc --frames 12 --fusion \
  --target last --center global --no-min-vis --ratio-min 0 --ratio-max 1 --bf16 \
  --residual --sigma-data 0.22 --p-mean -1.2 --p-std 1.2 \
  --batch 2 --accum 4 --steps 10000 --save-every 2000 --tag <tag>

# 固定 16 case 评估（K=8）
SST_EVAL_IDS=outputs/reports/20261207_b1_joint/ids16.json CUDA_VISIBLE_DEVICES=N $PY \
  scripts/evaluate.py --ckpt <ckpt> --mode sample --frames 12 --steps 32 --k 8 --kbatch 2 \
  --reinject --baseline linear --split test --tag <tag>    # ids 文件用展平的 16 个 id 列表

# 选优（需要 outputs/reports/eval/b1j_*_k8.json）
$PY outputs/reports/20261207_b1_joint/select_winner.py

# 汇总持久性诊断
$PY scripts/diag_persistence.py --out outputs/reports/<tag>
```
