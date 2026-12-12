# 交接：距平先验 + 条件扩散路线（2026-12-11）

新会话先读本文件，再读 `AGENTS.md`、`docs/DESIGN_ANOM_PRIOR_20261211.md`。

## 0. 一句话现状

- **Stage A（整场单帧距平先验）**：本地 500 步跑完，`val_edm` 0.953→0.426；采样显示**大尺度仍塌缩**，需要更长训练，当前只作 Stage B 的初始化权重。
- **最终路线已定为条件扩散（Stage B，23→1）**；DPS 观测约束降为可选对照。
- **A100 服务器已接入**（10.16.46.215，8 卡，torch 2.6.0+cu124）：代码已同步、LLC 缓存通过软链复用旧仓库、远端 `prepare_uncond_llc.py` 已完成；气候态与距平缓存构建在跑。

## 1. 已定的设计决策

| 项 | 值 | 依据 |
|---|---|---|
| 建模对象 | 距平 `A=(SST−C_年)/0.694`，std≈1 | 实测残差 std |
| 气候态 | 年+半年谐波，逐像素最小二乘 | 解释 93% 逐像素方差 |
| 噪声参数 | `sigma_data=1, sigma_max=5, P_mean=−1.2, P_std=1.0` | 距平有界，5σ 足够 |
| doy 通道 | 删除 | 季节已解析扣除；单年数据也不足以学 |
| 主线 | Stage B：23 帧历史 + 目标帧观测 → 目标帧 | 用户决定 |
| Stage A | 只作 Stage B 初始化与塌缩对照 | 同上 |
| 数据 | LLC 一年场（真值）+ JAXA 十年掩码 | 云下永不当标签 |

## 2. 实测数字（LLC，10,310 帧，307,260 海洋像素，2011-09→2012-11）

| 量 | 值 |
|---|---|
| 逐像素总 std | 2.613 °C |
| 减年谐波后残差 std | **0.694 °C**（= 距平归一化分母） |
| 再减日谐波后 | 0.689 °C（日谐波仅贡献 0.005） |
| 年谐波解释方差 | 93% |
| 年 / 半年谐波振幅 | 3.30 / 0.77 °C |
| 日 / 半日谐波振幅 | 0.114 / 0.023 °C（p90 日=0.148） |
| 逐像素日较差 | 均值 0.508，中位 0.460，p10 0.216，p90 0.862 °C |
| Δ1h / Δ3h std | 0.074 / 0.180 °C |
| 距平月 std（归一化后） | 0.47（11 月）→ 1.19（3 月） |

## 3. 已完成

1. **诊断**：`scripts/diag_llc_hourly_climatology.py` → `outputs/reports/20261211_llc_hourly_climatology/`
2. **本地距平缓存**：`cache/llc_anom/`（26 GB），核验 `std(A)=1.0000`、Δ1h=0.106
3. **Stage A 500 步**：`outputs/experiments/20261211_llc_uncond_anom_b2_500`，`val_edm` 0.953→0.826→0.676→0.533→0.426
4. **采样判据**（`scripts/eval_anom_prior.py`，8 场 × 32 步 Heun）：
   - 距平 std 比 **0.70**（生成 0.484 vs 真值 0.709）
   - 频带能量比：>32 px **0.008**、16–32 px 0.030、8–16 px 0.196、4–8 px 0.99
   - 结构函数比 lag1 **6.9×**
   - 结论：只学到高频纹理，大尺度距平能量几乎为零 → 训练不足或采样残留噪声，需先排除后者
5. **服务器接入**：代码 rsync 到 `/mnt/disk_x/lz/SST_Diffusion_Temperol`；数据根目录改为 `SST_DATA_ROOT` 环境变量
6. **复用旧缓存**：远端 `SST_Data/cache/llc` 的 `index.json` sha256 与本地完全一致（`3180430f…`），已软链到新仓库 `cache/llc`
7. **远端 prepare**：`outputs/reports/20261211_llc_anom/data_24x1h/{domain.npz,manifest.json,norm.yaml}` 已生成
8. **脚本修复**：写死路径参数化（`--cache/--domain/--out`、`--src-cache/--dst-cache`）、`prepare --out` 允许覆盖、`target_mask` 可缺失

## 4. 当前状态（交接时）

远端正在跑：
```
diag_llc_hourly_climatology.py --domain .../domain.npz
build_llc_anomaly_cache.py --domain .../domain.npz
```
完成后核对：`std(A)=1.0000`、Δ1h=0.1058、月 std 在 0.47–1.19。

## 5. 待办（按优先级）

1. **核验远端距平缓存**（对照本地三个数字）。
2. **Stage A 续训到 5–10k 步**（远端 8 卡，先 profiling batch 4/8）。判据：
   - `val_edm` 到平台；
   - >32 px 频带比从 0.008 回升（目标 ≥0.5）；
   - 采样 std 比 ≥0.9；
   - 若 64 步 Heun 下高频结构比从 6.9 降下来，说明部分是采样噪声。
3. **Stage B 实现**（骨架先 CPU Check）：
   - 输入 = 目标帧（加噪）+ 目标帧观测与掩码 + 历史 23 帧；历史用**共享 2D 编码器**（/2,/4,/8），/8 层加时序注意力；
   - 历史特征经**零初始化**多尺度残差注入 Stage A 主干；
   - 损失只算目标帧，严格因果（t−23…t−1）；
   - 用 Stage A EMA 权重初始化主干；encoder 侧梯度检查点（`use_reentrant=False`）。
4. **验证协议**：整日/整块留出（弃用月内 8:1:1）；JAXA 夜间配对分布检验；指标分分布、结构函数、量级三类。
5. **JAXA 微调**：观测像素作标签，吸收 +0.63 °C 均值差与平滑度差；云下禁止。

## 6. 服务器与同步

| 项 | 值 |
|---|---|
| 主机 | `lz@10.16.46.215` |
| 仓库 | `/mnt/disk_x/lz/SST_Diffusion_Temperol` |
| 数据根 | `/mnt/disk_x/lz/SST_Data`（**旧项目整仓拷贝**，不是原始数据根） |
| LLC 缓存 | 软链 → `/mnt/disk_x/lz/SST_Data/cache/llc`（与本地同一份） |
| Python | `/home/lz/miniconda3/envs/pytorch/bin/python` |
| GPU | 8 卡（型号待确认）；torch 2.6.0+cu124 |
| 同步 | `bash scripts/sync_to_remote.sh [--data]`，无 `--delete`，单向 |

## 7. 已知坑（本轮踩过）

- `SST_Data` 是旧项目的整个仓库，含 `train.py`/`vendor`/307 GB cache，别当原始数据根。
- `prepare_uncond_llc.py` 只**扫描**缓存，不构建；构建是 `build_cache.py --source llc`。
- 远端没有 `target_mask.npz` 时 `prepare` 曾崩溃 → 已改为可缺失。
- 数据脚本原先写死 `/data1/user/lz/...`，远端全崩 → 已参数化。
- 同步是单向的：远端改代码不会回传，需要时手动 rsync 回或 git。
- `rm -rf` 在同步脚本里会被权限分类器拦截，已改为允许覆盖输出目录。
- 未点明 GPU 不训练；8 卡与他人共用时先 `nvidia-smi`。

## 8. 文件清单

- 设计文档：`docs/DESIGN_ANOM_PRIOR_20261211.md`（给外部评审用）
- 诊断：`scripts/diag_llc_hourly_climatology.py`
- 距平缓存：`scripts/build_llc_anomaly_cache.py`
- 训练：`train_uncond.py` + `configs/model/uncond_edm_anom.yaml`
- 采样判据：`scripts/eval_anom_prior.py`
- 同步：`scripts/sync_to_remote.sh`
- 本地产物：`outputs/experiments/20261211_llc_uncond_anom_b2_500`、`outputs/reports/20261211_llc_hourly_climatology`、`outputs/reports/20261211_llc_uncond_anom_b2_500/eval/sample_stats.json`
