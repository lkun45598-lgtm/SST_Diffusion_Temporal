# 会话交接（2026-12-05 更新）

新对话从这里开始。顺序：本文件 §0 → `AGENTS.md` → `docs/implementation_plan.md` → `docs/edm_reuse.md`。
§1 以后是 12-04 的记录，保留作背景；与本轮冲突处以 §0 为准。

---

## 0. 2026-12-05 更新（最新）

### 0.1 一句话

Stage 1 参数已定稿、GPU 冒烟通过、代码已瘦身；**20000 步正式训练尚未启动**。
三源缓存 307 GB 正传到 A100，上次静默中断，已重启，进度约 35%。

### 0.2 本轮改了什么

1. **`sigma_data` 0.81 → 1.0**（`configs/model/baseline.yaml`）。`norm.yaml` 的 scale 就是
   MUR 海域全局 std，归一化后按构造为 1.0（抽样实测 0.987）；0.81 对不上任何可复现量。
   依据与复算过程见 `outputs/reports/stage1_params.md`。σ_min/max、P_mean/P_std、lr
   保留 EDM 原值并写入理由（P 不平移是有意偏置，不是遗留默认值）。
2. **冒烟训练**：GPU 4，patch 256，`batch 3 × accum 5`，300 步，loss 0.86→0.068（12.6×），
   峰值 15.3 GiB，EMA/checkpoint 正常。**batch 4 OOM** 是因为该卡有他人 4 GiB 常驻进程。
   日志 `outputs/reports/stage1_smoke_gpu4.log`；实验目录已按要求删除。
3. **删除过度设计**：
   - 脚本：`smoke_train.py`（被 `train.py --steps` 取代）、`check_grid_alignment.py`（一次性插图）、
     `check_data.py`（结论已进 `data_protocol.md`）、`check_environment.py`
   - 死配置 `configs/model/tiny_debug.yaml`
   - 过程稿 `SESSION_HANDOFF_20261204.md`、`_b.md`
   - 6 个实验目录（5 个 cpudebug + 冒烟），回收约 1 GB
   - 代码：`TemporalContext.on`（死开关）、`CondEDMPrecond.model_type`、
     死函数 `condition_channels()`、`SSTDataset` 4 个从未传入的参数
4. **STeP 许可限制删除**（用户 2026-12-05 决定）：`AGENTS.md` §3、`README.md`、
   `check_environment.py`、本文件 §7 四处。现为"可直接参考、复用代码"。
5. **修正过时注释**：`grids.py` / `sstdata.py` 还写着旧的 896×636、104.84–122.74°E，
   实际是 951×701、104–123°E。
6. **MUR 抽点混叠量化**（2018-01-15，两块 512×512 全海洋）：
   混叠 rms 0.073 / 0.114 °C = 局部 std 的 **7.1% / 7.7%**；低通后仍保留 99.7% 方差；
   **2×2 块平均与直接抽点只差 0.020 °C（相关 0.9998）**。结论：保持抽点，无需改。
   注意这是冬季单日样本，Step 4 应换季节复测。
7. **发现 JAXA 归一化统计偏差 10%**：`norm.yaml` 的 JAXA 数字是缓存未建完时算的，
   全量实测 std 3.47 / 均值 27.35（旧值 3.168 / 27.05）。mu/scale 三阶段共用，暂不改，
   **Stage 3 前必须复核**。
8. 三源 quicklook 已重新生成：`outputs/reports/alignment/quicklook.png`。

### 0.3 现在就能跑的命令

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

# Stage 1 正式训练（先 nvidia-smi，先由用户点明 GPU）
CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY train.py --stage mur --patch 256 --batch 3 --accum 5 --steps 20000 --tag baseline

# 冒烟
$PY train.py --stage mur --patch 256 --batch 3 --accum 5 --steps 300 --tag smoke
```

### 0.4 待办（按优先级）

1. **Stage 1 正式训练**（20000 步，约 10.5 h @1.9 s/步）。
2. **写验证/评估脚本**（目前完全缺失）：固定验证集、RMSE / MAE / PSD、按 σ 分层。
   没有它，训练完无法判断好坏，Step 4 也无从下手。
3. **Step 4 频率诊断**：固定样本 + 真实形态云洞，按 σ 分层统计低/中/高频、LH/HL/HH、
   PSD、梯度幅值与方向误差。**没有这一步不能下任何频率结论。**
4. **JAXA 复核**：`check_cloudmask.py`（现有报告早于 JAXA 建完）+ 重算 JAXA 归一化统计。
5. **Step 5 频率模块 A/B/C**，逐个加、逐个 Check。
6. **Stage 2/3 真实数据验证**：`train.py` 支持 `--temporal / --init-from / --joint-ratio /
   --freeze-spatial-steps`，但 11 帧折进 batch 后显存未测（256 patch 肯定要降）。
7. **A100 环境核实**：torch/CUDA、`LD_LIBRARY_PATH`，重跑 `check_baseline.py`。

### 0.5 已知坑与注意事项

- **传输日志位置变了**：本轮 rsync 由后台任务启动，输出在任务日志里，不再写
  `outputs/reports/transfer.log`。查进度用 `ssh lz@10.16.46.215 'du -sh /mnt/disk_x/lz/SST_Data/'`。
  上次静默中断（无进程、日志 40 分钟不更新），本轮加了 `--timeout=120`。
- **`check_baseline.py` 的过拟合判据不稳**：用末步单点 loss（每步随机抽 σ），
  100 步会假报 FAIL，默认 200 步通过。要稳定应改成末 3 点均值（未改）。
- **JAXA 无法算 PSD**：`check_alignment.py` 的 160×160 窗口内没有完整无云块，自动跳过，正常。
- **GPU 4 / 6 当前空闲**，但 GPU 4 曾有人 4 GiB 常驻，起训练前务必 `nvidia-smi` 复核。

---

## 1. 一句话现状

目标网格、三源缓存（MUR/LLC/JAXA，全部通过回读校验）、Step 2 Dataset、Step 3 条件 EDM
Baseline、Step 6 Temporal Adapter 的代码都已写完并通过 Check。**Stage 1 参数已定稿
（sigma_data 0.81→1.0，见 §4.6），GPU 4 上 300 步冒烟训练已通过，20000 步正式训练尚未启动。**
307 GB 数据正往 A100 传（约 7 MB/s，进度以 `outputs/reports/transfer.log` 为准，不在此写死）。

## 2. 立即要做的事

```bash
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH

# 1) 传输进度（rsync 支持 --partial 续传，不会重头来）
tail -c 300 outputs/reports/transfer.log | tr '\r' '\n' | tail -2

# 2) 云洞分布复测（JAXA 回读校验已通过，只剩这一项；现有报告生成于 JAXA 建完之前）
$PY scripts/check_cloudmask.py

# 3) Stage 1 正式训练：先 nvidia-smi 选空闲卡并由用户点明 GPU。
#    GPU 4 上有他人 ~4 GiB 常驻进程，batch 4 会 OOM，实测可用 batch 3 × accum 5（峰值 15.3 GiB，≈1.9 s/步，
#    20000 步约 10.5 小时）。建议带 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。
CUDA_VISIBLE_DEVICES=4 $PY train.py --stage mur --patch 256 --batch 3 --accum 5 --steps 20000 --tag baseline
```

## 3. 已定的技术决策（改动需要理由）

| 项 | 决定 |
|---|---|
| 目标网格 | 104–123°E、15–29°N、0.02°、**951×701**、第 0 行在北；整数边界精确落在 JAXA 0.02° 与 MUR 0.01° 格点上，零坐标平移 |
| 三阶段 | Stage 1 MUR 单帧 → Stage 2 LLC 11 帧 → Stage 3 JAXA 11 帧 |
| JAXA 源 | `jaxa_raw_data_L2/` 的 **L3C** 全球盘（不是只覆盖 111–118°E 的提取版）；`quality_level >= 4` 才算有效观测 |
| LLC 源 | `global_top/` 全球 13 面 1/48°，NSCS 框全在 **face 5**；唯一需要双线性重采样的源 |
| 海洋掩码 | 三阶段统一用 **联合掩码**（`cache/target_mask.npz` 的 `ocean`，309,996 点）；已在 `training/dataset.py` 落地。代价：丢弃 MUR 独有岸带像素约 9,339 个（~3%） |
| 条件通道 | `y·V`、`V`、`E` 三通道，只拼输入，**不进 EDM 预条件** |
| 归一化 | mu=26.565 / scale=3.325，三阶段共用（`configs/data/norm.yaml`） |
| 人工云洞 | 形状一比一取自真实 JAXA 缺失掩码，按缺失率 10–80% 换帧重抽 |
| 时序模块 | 零初始化 Temporal Adapter，T=1 自动恒等；图像-视频联合微调 `joint_ratio≈0.2` |
| EDM | `vendor/edm`（NVlabs/edm，commit `008a4e5`），**CC BY-NC-SA 4.0（非商业）**；公式不改，改动只在 `training/` |

## 4. 本轮完成的工作

### 4.1 三源缓存（全部完成、通过回读校验）

| 源 | 帧数 | 时间范围 | 占用 | 校验 |
|---|---|---|---|---|
| MUR | 8948 | 2002-06-01 → 2026-11-29 逐日 | 23 GB | 通过 |
| LLC | 10310 | 2011-09-13 → 2012-11-15 逐小时 | 26 GB | 通过 |
| JAXA | 83441 | 2015-07-07 → 2025-03-30 逐小时 | 260 GB | 通过 |

格式：`cache/<source>/{sst.dat, ql.dat(仅jaxa), stats.dat, done.npy, index.json}`。
**改网格后重建必须带 `--reset`**：`done.npy` 只按帧数校验，不会自动作废旧标记。

JAXA 有 0.25% 有效像元落在联合掩码外（卫星近岸像元与 MUR/LLC 岸线定义不同），取用时裁掉。

### 4.2 代码

```
training/grids.py        目标网格、三源索引映射、LLC 双线性权重
training/sstdata.py      四个读取器 + llc_wet_subset
training/cloudmask.py    RealCloudBank：真实 JAXA 缺失掩码库
training/dataset.py      SSTDataset：单帧/多帧 patch，E/V/L 语义，JAXA 无泄漏断言
training/cond_edm.py     CondEDMPrecond + edm_loss + heun_sample（EDM 公式未改）
training/temporal.py     TemporalAdapter + attach_temporal（零初始化，forward hook）
training/plotstyle.py    场图样式
train.py                 三阶段入口：联合微调、梯度累积、EMA、断点续训
scripts/                 build_cache / check_cache / check_dataset / check_cloudmask /
                         check_baseline / check_temporal / check_alignment /
                         build_target_mask / compute_norm_stats / run_cache_build.sh
configs/data/norm.yaml, configs/model/baseline.yaml
```

### 4.3 Check 结果（详见 `outputs/reports/*.md`）

- **Dataset**：三源单帧 + LLC 11 帧通过；不变式（有限/二值/V∩L=∅/V,L⊆E/y=x·V/L,V⊆真实观测）
  40 样本全过；JAXA 遮挡率 L/E 平均 0.27（0.05–0.55）。
- **Baseline**（σd=1.0 下重跑）：σ→0 时 D→x（2.0e-9）、条件不进预条件（3.2e-9）、σ≫σd 线性响应 0、
  掩码全 0 时损失严格为 0；小样本过拟合 150 步 loss 0.896→0.090。
- **Temporal**：初始化恒等（Δ=0）、T=1 恒等、ON 时扰动一帧影响同视频其它帧（3.44e-01）、
  跨视频不串（0）、梯度有限、零初始化输出层有非零梯度。

### 4.4 GPU 冒烟（本机 4090 24 GB，GPU 5）

| 配置 | 峰值显存 | 每步 |
|---|---|---|
| batch 4 × patch 256 | 19.6 GiB | 530 ms |
| batch 16 × patch 128 | 20.2 GiB | 544 ms |
| batch 8/16 × patch 256 | OOM | — |

GPU 5 空卡下建议 patch 256 + batch 4 + 梯度累积；GPU 4 有他人进程时用 batch 3 × accum 5（见 §4.6）。

### 4.5 目录与文档

- `third_party/` 改名 **`vendor/`**，引用已同步；`vendor/STeP/` 已克隆并 gitignore。
- `AGENTS.md` / `README.md` / `docs/implementation_plan.md`：Stage 1 由 NSCS ROMS 改为 **MUR**，
  Stage 3 由单帧改为 **11 帧**。

### 4.6 Stage 1 参数定稿与冒烟训练（详见 `outputs/reports/stage1_params.md`）

- **`sigma_data` 0.81 → 1.0**：`norm.yaml` 的 scale 本身就是 MUR 海域全局 std，归一化后按构造为 1.0，
  抽样实测 0.987；0.81 对不上任何可复现的量（全张量填零 0.64、patch 局部 0.31–0.42）。
  `baseline.yaml` 已改，并补 `batch_size: 4`、`accum: 4`。
- σ_min/σ_max（0.002/80）、P_mean/P_std（−1.2/1.2）、lr（1e-4）保持 EDM 原值，依据写在
  `stage1_params.md`；P 不随 σd 平移是有意偏置（中低噪声段占比更高），不是遗留默认值。
- **冒烟训练**（GPU 4，patch 256，batch 3×accum 5，300 步）：loss 0.86→0.068（12.6×），无 NaN，
  峰值 15.3 GiB，EMA/checkpoint/summary 正常。日志 `outputs/reports/stage1_smoke_gpu4.log`，
  实验目录和 checkpoint 已按要求清理。
- **顺带发现**：`norm.yaml` 的 JAXA 统计是在缓存未建完时算的，全量实测 std 3.47（旧值 3.168，差 10%）、
  均值 27.35（旧 27.05）。mu/scale 三阶段共用，暂不改；Stage 3 前须复核并在报告里注明。

## 5. 环境

- 训练解释器 `/home/lz/miniconda3/envs/pytorch/bin/python`（需 `LD_LIBRARY_PATH=/home/lz/miniconda3/lib`）。
- 本机 8×RTX 4090 24 GB，多人共用，**未点明 GPU 不训练**，先 `nvidia-smi`。
- A100 远端 `10.16.46.215:/mnt/disk_x/lz/SST_Data/`，数据在传。

## 6. 待办（按优先级）

1. **云洞分布复测**：`check_cloudmask.py`（JAXA 回读校验已通过，见 `cache_check.md`）。
   同时复核 JAXA 归一化统计（§4.6 末条）。
2. ~~Stage 1 参数定稿~~ 已完成（§4.6）。`attn_resolutions=[32]`、`dropout=0.10` 沿用 EDM 设置，
   未单独调；正式训练前 500 步观察 loss 平滑度，抖动则 lr 降一档并记录。
3. **Stage 1 正式训练**（MUR 单帧，20000 步，需用户点明 GPU）。
4. **Step 4 频率诊断**（研究核心，未做）：固定验证样本 + 真实形态云洞，按 σ 分层统计
   低/中/高频、LH/HL/HH 子带、PSD、梯度幅值与方向误差。**没有这一步不能下频率结论。**
5. **Step 5 频率模块 A/B/C**：逐模块实现 + Check，不要同时开工。
6. **Stage 2/3 在真实数据上验证**：`train.py` 已支持 `--temporal / --init-from / --joint-ratio /
   --freeze-spatial-steps`，但只过了冒烟测试。
7. **A100 环境核实**：torch/CUDA 版本、`LD_LIBRARY_PATH`，重跑 `check_baseline.py` 复验。

## 7. ~~需要用户本人确认的一件事（STeP 许可）~~ —— 已解决（2026-12-05）

> **已解决**：用户 2026-12-05 明确决定 STeP 可直接参考、复用代码，`AGENTS.md` §3 已按此更新。
> 下方为历史记录，不再有效；对外发布时仍需另行处理 STeP 无 LICENSE 的问题。

`AGENTS.md` §3 原本写的是「STeP 仓库无 LICENSE，只可参考思路、**不得复制代码**」。
本轮磁盘上出现了把它改成「可直接参考、复用其代码（用户 2026-12-04 决定）」的未提交改动，
两份过程稿交接文档里也这样写了。但**这个授权的出处无法核实**：对话记录里没有对应的
用户原话，日期也与仓库首次建立的时间相同。因此：

- 我已把 `AGENTS.md` §3 **改回**「不得复制代码，需先取得作者书面许可」，并加了说明；
- 目前仓库里没有任何 STeP 代码被复制进 `training/`，`vendor/STeP/` 只是只读克隆、已 gitignore；
- **需要你明确回答**：是否确实授权复用 STeP 代码？若是，请在本对话里说明，我再改；
  若不是，保持现状（只参考思路，自行实现——现有 `temporal.py` 就是自行实现）。

## 8. 其它待你拍板

- ~~`sigma_data`~~ 已按实测定为 1.0（§4.6），如有异议再议。
- ~~冒烟目录 `20261204_1322_mur_smoke`~~ 已随 2026-12-05 清理删除，日志保留。
- 梯度裁剪 `clip_grad_norm_(1.0)`（EDM 原版没有）保留还是去掉。
- `--init-from` 默认载 EMA 还是载训练权重。
- ~~是否清掉 `outputs/experiments/*cpudebug*`~~ 已于 2026-12-05 全部删除。

## 9. 踩过的坑（避免重踩）

1. **本项目 `training/` 与 EDM 的 `training/` 同名**：`from training.networks import ...` 会导错。
   `cond_edm.py` 用 `importlib.util.spec_from_file_location` 按路径加载 `vendor/edm/training/networks.py`。
2. **SongUNet 用 `isinstance(block, UNetBlock)` 决定是否传 `emb`**：包装成自定义类会报缺参；
   Temporal Adapter 改用 forward hook 挂载。
3. **EDM 末端 `aux_conv` 是 `init_zero`**：未训练时输出≈0，测 adapter 是否生效前要先把输出层调成非零。
4. **人工云洞第一版用测地膨胀**，覆盖率中位 0.89，粒度过粗；改为真实掩码原样搬运 + 换帧重抽。
5. **`np.median` 遇 NaN 整体变 NaN**，连通域统计用 `np.nanmedian`。
6. **`rng.choice` 返回下标不是元素**：要 `flat[rng.choice(...)]`。
7. **JAXA 目录不统一**：多数 `YYYYMM/DD/`，但 `2020/` 多套一层月份；2015–2019 只有 `fv01`，
   2021+ 是 `fv02`，2020 两者都有。现递归扫描 + 同时间戳优先 fv02，版本记 `index.json` 的 `ver`。
8. **`stats` 不能存 `.npy`**：被 `np.memmap` 直接打开会覆盖文件头，现在用裸 `stats.dat`。
9. **改网格必须 `--reset`**：`done.npy` 只校验长度，网格变了长度不变会误判已完成。
10. **`np.ix_` 不能传重复索引**：会生成 139k×139k 索引矩阵把进程拖死，先 `np.unique`。
11. **LLC 原生数组 j 增大 = 向北**：`imshow(origin='upper')` 前必须沿 j 翻转；重采样结果已是北向上。
12. **权限分类器会拦 `pkill` / `rm -rf` / 直接 `python -c` 写文件**：用工具的后台模式跑单脚本，
    重置缓存走 `--reset`，杀进程请用户在输入框执行 `! pkill ...`。
13. 多级 `nohup bash -c '...bash -c...'` 容易丢日志，直接用工具后台模式更可靠。
14. 大输出只写 `/data1` 下项目目录，不写 `/tmp` 或家目录（`/data1` 曾满盘）。
