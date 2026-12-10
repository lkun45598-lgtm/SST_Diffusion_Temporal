# AGENTS.md — 本项目长期开发约束

## 当前版本入口（2026-12-07）

- 工作目录以当前仓库 checkout 为准，数据缓存使用仓库根目录的 `cache/`。用户当次明确指定的目录与操作优先。
- 当前已验证的主入口为 `train.py --stage llc --frames 12 --fusion --target last --center global`，使用 LLC 从头训练。
- B 配置通过 `SST_SHARE_FEATURES=1` 启用全局 U-Net 特征注入，结构与运行命令见 README.md。
- 12 帧按通道融合，目标为最后一帧。全局粗场辅助监督与局部 EDM 损失共同训练。
- 当前 LLC 归一化由 train 分组统计，LLC 时间划分为逐月 8:1:1，窗口内全部帧属于同一分组。
- 后文三阶段方案、旧部署路径与早期结构描述属于历史约定。当前架构和复现参数以此节、README.md 及实际代码为准。
- 修改主入口时保留现有检查点兼容性，并针对数据泄漏、形状、梯度和正常调用路径进行对应验证。

## 当前进展（2026-12-09 更新）

- 基线为 45k 步残差模型 `outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6`
  （`--residual --sigma-data 0.22 --no-min-vis --ratio-min 0 --ratio-max 1 --p-mean -0.6`，
  **必须 `SST_SHARE_FEATURES=1`**）。任何微调/对照必须逐项对齐基线 `config.yaml`，
  漏一项（12-08 v1 队列漏了 share_features 等）会拆坏模型，v1 产物全部作废。
- 已用数字否决的外部信息：RSS MW_OI 微波（观测误差 0.6 °C > 云洞内先验不确定度 0.2 °C）、
  流场/平流补偿（SST 图案基本不平流）。不要再重复这两条。
- 诊断定位的瓶颈：**12 帧全无观测区（>50 km）模型不如粗场**，以及 **LLC 真值比真实 JAXA 平滑约 3 倍**
  （监督信号过平滑）。地形静态通道（`--static-geo`，`cache/static/geo.npz`）已接入，
  配对消融 v2（`ft5k_ctrl_v2` vs `ft5k_geo_v2`）进行中，队列 `scripts/overnight_v2_20261209.sh`。
- 基线比较一律限制在**共同子集**，并单列 `empty12` 与 >50 km 档；高频用结构函数/单样本，精度用 RMSE（K 平均），两者分开报。
- 详见 `docs/SESSION_HANDOFF_20261209_PM.md`。

本文件是本仓库的常驻约束，任何新的会话/代理接手前必须先读它，再读 `README.md` 与
`docs/implementation_plan.md`。与旧目录 `/data1/user/lz/SST_Diffusion/` 的约定不同之处，
以本文件为准。

## 0. 目录与作用域

- 本项目**全部文件**（代码、缓存、配置、输出、checkpoint）都在
  `/data1/user/lz/SST_Diffusion_Temperol/` 下，不写到别的目录，也不写回旧仓库。
- 旧仓库 `/data1/user/lz/SST_Diffusion/` 只作**参考**（已有 U-FNO 扩散实现、评估脚本、
  绘图样式 `code/plotstyle.py`），不修改它，不把新代码放进它里面。
- 大文件（缓存、权重、图）不进 Git；只提交代码、配置、文档、清单。

## 1. 研究目标（不可漂移）

用**条件扩散**从真实卫星 SST 的有效观测恢复云遮挡缺失区，重点是**细尺度/高频结构**
（锋面、中小尺度涡旋、局地梯度、高频纹理）的恢复能力。研究问题是：如何依据扩散噪声
等级与局部观测支持，自适应调节不同尺度、不同方向的频率特征。

硬性边界：

1. 任务是 SST **重建**（gap filling），不是预测。
2. 保留条件扩散框架，不使用无条件扩散替代。
3. Pixel-space EDM，不用 VAE/latent diffusion。
4. 不得预设"高频一定能恢复"；任何关于频率的结论必须有 Step 4 诊断数字支撑。
5. 训练方案（用户 2026-12-06 改定，取代原三阶段）：**LLC 12 帧时空单阶段训练**——
   连续 12 小时 LLC，每帧盖连续 12 小时的真实 JAXA 缺失掩码，**只重建第 12 帧**的云洞
   （第 12 帧本身有部分观测，前 11 帧只作条件；因果，不看未来帧）。不做云下自监督/伪标签；用户 2026-12-09 起允许用**真实观测像素**做标签的 JAXA 监督微调（云下仍禁止当标签），
   训练后直接在**真实 JAXA** 上评估迁移效果。可用 MUR 单帧模型（b1）初始化空间骨干。
   原三阶段（MUR 单帧 → LLC 时空 → JAXA 自监督）的实验与 checkpoint 保留作对照。
6. 结构：EDM + SongUNet 局部分支（256 patch × 12 帧，因果 Temporal Adapter）+
   低分辨率整场全局分支，经 Cross-Attention 注入 SongUNet 中间层（理由：patch 内看不到
   绝对量级与大尺度结构；整场直接训练单帧已需 51 GiB，12 帧放不下）。
7. 归一化：减**全局** mu、除全局 scale，保留绝对温度（2026-12-06 起；不再用
   `center=visible` 减 patch 可见均值）。

## 2. 数据事实（2026-12-04 核实，改动前先复核）

| 源 | 路径 | 说明 |
|---|---|---|
| NSCS (ROMS/COAWST) | `/data/NSCS_ocean_data` | 静态网格 `NSCS_expandgrdV3.nc` + `dyn/coawst_avg_*.nc` 10592 个逐日文件 |
| MUR | `/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mur_sst` | `raw/YYYYMM/DD/*.nc` 全球 0.01°，逐日 |
| LL C4320 | `.../mitgcm_llc4320_sst/south_china_sea_north/layer_XX` | 90 层，**只用表层 `layer_01`（depth 0.5 m）** |
| JAXA L3（**训练实际使用**） | `/data/sst_data/.../jaxa_data/jaxa_raw_data_L2` | 全球 Himawari-8 AHI L3C 逐小时 0.02°，201507–202502，单时次约 38 MB；按模型域裁 104–123°E / 15–29°N |
| JAXA extract（子盒，**非训练网格**） | `/data/sst_data/.../jaxa_data/jaxa_extract_L3` | 451×351，111–118°E / 15–24°N，逐小时；只是从全球数据切出的一小块，别当成模型区域 |
| FY-3D MWRI 微波 | `/data/sst_data/.../Jaxa_Vaild/fy3d_sst/raw` | MWRI L2 SST，全球 0.25°（720×1440），**201904–202512**；升/降轨各一次过境；int16×0.01=K，缺测 −9999；带 `Data Quality`、`Solar_Flare` 标记。云下可穿（非降水云） |
| FY-3E MERSI 红外 | `/data/sst_data/.../Jaxa_Vaild/fy3e_sst` | **红外**（不是微波）1 km 条带 L2 SST，**仅 202312**；`cut/*.npz` 已裁 15–24°N / 111–118°E，只覆盖模型域中部约 1/4 |

- 区域：**模型网格 104–123°E / 15–29°N（951×701，0.02°）**，见 `training/grids.py`；
  一律裁到这个范围，不做全球训练。`AGENTS.md` 旧版把 111–118°E / 15–24°N 写成区域，
  那是 `jaxa_extract_L3` 的盒子，不是模型域。
- 单位：NSCS `temp` 为 **°C**（units=Celsius）；LLC `theta` 为 °C；MUR `analysed_sst`
  为 K（需 −273.15）；JAXA `sea_surface_temperature` 为 K。统一转 °C 后再归一化。
- 归一化：`x_norm = (x_K − mu) / scale`，mu/scale **保存到 configs**，三阶段沿用同一
  物理意义；不得每个阶段各写一套。
- 真值只取**真实观测像素**。NSCS/LLC 是模式输出（无云），可用整场作标签；JAXA 的云下
  是**未知**，任何阶段都不得当成标签或伪标签。

## 3. 代码组织

- 主框架：`vendor/edm`，commit `008a4e5316c8e3bfe61a62f874bddba254295afb`。
- 原则：在 EDM 上增量修改，不重写 preconditioning / loss weighting / sampler。
  不整包并入外部训练框架，不引入 3D U-Net、GAN。
- **允许** Transformer / Cross-Attention（用户 2026-12-06 放开），但只用于全局分支→局部分支
  的信息注入；新增模块必须零初始化输出，保证初始化时与原 SongUNet 逐位一致。
- 不改 `vendor/edm` 源码；新增结构用 forward hook / 包装挂上（同 Temporal Adapter）。

## 4. 工程纪律

1. 每次改代码必须先说明原因；改完必须做对应 Check（形状/初始化恒等/梯度有限/损失有限）。
2. 没有 Baseline 不写改进模块；没有频率诊断不下频率结论。
3. 参数（sigma_data、sigma_min/max、P_mean/P_std、rho、lr、patch、batch）必须先小规模
   调试再正式训练，不照搬图像任务默认值。
4. 实验输出命名 `YYYYMMDD_HHMM_阶段_内容`，独立目录 + `config.yaml` + `experiment_summary.md`；
   禁止 `final2`/`test_new` 之类命名，禁止覆盖旧结果。
5. 不随意新建文件/目录；能用现有脚本就不写第二份。
6. **未点明 GPU 不训练**（本机 8×4090 多人共用，先 `nvidia-smi`）。
7. 只用 `/home/lz/miniconda3/envs/pytorch/bin/python` 跑训练/数据脚本。
8. 根分区曾满，重定向输出到 `/data1`，不要把大日志写进 `/tmp` 或家目录。
9. **推理结果必须落盘，不许只留在内存里出图**（用户 2026-12-08 明确要求）：整场推理的
   真值/观测/各方法预测/掩码一律写进 `outputs/reports/full_llc*/full_case<id>.npz`
   + 同名 `.json` 指标；patch 推理走 `scripts/infer_cache.py` 的 key 缓存。重出图用
   `--replot` 读 npz，禁止为了换版式再跑一遍采样。

## 5. 绘图规范

所有 SST 场图按 `/data1/user/lz/SST_Data_Imputation/CLAUDE.md` 的
"SST 场图绘制规范"：RdYlBu_r 共用色标、陆地 `#D6C6A2`、缺失/云 `#B8B8B8`、
最近邻、北向上、真实经纬度 extent、两行粗体标题、右侧竖直共用 colorbar、
dpi ≥ 200。样式统一走本项目 `training/plotstyle.py`（未建前先照抄旧仓库
`SST_Diffusion/code/plotstyle.py`）。

两条硬约束（2026-12-09 补，都踩过）：

1. **纬度方向**：`plotstyle.draw()` 内部固定 `origin='upper'`，传进去的数组
   **行 0 必须是北**（本项目 LLC/JAXA 网格 `LAT` 由 29°N 递减，天然满足）。任何新数据源
   （MW_OI、FY-3D 等，源文件多是南→北递增）**必须先把纬度翻成北→南再调 `draw()`**，
   否则整幅图静默上下翻转；块平均/`searchsorted` 这类需要递增坐标的计算可以在南→北上做，
   但出图前一定要翻回来。
2. **出图路径**：一律走 `plotstyle.fig_path(run, kind, stem)`，落到
   `outputs/reports/figures/<实验目录名>/<图类型>/<类>_case<id>_<YYYYMMDD>_k<K>.png`。
   数组数据（npz/npy）不进 `figures/`；不允许再把成品图和 `.npy` 平铺在
   `figures/` 根目录，也不允许手填 `--tag` 决定目录。

## 6. 阶段推进顺序（未过 Check 不进下一步）

Step0 环境 → Step1 数据清单 → Step2 Dataset → Step3 条件 EDM Baseline →
Step4 频率诊断 → Step5 频率模块 A/B/C → Step6 Temporal Adapter → Step7 三阶段训练 →
Step8 参数调试 → Step9 正式实验。每步完成后向用户汇报并等确认。

2026-12-06 起改为 12 帧时空单阶段，推进顺序：
T1 因果 Temporal Adapter（已完成）→ T2 Dataset（只第 12 帧计损、全局低分辨率输入、
全局归一化、去掉 MIN_VIS 门槛）→ T3 全局分支 → T4 Cross-Attention 注入 →
T5 训练脚本（bf16 + 梯度检查点）→ T6 显存实测 + 500 步试跑 → T7 正式训练 →
T8 评估（LLC 与真实 JAXA，必须与时间基线配对）。每步过 Check 才进下一步。

**每一步代码都必须验证正确**（用户 2026-12-06 强调）：改前说明原因，改后做对应 Check
（形状、初始化恒等、因果性、防泄漏、梯度有限、损失有限），新旧默认行为逐位对比，
Check 不过不进下一步。


## 2026-12-10 LLC full-SST unconditional prior

User authorized an independent full-SST EDM + SongUNet + TemporalAdapter training path. Latest temporal setting is 12 frames at 2-hour spacing, [t-22h,t], patch 256. Entry train_uncond.py, config configs/model/uncond_edm.yaml. GPU authorization on port 2202 is physical 0,5,6,7. E_prior and train-only normalization are in outputs/reports/20261210_uncond24/data_12x2h. Initial tests use per-GPU batch 1 and accumulation 4. Queue scripts/run_uncond_queue.py runs two bootstrap steps, resumes to 100 smoke steps, checks saved EMA generation, then continues to cumulative 5000 steps. Validation selects the checkpoint. This dated experiment is authorized alongside the previous conditional baseline.


### 2026-12-10 latest temporal and batch setting

Final user setting supersedes the earlier 12-frame memory experiment: 24 hourly frames, patch 256, per-GPU batch 1, accumulation 3, effective batch 12 on physical GPU 0,5,6,7 (port 2202). CPU activation offload is enabled after a measured OOM without offload. Data manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json. Experiment outputs/experiments/20261210_llc_uncond24_b12. Current temporal structure has 12 convolutional adapters at 32x32, total parameters 62990593. STeP-inspired multiscale upgrades remain under discussion.


### 2026-12-10 soft-lockup fix and current computation path

Kernel traces tied the recent training processes to NVIDIA DMA/IOMMU unmapping during process exit. Bulk pinned-memory activation offloading has been removed from the queues. Current computation uses --frame-chunk 4 and gradient checkpointing on spatial UNetBlocks, then concatenates all 24 frames before temporal modules. DataLoader pin_memory is false. CPU output/gradient equivalence checks and a 2-step GPU5 run with clean process exit passed. The repaired four-GPU run uses outputs/experiments/20261210_llc_uncond24_multiscale_b12_framechunk, config configs/model/uncond_edm_multiscale.yaml, 24 frames, per-GPU batch 1, accumulation 3, effective batch 12. Its queue status is outputs/reports/20261210_uncond24/multiscale_fixed_queue_status.json. Each queue phase checks for new kernel soft-lockup alerts before proceeding. Earlier CPU-offload measurements are historical.
