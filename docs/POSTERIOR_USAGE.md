# 24 帧全场当前小时后验

代码目录为服务器 2202 的 `/data1/user/lz/SST_Diffusion_Temperol`。本地镜像为 `D:/SST_Diffusion/runs/20261210_uncond24`。训练入口、训练配置、vendor 文件和训练进程不因后验实现而改动。

## 输入输出

输入窗口是 UTC `[t-23h,t]`，每小时一个槽位，缺测小时保留且掩码全零。推理内部维护 `[1,24,1,701,951]` 全场状态，默认输出 `current_field.npz` 的 `current[701,951]`，对应当前小时 t。区域沿用已训练网格 104–123°E、15–29°N，北在数组第零行，海洋域严格使用 LLC `E_prior`。这不是对 NSCS 原始曲线网格的重网格输出。

默认只交付最后一帧，`--save-sequence` 可额外存储中间联合序列供诊断。每个新目标时刻重新准备过去/当前窗口；历史重建不会自动当成真实观测。

全场每一步均使用同一个状态，重叠块加权融合去噪结果；似然作用于融合后的全场估计，其输入梯度按块重算、加权累加。正式默认 stride128；它是由 patch 训练先验构成的全场近似，并不等同于全场训练的联合分布。

块的海洋比例必须与训练 Dataset 一致，至少为30%。当前全场 stride128 的35个候选块中保留25个，覆盖全部307,260个海洋像素。覆盖不全会直接报错，不会删除海洋像素或降低覆盖率门槛。当前网格不可用 stride256 的快捷设置，它会在筛选后留下6,558个未覆盖海洋点。

## 准备逐小时观测

```bash
/home/lz/miniconda3/envs/pytorch/bin/python scripts/prepare_posterior_window.py \
  --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
  --target 2020-06-22T17:00:00 \
  --out outputs/reports/my_posterior_input.npz
```

脚本读取已建 JAXA 缓存，质量阈值为 quality_level>=4，自动给缺失缓存小时留空，禁止用后续帧补位。输入 NPZ 的必需键为 `times[24]`、`target_time`、`observed[24,H,W]`、`valid[24,H,W]`、`E[H,W]`、`lat[H]`、`lon[W]`、`units='degC'`。温度为 °C，输入函数按 checkpoint 的 mu/scale 归一化；不要传 Kelvin 或已归一化的 SST。

## MUR 背景

增加 `--mur --mur-time <产品UTC时间> --mur-available-time <实际可用UTC时间> --mur-support-end <支持数据结束UTC时间>`。三个时间均须不晚于目标 t。真实可用时间与数据支持范围须由调用者提供真实依据，代码只核验所给元数据，不能验证元数据来源。

现有缓存缺少 MUR 发布时间及支持范围，不能据 nominal time 宣称严格实时因果。仅做回顾性接线试验时，准备和推理两个命令都可显式加 `--allow-unverified-mur`，结果会记录 `mur_realtime_verified=false`；即使开启此项也不接受明确晚于 t 的时间。MUR 分析可能使用多日资料，参考 [PO.DAAC 数据生命周期说明](https://podaac.github.io/mur/lifecycle.html)。

MUR 在当前帧上提供掩码感知的空间块均值软约束。默认块 8×8、块均值背景误差 1°C、权重 1，可用 `--mur-block`、`--mur-error-degc`、`--mur-weight` 修改，权重 0 关闭背景。不会把 MUR 复制成 24 张独立观测，也不会强制复制它的细节或覆盖最终输出。

## 全场推理

```bash
CUDA_VISIBLE_DEVICES=<空闲且已获授权的GPU> /home/lz/miniconda3/envs/pytorch/bin/python scripts/infer_uncond_posterior.py \
  --ckpt outputs/experiments/20261210_uncond24_autotune/best_step01000.pt \
  --weights model \
  --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
  --input outputs/reports/my_posterior_input.npz \
  --out outputs/reports/my_posterior_result \
  --steps 32 --stride 128
```

单卡入口启动前按80%进程配额加余量核查，当前共享卡下没有验收此配置。已做实测的共享卡配置使用四张可见卡，下面的命令给出设备放置。推理权重保持FP32，特征使用可选BF16。空间块、短解码阶段和输出头使用推理实例的检查点，不修改vendor或训练代码，不启用CPU pinned-memory offload。

当前 GPU1–4 每张已有其他用户约 13GiB 的占用，单卡和仅两卡方案在完整输入梯度探针中仍超配额。因此本次完整验证使用四张可见卡，将解码器每两个块构成的短阶段轮流放到第二、三、四张卡，第一张卡负责编码器和全场状态，命令使用 `--decoder-devices cuda:1,cuda:2,cuda:3 --bf16-features --memory-fraction 0.41`。这些放置和检查点不改变模型参数、24 帧长度或 256 patch 大小。两卡参数仅在有足够余量时使用，不能把它视为当前共享卡下已通过的配置。

```bash
CUDA_VISIBLE_DEVICES=<卡1UUID>,<卡2UUID>,<卡3UUID>,<卡4UUID> /home/lz/miniconda3/envs/pytorch/bin/python scripts/infer_uncond_posterior.py \
  --ckpt outputs/experiments/20261210_uncond24_autotune/best_step01000.pt \
  --manifest outputs/reports/20261210_uncond24/data_24x1h/manifest.json \
  --input outputs/reports/my_posterior_input.npz \
  --out outputs/reports/my_shared_gpu_posterior_result \
  --decoder-devices cuda:1,cuda:2,cuda:3 --bf16-features --memory-fraction 0.41 \
  --frame-chunk 4 --steps 32 --stride 128
```

`config.json` 记录 checkpoint、参数、域大小及时间核验，`metrics.json` 保存显存、时间和逐步似然/引导诊断，`progress.jsonl` 可追踪进展。输出目录必须不存在，防止覆盖旧结果。

这些命令在2202项目根目录运行。step1000路径用于复现本次代码验证；正式推理应显式替换成训练实际选中的checkpoint，而不是把1000步永久当作最佳。

当前帧若包含非有限值或超出[-3,45]°C，保留原始输出并以非零退出码报告失败，不裁剪数据掩盖问题。通过此项只代表粗范围检查通过，不代表科学精度已经合格。

## 参数与结论边界

观测误差默认 0.5°C；`--obs-error-degc` 和 MUR 误差均按相同 scale 换算，不减 mu。guidance_scale=1，每步引导在整个24帧有效海洋状态上的RMS上限为0.25°C，可单独调整；它不是每个像素的硬上限。上述值为实施者选择的接线试跑起点，尚非真实后验选优结果。P_mean/P_std 是先验训练参数，不是观测误差。

方法是通过去噪器计算观测似然梯度的 [DPS 风格近似](https://arxiv.org/abs/2209.14687)，此处适配 EDM Heun 并增加每步引导 RMS 限制。不能据 K=1 或短步数冒烟测试声称精确采样、后验校准或真实云下恢复有效。

小规模验证入口为 `scripts/check_uncond_posterior.py`，GPU1–4共同组成一个模型拆分推理实例。默认对一个完整LLC场作8步/stride128验证，并单独检查实际JAXA+MUR的读取、归一化、时序与观测项梯度。`--include-real`增加真实整场采样，`--include-controls`增加先验及无背景对照。这些额外采样会增加运行时间。

LLC配对测试使用真实JAXA缺失形状，但背景由LLC真值低通得到，属于合成检查。真实MUR观测项检查不是一份真实整场重建，更不是独立云下精度验证。32步默认值亦未因8步冒烟验证而获得科学效果保证。

## 检查状态

本次后验 CPU 测试入口为 `python -m pytest tests -q`。仓库根目录直接 `python -m pytest -q` 会误收集旧输出目录 `outputs/20261207_0430_pm_queue/post_training_20261207/select_test.py`，它依赖未设置的 VIZ 环境变量，导致收集失败；该无关旧脚本未修改。完整模型显存和全场结果以本次实际验证产物为准。
