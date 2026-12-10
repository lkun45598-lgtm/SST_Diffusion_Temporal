# LLC 完整 SST 无条件先验实施状态

## 内核 soft lockup 排查与修复

修复后已完成单卡 GPU5 两步、正常退出，以及四卡 bootstrap 一步、checkpoint 保存和正常退出（exit 0）。四卡已从 checkpoint 恢复至 step 2，loss 0.92955、梯度范数 4.49215，峰值显存 15.55 GiB。四卡 bootstrap 峰值为每卡 15.03 GiB。当前队列 PID 1856276，训练启动器 PID 1856969，状态文件 `multiscale_fixed_queue_status.json`，目录 `outputs/experiments/20261210_llc_uncond24_multiscale_b12_framechunk`。最新内核检查未新增 soft lockup。长程稳定性仍由正在运行的 100 步试跑验证。

用户报告内核 watchdog 告警后，本次全部训练队列已停止。dmesg 确认训练进程退出时卡在 `nv_dma_unmap_alloc`、`nv_unmap_dma_map_scatterlist` 与 `iommu_unmap_page` 等驱动清理路径，部分训练进程处于 D 状态，nvidia-smi 等待驱动锁。原始内核日志和提取摘要保存在报告目录的 `soft_lockup_kernel.log` 和 `soft_lockup_summary.json`。

大规模 `save_on_cpu(pin_memory=True)` 激活卸载是主要嫌疑路径。此前单步有限、显存够用的检查不足以证明退出和主机运行稳定。原 pinned-memory 激活卸载代码已备份至 `code_before_soft_lockup_fix/`。

修复新增 `training/frame_checkpoint.py`，对空间 UNetBlock 按 4 帧分块、分别 checkpoint，拼回完整 24 帧后才执行时序 hook。队列取消 activation-offload，改用 `--frame-chunk 4`。DataLoader 关闭 pin_memory，手动启用 activation-offload 时也只使用 pageable CPU 存储。DataLoader 使用独立 RNG，避免构造迭代器改变断点恢复后的噪声流。

CPU 已通过空间分块前后输出和梯度等价性及全部时序/采样回归检查，日志 `frame_chunk_cpu_checks.log`。驱动锁与残留训练进程已恢复。GPU5 两步修复验证 PID 1854664 已正常退出，日志 `framechunk_gpu5.log`。后文启动数字属于故障前试跑。

## 当前运行

2026-12-10 本轮继续在现有工程中升级时序结构。新增 `training/spatiotemporal.py`，64×64 和 32×32 使用时间卷积，32×32 额外使用带帧位置编码的双向时间注意力。使用 sigmoid 参数化融合权重，初始约 0.3775，残差输出投影零初始化。独立检查确认输出投影可以从首次 backward 收到非零梯度。

独立配置为 `configs/model/uncond_edm_multiscale.yaml`，队列为 `scripts/run_uncond_multiscale_queue.py`。总参数 69507748，时序参数 7706787，共 23 个时间模块，其中 12 个具有时间注意力。这是参考 STeP V3 因子化时空结构的 pixel-space EDM 改造，并非作者整套 latent diffusion 流程的复现。

新队列 PID 1841694，状态文件为 `outputs/reports/20261210_uncond24/multiscale_queue_status.json`。实验目录为 `outputs/experiments/20261210_llc_uncond24_multiscale_b12`。多尺度数据、初始化恒等、独立远距离注意力、帧序、batch 隔离、梯度与梯度累积、采样检查已通过 CPU 验证。当前正在做真实四卡 backward 与显存检查，GPU 结果以最新日志为准。

轻量 32×32 基线队列已停止，checkpoint 保留。下文启动数字属于该基线，不能作为多尺度版训练指标。

目标服务器为 2202，项目为 `/data1/user/lz/SST_Diffusion_Temperol`。用户最终选择 24 帧逐小时、256 patch、GPU 0/5/6/7、每卡 batch 1、累积 3 次，有效 batch 12。启用 bf16、原有梯度检查点和 PyTorch 激活 CPU 卸载。

入口为 `train_uncond.py`，模型配置为 `configs/model/uncond_edm.yaml`。数据清单为 `outputs/reports/20261210_uncond24/data_24x1h/manifest.json`。训练目录为 `outputs/experiments/20261210_llc_uncond24_b12`。队列 PID 1828940，状态为 `outputs/reports/20261210_uncond24/queue24_status.json`。

已通过 Dataset、时间交互、batch 隔离、梯度、像素权重梯度累积和 Heun 域外投影检查。四卡 bootstrap 已完成 2 个优化步并保存 checkpoint，已实际恢复至 step 3，loss 0.79839、梯度范数 5.04204，峰值显存 17.56 GiB。此处数字为启动阶段，模型质量尚待评价。

队列先续训到 100 步，再用保存的 EMA 做一次生成可运行性检查，通过后继续至累计 5000 步。100 和 5000 是实施者选择的阶段长度。阶段退出码和日志保存在报告目录。故障时队列退出，后续阶段不会继续。

## 数据与模型

扫描全部 10310 帧。几何域内 2936 个始终无效位置与原始陆地 NaN 的零权重乘法污染相符，第一帧逐点验证可解释全部 2936 个位置。新 E_prior 由 LLC 几何域与 train 中曾有限的位置确定，像素 307260。全部完成帧在新域内均有限，无偶发缺失。逐月划分不跨 split，连续 24 帧窗口 train/val/test 为 7879/690/683。原缓存及公共掩码未改写。

归一化仅用全量有效 train 海域像素，mu 26.631451477256117、scale 3.084315773213331。归一化后 sigma_data 1.0。EDM 使用 P_mean -1.2、P_std 1.2、sigma_min 0.002、sigma_max 80、lr 1e-4。P_mean 和 lr 是待训练验证的起始值。

实际总参数 62990593，时间模块参数 1189632。32×32 共挂载 12 个 TemporalAdapter，双向时间卷积，24 帧全部计损。

## 时序结构讨论

用户询问 STeP v2/v3。已读两版方法节和训练附录，v3 对时间 ResNet/Transformer 和融合初始化描述更具体。当前已运行结构仅含 32×32 时间卷积。升级多尺度时序仍处于讨论中，用户最近询问 v3 是否更好，尚未选择结构升级方案。

24 帧无 CPU 卸载的单步反向 OOM，开启卸载可运行。12 帧、2 小时间隔的对照已测试并按用户最终选择停止，峰值分配 11.78 GiB。其 checkpoint 在 `outputs/experiments/20261210_llc_uncond12x2h`，作为试跑记录保留。

## 查运行状态

先读取 queue24_status.json，随后读取当前阶段日志。bootstrap 和 smoke_resume 日志分别为 `24_b12_bootstrap.log`、`24_b12_smoke_resume.log`。训练 checkpoint 含模型、EMA、optimizer、每 rank RNG、配置和数据 manifest。断点恢复要求相同有效 batch、world size、seed 和模型配置。
