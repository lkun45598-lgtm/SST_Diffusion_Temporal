# 24 帧训练 soft lockup 排查与修复

## 已确认的故障

用户截图中的 Python PID 与本次训练进程对应。内核 dmesg 显示进程退出时阻塞在 NVIDIA 的 `nv_dma_unmap_alloc`、`nv_unmap_dma_map_scatterlist`、`nvidia_close` 和内核 `iommu_unmap_page` 等释放 DMA 映射的路径。nvidia-smi 也曾等待 NVIDIA 驱动锁。

旧训练代码使用 `torch.autograd.graph.save_on_cpu(pin_memory=True)` 大规模卸载激活。该 pinned-memory 路径与故障高度相关。之前仅凭单步前后向有限、显存够用就判断可运行，遗漏了进程退出和内核稳定性检查。

## 已实施的修复

新增 `training/frame_checkpoint.py`，每次按 4 帧处理空间 UNetBlock，并分别做 GPU 梯度检查点，随后拼回完整 24 帧，再进入时序模块。时序窗口、模型参数和有效 batch 12 都保持本轮用户指定口径。

训练队列使用 `--frame-chunk 4`，取消激活 CPU 卸载。DataLoader 关闭 pin_memory。训练入口的可选 CPU 卸载也改为 pageable 存储。DataLoader 使用独立随机数生成器，修正恢复时新建迭代器消耗噪声 RNG 的问题。验证后及时释放临时在线权重副本。

队列在每阶段正常结束后检查新内核 soft lockup，出现告警即停止后续阶段。

## 实际验证

- CPU 数据、初始化、时间交互、时间顺序、batch 隔离、梯度和 Heun 检查通过。
- 空间分块前后，完整时序网络的输出和参数梯度在检查容差内一致。
- GPU5 完成两步训练、checkpoint 保存并正常退出，峰值显存 14.77 GiB。
- 四卡 bootstrap 完成一步完整有效 batch12 更新、验证和 checkpoint 保存，exit 0，各卡峰值 15.03 GiB。
- 四卡已实际恢复至 step 2，loss 0.92955、梯度范数 4.49215、峰值 15.55 GiB。
- 最新读取内核日志未新增 soft lockup。100 步持续运行验证正在进行。

## 当前入口与证据

服务器为 2202，项目 `/data1/user/lz/SST_Diffusion_Temperol`。

实验目录 `outputs/experiments/20261210_llc_uncond24_multiscale_b12_framechunk`。

队列状态 `outputs/reports/20261210_uncond24/multiscale_fixed_queue_status.json`。

训练日志 `outputs/reports/20261210_uncond24/multiscale_fixed_b12_smoke_resume.log`。

内核原始证据 `outputs/reports/20261210_uncond24/soft_lockup_kernel.log` 与 `soft_lockup_summary.json`。

故障前代码 `outputs/reports/20261210_uncond24/code_before_soft_lockup_fix/`。修复代码校验 `code_hashes_soft_lockup_fix.json`。
