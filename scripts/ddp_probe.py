"""4 卡 DDP 冒烟：整场 960x704、C=96、batch 2/卡。

只验证显存、步时与梯度同步，不读真实数据、不落 checkpoint。
数据是随机张量，损失用 EDM 损失，目的是让计算图与真实训练一致。

用法:
    CUDA_VISIBLE_DEVICES=0,5,6,7 torchrun --nproc_per_node=4 scripts/ddp_probe.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.uncond_edm import UncondEDMPrecond, uncond_edm_loss
from training.temporal import attach_temporal

import importlib.util
_spec = importlib.util.spec_from_file_location('sst_train', ROOT / 'train.py')
_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--channels', type=int, default=96)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--height', type=int, default=960)
    p.add_argument('--width', type=int, default=704)
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--accum', type=int, default=3)
    a = p.parse_args()

    dist.init_process_group('nccl')
    rank = dist.get_rank()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dev = torch.device(f'cuda:{local}')
    H, W = a.height, a.width

    net = UncondEDMPrecond(
        sigma_data=0.294, img_resolution=H, sigma_min=0.001, sigma_max=24.0,
        model_channels=a.channels, channel_mult=[1, 2, 2, 2], num_blocks=4,
        attn_resolutions=[H // 8], dropout=0.1, embedding_type='positional',
        channel_mult_noise=1, encoder_type='standard', decoder_type='standard',
        resample_filter=[1, 1]).to(dev)
    attach_temporal(net, levels=(f'{H // 4}x{H // 4}', f'{H // 8}x{H // 8}'), verbose=False)
    net.to(dev)  # adapter 在 .to() 之后挂接，参数留在 CPU，需要再搬一次
    _train.enable_grad_ckpt(net)
    # T=1 时时序 adapter 不参与前向，参数拿不到梯度，必须开 unused 检测。
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local],
                                                    find_unused_parameters=True)
    opt = torch.optim.Adam(ddp.parameters(), lr=1e-4)
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}

    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    x = torch.randn(a.batch, 1, 1, H, W, device=dev, generator=g)
    E = (torch.rand(x.shape, device=dev, generator=g) > 0.3).float()

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            sig = (torch.randn(a.batch, device=dev, generator=g) * 1.0 - 1.7).exp()
            num, cnt, _ = uncond_edm_loss(ddp, x, E, sigma=sig)
            (num / (cnt * a.accum)).backward()
        opt.step()

    torch.cuda.reset_peak_memory_stats()
    one_step()                                    # 预热，含 CUDA 首次分配
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(a.steps):
        one_step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / a.steps

    # 梯度同步检查：所有 rank 上同一批参数梯度应逐位一致
    probe = []
    for name, q in ddp.module.named_parameters():
        if q.grad is not None:
            probe.append((name, q.grad.detach().float().sum()))
        if len(probe) == 4:
            break
    vec = torch.tensor([v.item() for _, v in probe], device=dev)
    gathered = [torch.zeros_like(vec) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, vec)
    sync_err = max(float((gathered[0] - t).abs().max()) for t in gathered[1:]) if len(gathered) > 1 else 0.0
    finite = all(torch.isfinite(v).item() for _, v in probe)

    if rank == 0:
        print(json.dumps(dict(
            rank=rank, channels=a.channels, batch=a.batch, accum=a.accum,
            world=dist.get_world_size(),
            peak_alloc_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            peak_reserved_GB=round(torch.cuda.max_memory_reserved() / 2**30, 2),
            seconds_per_step=round(dt, 2),
            eff_batch=a.batch * a.accum * dist.get_world_size(),
            grad_sync_max_abs_diff=sync_err, grads_finite=finite), indent=2), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
