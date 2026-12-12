"""整场（951x701）单批次 forward/backward 的峰值显存实测。

只做显存与吞吐测量，不训练、不落 checkpoint。每个配置单独进程调用，避免
CUDA 分配器缓存与碎片污染下一个配置的峰值。

用法:
    CUDA_VISIBLE_DEVICES=0 python scripts/mem_probe.py --channels 64 --ckpt 1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.uncond_edm import UncondEDMPrecond
from training.temporal import attach_temporal

# training.* 会把 vendor/edm 插到 sys.path 前面，`import train` 会命中 vendor/edm/train.py，
# 所以按路径显式加载仓库根目录的 train.py。
import importlib.util
_spec = importlib.util.spec_from_file_location('sst_train', ROOT / 'train.py')
_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train)
enable_grad_ckpt = _train.enable_grad_ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--channels', type=int, default=64)
    p.add_argument('--ckpt', type=int, default=1, help='1=对 UNetBlock 开梯度检查点')
    p.add_argument('--height', type=int, default=951)
    p.add_argument('--width', type=int, default=701)
    p.add_argument('--pad', type=int, default=32, help='补齐到该倍数的整数倍')
    p.add_argument('--blocks', type=int, default=4)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--no-bf16', action='store_true')
    a = p.parse_args()

    H = (a.height + a.pad - 1) // a.pad * a.pad
    W = (a.width + a.pad - 1) // a.pad * a.pad
    dev = torch.device('cuda:0')
    torch.cuda.set_device(0)

    net = UncondEDMPrecond(
        sigma_data=0.294, img_resolution=H, sigma_min=0.001, sigma_max=24.0,
        model_channels=a.channels, channel_mult=[1, 2, 2, 2], num_blocks=a.blocks,
        attn_resolutions=[H // 8], dropout=0.1, embedding_type='positional',
        channel_mult_noise=1, encoder_type='standard', decoder_type='standard',
        resample_filter=[1, 1]).to(dev)
    # forward 需要 temporal_ctx；整场探针只要骨架，挂最粗两层即可。
    attach_temporal(net, levels=(f'{H // 4}x{H // 4}', f'{H // 8}x{H // 8}'), verbose=False)
    net.to(dev)  # adapter 在 .to() 之后挂接，参数留在 CPU，需要再搬一次
    if a.ckpt:
        enable_grad_ckpt(net)
    net.train()

    n_par = sum(q.numel() for q in net.parameters())
    x = torch.randn(a.batch, 1, 1, H, W, device=dev)
    E = torch.ones_like(x)
    sigma = torch.full((a.batch,), 1.0, device=dev)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=not a.no_bf16):
        out = net(x, sigma, E)
    loss = out.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0

    row = dict(channels=a.channels, ckpt=a.ckpt, batch=a.batch, height=H, width=W,
               params_M=round(n_par / 1e6, 2),
               peak_alloc_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
               peak_reserved_GB=round(torch.cuda.max_memory_reserved() / 2**30, 2),
               seconds=round(dt, 2),
               finite=bool(torch.isfinite(loss).item()))
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
