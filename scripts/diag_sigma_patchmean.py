"""诊断：去噪器在各 sigma 下对 patch 均值（量级）的恢复能力。

判别"量级塌缩"是训练覆盖不足还是结构缺陷：
  - 若 sigma 超过训练覆盖范围后，输出 patch 均值跨样本 std 塌到 ~0 且与真值不相关，
    说明高 sigma 处去噪器只会输出全局均值，采样从 sigma_max 起步必然丢掉量级。
  - 若各 sigma 都能保持 std 与相关性，则塌缩发生在采样轨迹而非去噪器本身。

只读诊断，不训练。输出 outputs/reports/<dir>/patchmean_scan.json。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.uncond_dataset import LLCUnconditionalDataset
from training.uncond_edm import build_uncond_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--sigmas', default='0.05,0.15,0.45,1.0,1.5,2.0,4.0,8.0,16.0,24.0')
    p.add_argument('--seed', type=int, default=419)
    p.add_argument('--device', default='cuda:3')
    a = p.parse_args()

    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = ck['config']
    stored = ck['data_manifest']['norm']['sigma_data']
    ds = LLCUnconditionalDataset(a.manifest, split='val', length=10000, seed=a.seed,
                                 frames=cfg['frames'])
    net = build_uncond_model(cfg, stored).to(dev).eval()
    net.load_state_dict(ck['ema'], strict=True)

    sigmas = [float(s) for s in a.sigmas.split(',')]
    x0, E = [], []
    for i in range(a.n):
        b = ds[i]
        # 模型要求 [B,T,1,H,W]；数据集的单样本是 [T,1,H,W]
        x0.append(torch.from_numpy(np.ascontiguousarray(b['x'].numpy()[None])))
        E.append(torch.from_numpy(np.ascontiguousarray(b['E'].numpy()[None])))
    x0 = torch.cat(x0).to(dev).float()
    E = torch.cat(E).to(dev).float()
    w = E.sum((-1, -2))                       # 每样本海洋像素数
    scale = ds.scale

    def patchmean(f):
        return (((f * E).sum((-1, -2)) / w) * scale + ds.mu).flatten()

    truth = patchmean(x0)
    t_std = float(truth.std(unbiased=True))
    noise = torch.randn(x0.shape, device=dev,
                        generator=torch.Generator(device=dev).manual_seed(a.seed))

    rows = []
    chunk = max(1, a.n // 4)                   # GPU 共享，按块推理避免 OOM
    for s in sigmas:
        preds = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i0 in range(0, x0.shape[0], chunk):
                sl = slice(i0, i0 + chunk)
                inp = x0[sl] + s * noise[sl] * E[sl]
                preds.append(net(inp, torch.full((inp.shape[0],), s, device=dev),
                                 E[sl]).float())
        pred = torch.cat(preds)
        dp = patchmean(pred)
        np_in = patchmean(x0 + s * noise * E)
        d = (dp - ds.mu)
        rows.append(dict(
            sigma=s,
            std_degC=float(d.std(unbiased=True)),
            std_ratio=float(d.std(unbiased=True)) / t_std,
            mean_degC=float(dp.mean()),
            mean_offset_degC=float((dp - truth).mean()),
            corr_with_truth=float(torch.corrcoef(torch.stack([dp, truth]))[0, 1]),
            noisy_input_std_degC=float(np_in.std(unbiased=True)),
        ))
        print(json.dumps(rows[-1]), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'patchmean_scan.json').write_text(json.dumps(dict(
        ckpt=a.ckpt, manifest=a.manifest, n=a.n,
        P_mean=cfg['P_mean'], P_std=cfg['P_std'],
        sigma_min=cfg.get('sigma_min'), sigma_max=cfg.get('sigma_max'),
        truth_std_degC=t_std, truth_mean_degC=float(truth.mean()),
        truth_min_degC=float(truth.min()), truth_max_degC=float(truth.max()),
        rows=rows), indent=2))
    print(json.dumps(dict(truth_std_degC=t_std, truth_mean_degC=float(truth.mean()),
                          truth_range=[float(truth.min()), float(truth.max())]), indent=2))


if __name__ == '__main__':
    main()
