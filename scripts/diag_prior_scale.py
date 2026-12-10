"""Diagnose sigma_data vs the actual patch scale of the unconditional prior.

EDM's optimal weighted loss is 1.0 when sigma_data equals the scale of the
training samples (patches), and (s / sigma_data)^2 when it does not. This script
prints both numbers so a too-large sigma_data can be seen without training.

CPU only: it reads the cache and optionally a checkpoint on CPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def patch_scale(manifest_path, patch=256, samples=256, seed=0):
    manifest = json.loads(Path(manifest_path).read_text())
    cache = Path(manifest['cache'])
    mu, scale = manifest['norm']['mu'], manifest['norm']['scale']
    times = np.array([r['time'] for r in json.loads((cache / 'index.json').read_text())],
                     dtype='datetime64[s]')
    z = np.load(Path(manifest_path).parent / 'domain.npz')
    ocean = z['ocean'].astype(bool)
    starts = z['train_starts']
    data = np.memmap(cache / 'sst.dat', mode='r', dtype='f4',
                     shape=(len(times), *ocean.shape))
    rng = np.random.default_rng(seed)
    h, w = ocean.shape
    stds = []
    for _ in range(samples):
        i = int(rng.choice(starts))
        y, x = int(rng.integers(0, h - patch + 1)), int(rng.integers(0, w - patch + 1))
        om = ocean[y:y+patch, x:x+patch]
        if om.mean() < 0.3:
            continue
        v = data[i, y:y+patch, x:x+patch][om]
        v = v[np.isfinite(v)]
        if v.size:
            stds.append(float(v.std() / scale))
    if not stds:
        raise RuntimeError('no usable patch')
    # 全局 std 要在多帧上算，取前若干帧的平坦切片会只看到一个区域，数字没有意义。
    sample_frames = np.flatnonzero(np.isfinite(data[:, ocean]).all(1))[:64]
    if sample_frames.size == 0:
        sample_frames = np.arange(min(64, len(data)))
    global_values = np.concatenate([data[i][ocean] for i in sample_frames])
    global_values = global_values[np.isfinite(global_values)]
    return dict(global_std=float(np.std(global_values / scale)),
                patch_std_median=float(np.median(stds)),
                patch_std_mean=float(np.mean(stds)),
                patch_std_p10=float(np.percentile(stds, 10)),
                patch_std_p90=float(np.percentile(stds, 90)),
                n_patches=len(stds))


def optimal_loss(s, sigma_data, sigmas):
    """EDM weighted loss of the optimal denoiser when the true data scale is s."""
    sig = np.asarray(sigmas, dtype='f8')
    return {float(x): float((s**2 * (x**2 + sigma_data**2)) /
                            (sigma_data**2 * (s**2 + x**2))) for x in sig}


def measured_loss(ckpt, manifest_path, sigmas, patch=256, samples=4, seed=0):
    from training.uncond_dataset import LLCUnconditionalDataset
    from training.uncond_edm import build_uncond_model
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = ck['config']
    ds = LLCUnconditionalDataset(manifest_path, split='val', patch=patch, length=100000, seed=seed)
    net = build_uncond_model(cfg, ck['data_manifest']['norm']['sigma_data']).eval()
    net.load_state_dict(ck['ema'], strict=True)
    out = {}
    with torch.no_grad():
        for s in sigmas:
            values = []
            for i in range(samples):
                b = ds[i]
                x, E = b['x'][None], b['E'][None]
                noise = torch.randn_like(x)
                s_t = torch.tensor([float(s)])
                denoised = net(x + s_t.reshape(1, 1, 1, 1, 1) * noise * E, s_t, E)
                values.append(float((((denoised - x) ** 2) * E).sum() / E.sum()))
            out[float(s)] = float(np.mean(values))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--ckpt', help='Optional checkpoint; measures the denoiser error on CPU')
    p.add_argument('--sigmas', default='0.05,0.15,0.45,1.5,5.0')
    a = p.parse_args()
    sigmas = [float(s) for s in a.sigmas.split(',') if s.strip()]
    stats = patch_scale(a.manifest)
    manifest = json.loads(Path(a.manifest).read_text())
    configured = float(manifest['norm'].get('sigma_data', 1.0))
    print(json.dumps({'manifest_sigma_data': configured, 'patch_stats': stats}, indent=2))
    print('\nEDM optimal weighted loss if sigma_data were correct (should be 1.0 each):')
    print(json.dumps(optimal_loss(stats['patch_std_median'], configured, sigmas), indent=2))
    if a.ckpt:
        print('\nMeasured denoiser error (unweighted MSE in normalized units):')
        print(json.dumps(measured_loss(a.ckpt, a.manifest, sigmas), indent=2))
        print('Compare to s^2*sigma^2/(s^2+sigma^2) with s =', stats['patch_std_median'])


if __name__ == '__main__':
    main()
