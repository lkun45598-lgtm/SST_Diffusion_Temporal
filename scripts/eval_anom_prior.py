"""Sampling diagnostics for the full-field anomaly prior (distance to truth statistics).

Metrics:
  - per-field std / mean over ocean (target: std ~ 1.0, mean ~ 0)
  - block-mean regression slope (generated vs truth, 32x32 ocean blocks) - collapse detector
  - structure function at lags 1..16 px
  - spectral band energy ratio (period bands) on a central ocean patch
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.uncond_edm import build_uncond_model, uncond_heun_sample


def stats(x, mask):
    v = x[mask]
    return float(v.mean()), float(v.std())


def block_regression(gen, tru, mask, b=32):
    h, w = mask.shape
    hc, wc = h // b * b, w // b * b
    g = gen[:hc, :wc].reshape(hc // b, b, wc // b, b).mean((1, 3))
    t = tru[:hc, :wc].reshape(hc // b, b, wc // b, b).mean((1, 3))
    m = mask[:hc, :wc].reshape(hc // b, b, wc // b, b).mean((1, 3)) > 0.9
    m &= np.isfinite(g) & np.isfinite(t)
    if m.sum() < 10:
        return None
    slope = float(np.polyfit(t[m], g[m], 1)[0])
    corr = float(np.corrcoef(t[m], g[m])[0, 1])
    return slope, corr, int(m.sum())


def structure(gen, tru, mask, lags=(1, 2, 4, 8, 16)):
    out = {}
    for L in lags:
        a = gen[:, L:] - gen[:, :-L]
        b = tru[:, L:] - tru[:, :-L]
        mm = mask[:, L:] & mask[:, :-L]
        out[f'l{L}'] = [float(np.sqrt((a[mm] ** 2).mean())), float(np.sqrt((b[mm] ** 2).mean()))]
    return out


def bands(gen, tru, mask, y0=200, y1=712, x0=200, x1=712):
    sl = (slice(y0, y1), slice(x0, x1))
    m = mask[sl]
    if m.mean() < 0.3:
        return None
    out = []
    for name, (lo, hi) in {'>32': (0, 3), '16-32': (3, 6), '8-16': (6, 12), '4-8': (12, 24)}.items():
        def band(a):
            a = np.where(m, a - a[m].mean(), 0.0)
            f = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
            h, w = f.shape
            yy, xx = np.ogrid[:h, :w]
            r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
            sel = (r >= lo) & (r < hi)
            return f[sel].mean()
        out.append((name, float(band(gen[sl]) / (band(tru[sl]) + 1e-12))))
    return dict(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--exp-config', required=True, help='experiment config.yaml (has model key)')
    p.add_argument('--manifest', required=True)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    cfg = yaml.safe_load(Path(a.exp_config).read_text())['model']
    sigma_data = float(yaml.safe_load(Path(a.exp_config).read_text())['sigma_data'])
    man = json.loads(Path(a.manifest).read_text())
    cache = Path(man['cache'])
    idx = json.loads((cache / 'index.json').read_text())
    dom = np.load(Path(a.manifest).parent / 'domain.npz')
    ocean = dom['ocean']
    val = dom['val_starts']
    data = np.memmap(cache / 'sst.dat', 'f4', 'r', shape=(len(idx), *man['shape']))

    dev = torch.device('cuda')
    net = build_uncond_model(cfg, sigma_data).to(dev).eval()
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    net.load_state_dict(ck['ema'], strict=True)
    print(f'loaded step {ck["step"]}', flush=True)
    E = torch.from_numpy(ocean.astype('f4'))[None, None, None].to(dev)

    rng = np.random.default_rng(0)
    picks = rng.choice(len(val), size=a.n, replace=False)
    per = []
    gen_all, tru_all = [], []
    with torch.no_grad():
        for k, pi in enumerate(picks):
            g = uncond_heun_sample(net, E, steps=a.steps, seed=1000 + k)[0, 0, 0].float().cpu().numpy()
            t = np.array(data[int(val[pi])])
            gen_all.append(g); tru_all.append(t)
            gm, gs = stats(g, ocean)
            tm, ts = stats(t, ocean)
            per.append({'i': int(val[pi]), 'gen_mean': gm, 'gen_std': gs,
                        'tru_mean': tm, 'tru_std': ts, 'ratio': gs / ts})
            print(k, per[-1], flush=True)

    gen = np.stack(gen_all); tru = np.stack(tru_all)
    reg = [block_regression(g, t, ocean) for g, t in zip(gen, tru)]
    reg = [r for r in reg if r]
    sf = [structure(g, t, ocean) for g, t in zip(gen, tru)]
    bd = [bands(g, t, ocean) for g, t in zip(gen, tru)]
    bd = [b for b in bd if b]
    out = {
        'step': int(ck['step']), 'n': a.n, 'sampling_steps': a.steps,
        'gen_std_mean': float(np.mean([r['gen_std'] for r in per])),
        'tru_std_mean': float(np.mean([r['tru_std'] for r in per])),
        'std_ratio_mean': float(np.mean([r['ratio'] for r in per])),
        'gen_mean_mean': float(np.mean([r['gen_mean'] for r in per])),
        'tru_mean_mean': float(np.mean([r['tru_mean'] for r in per])),
        'block_slope_mean': float(np.mean([r[0] for r in reg])),
        'block_corr_mean': float(np.mean([r[1] for r in reg])),
        'structure_gen_over_tru': {L: float(np.mean([s[L][0] / (s[L][1] + 1e-12) for s in sf]))
                                   for L in sf[0]},
        'band_ratio_gen_over_tru': {k: float(np.mean([b[k] for b in bd])) for k in bd[0]},
        'per_field': per,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    np.savez_compressed(Path(a.out).with_suffix('.npz'), gen=gen.astype('f4'),
                        tru=tru.astype('f4'), ocean=ocean, picks=val[picks])
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
