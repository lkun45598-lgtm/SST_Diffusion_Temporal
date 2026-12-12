"""Scan existing LLC cache and create an immutable, LLC-only prior manifest."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import grids
from training.dataset import split_labels


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--frames', type=int, default=24)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)   # 允许覆盖：输出仅 domain.npz/norm.yaml/manifest.json，均可重算
    cache = ROOT / 'cache' / 'llc'
    index = json.loads((cache / 'index.json').read_text())
    times = np.array([row['time'] for row in index], dtype='datetime64[s]')
    assert len(times) >= 24 and np.all(np.diff(times) > np.timedelta64(0, 's'))
    done = np.load(cache / 'done.npy')
    stats = np.fromfile(cache / 'stats.dat', dtype='f4')
    assert done.shape == stats.shape == (len(times),)
    assert (cache / 'sst.dat').stat().st_size == len(times) * np.prod(grids.SHAPE) * 4
    data = np.memmap(cache / 'sst.dat', mode='r', dtype='f4', shape=(len(times), *grids.SHAPE))
    weights = np.load(ROOT / 'cache' / 'llc_face5_regrid.npz')
    wet = np.load(ROOT / 'cache' / 'llc_face5_wet.npy').ravel()
    fraction = (weights['w'] * wet[weights['idx']]).sum(1).reshape(grids.SHAPE)
    geometric = weights['ok'].reshape(grids.SHAPE) & (fraction >= 0.5)
    completed = done & np.isfinite(stats) & (stats > 0)
    assert completed.any()
    counts = np.zeros(grids.SHAPE, dtype=np.uint32)
    # Scan values, including all held-out frames, solely for validity diagnostics.
    # The fixed support is identified from TRAIN validity; held-out failures reject frames.
    labels = split_labels(times, mode='monthly')
    train_counts = np.zeros_like(counts)
    for i in np.flatnonzero(completed):
        finite = np.isfinite(data[i])
        counts += finite
        if labels[i] == 0:
            train_counts += finite
        if i % 1000 == 0:
            print(f'validity scan {i}/{len(times)}', flush=True)
    ocean = geometric & (train_counts > 0)
    assert ocean.any()
    valid = np.zeros(len(times), dtype=bool)
    total = total2 = 0.0
    pixels = 0
    quantile_samples = []
    train_ids = np.flatnonzero(completed & (labels == 0))
    sampled = set(train_ids[np.linspace(0, len(train_ids)-1, min(128, len(train_ids)), dtype=int)].tolist())
    for i in np.flatnonzero(completed):
        values = data[i][ocean]
        valid[i] = np.isfinite(values).all()
        if valid[i] and labels[i] == 0:
            values = values.astype('f8')
            total += values.sum()
            total2 += np.square(values).sum()
            pixels += len(values)
            if i in sampled:
                quantile_samples.append(values[::31])
    assert pixels > 0
    mu = float(total / pixels)
    scale = float(np.sqrt(total2 / pixels - mu * mu))
    assert np.isfinite(scale) and scale > 0
    # EDM 的 sigma_data 必须等于训练样本(patch)的尺度，不是全域 std。
    # 全域从 15 °C 到 30 °C，而 256 patch 内的中尺度变化只有 ~0.8 °C；用全域 std
    # 会把 sigma_data 高估 ~3 倍，preconditioning 与 loss 加权都会错位（见 docs/LESSONS）。
    patch_stds = []
    patch_rng = np.random.default_rng(0)
    usable = np.flatnonzero(completed & valid & (labels == 0))
    for _ in range(256):
        i = int(patch_rng.choice(usable))
        y = int(patch_rng.integers(0, grids.SHAPE[0] - 256 + 1))
        x = int(patch_rng.integers(0, grids.SHAPE[1] - 256 + 1))
        om = ocean[y:y+256, x:x+256]
        if om.mean() < 0.3:
            continue
        values = data[i][y:y+256, x:x+256][om]
        values = values[np.isfinite(values)]
        if values.size:
            patch_stds.append(float(values.std() / scale))
    if not patch_stds:
        raise RuntimeError('No usable patch for sigma_data estimation')
    patch_std = float(np.median(patch_stds))
    assert np.isfinite(patch_std) and patch_std > 0
    sigma_data = patch_std
    slide = np.lib.stride_tricks.sliding_window_view
    span = (args.frames-1)*args.stride+1
    consecutive = slide(np.diff(times) == np.timedelta64(1, 'h'), span-1).all(1)
    valid_windows = slide(valid, span)[:,::args.stride].all(1) & consecutive
    windows = {}
    for k, name in enumerate(('train', 'val', 'test')):
        windows[name] = np.flatnonzero(valid_windows & slide(labels == k, span).all(1))
        assert len(windows[name]) > 0, name
    np.savez_compressed(out / 'domain.npz', ocean=ocean, geometric=geometric,
                        finite_counts=counts, train_finite_counts=train_counts, valid_frames=valid,
                        **{f'{name}_starts': starts for name, starts in windows.items()})
    norm = dict(mu=mu, scale=scale, sigma_data=sigma_data, patch_std=patch_std, unit='degC',
                source='mu/scale from all valid LLC train frames on E_prior (population std); '
                       'sigma_data = median normalized std inside 256 patches (EDM scale)')
    (out / 'norm.yaml').write_text(yaml.safe_dump(norm))
    old_p = ROOT / 'cache' / 'target_mask.npz'
    old = np.load(old_p)['ocean'].astype(bool) if old_p.exists() else None  # 仅用于新旧掩码差异统计
    gaps = np.flatnonzero(np.diff(times) != np.timedelta64(1, 'h'))
    report = dict(cache=str(cache.resolve()), shape=list(grids.SHAPE), frames=len(times),
                  sequence_frames=args.frames, stride_hours=args.stride,
                  first=str(times[0]), last=str(times[-1]), windows={k: len(v) for k,v in windows.items()},
                  geometric_pixels=int(geometric.sum()), ocean_pixels=int(ocean.sum()),
                  always_invalid_geometric=int((geometric & (counts == 0)).sum()),
                  intermittent_pixels=int((ocean & (counts < completed.sum())).sum()),
                  removed_from_old=int((old & ~ocean).sum()) if old is not None else None,
                  added_to_old=int((ocean & ~old).sum()) if old is not None else None,
                  invalid_frames=int((~valid).sum()), completed_frames=int(completed.sum()),
                  gaps=[dict(before=str(times[i]), after=str(times[i+1])) for i in gaps],
                  norm=norm, train_pixels=pixels,
                  sampled_quantiles_degC=np.quantile(np.concatenate(quantile_samples), [.01,.05,.5,.95,.99]).tolist(),
                  validity_policy='E_prior = LLC geometric ocean with any finite TRAIN value. Full scan reports validity only. Reject any frame nonfinite within E_prior.',
                  files={str(p): dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                         for p in (cache/'sst.dat', cache/'index.json',cache/'done.npy',cache/'stats.dat')},
                  hashes={str(p):digest(p) for p in (cache/'index.json', cache/'done.npy',out/'domain.npz',out/'norm.yaml')})
    (out/'manifest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
