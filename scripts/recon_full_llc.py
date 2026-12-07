"""Reconstruct full LLC test fields using the trained 12-hour fusion model."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.dataset import SSTDataset
from training.cond_edm import attach_coarse, build_model, heun_sample

spec = importlib.util.spec_from_file_location('tile_helpers', ROOT / 'scripts/recon_full.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


def main(args):
    case_id = args.sample
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    checkpoint = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    cfg = checkpoint['config']
    if not (cfg.get('stage') == 'llc' and cfg.get('fusion') and cfg.get('frames') == 12
            and cfg.get('target') == 'last' and cfg.get('center') == 'global'):
        raise ValueError('Expected a 12-frame LLC fusion checkpoint with global normalization')
    step = int(checkpoint['step'])
    ds = SSTDataset('llc', frames=12, patch=256, ratio=(0, 1), seed=20261205,
                    center='global', split=args.split, target='last', min_vis=False,
                    global_in=True, fusion=True, scale=cfg.get('norm_scale'))
    full = {}
    original_masks = ds._full_masks

    def capture_masks(start, cloud_index):
        arrays = original_masks(start, cloud_index)
        full.update(start=start, cloud_index=cloud_index, arrays=arrays)
        return arrays

    ds._full_masks = capture_masks
    sample = ds[case_id]
    truth12, valid12, visible12 = full['arrays']
    height, width = truth12.shape[-2:]
    y0, x0 = sample['yx']
    assert np.array_equal(visible12[:, y0:y0+256, x0:x0+256], sample['V'][:, 0].numpy())
    # Observations alone enter both the local and global conditioning paths.
    observed = np.where(visible12, (truth12 - ds.mu) / ds.scale, 0).astype('f4')
    assert np.all(observed[~visible12] == 0)
    net, _ = build_model(img_resolution=256, cond_channels=26,
                         sigma_data=cfg['model']['sigma_data'])
    attach_coarse(net, frames=12, share_features=cfg['share_features'])
    net.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    net = net.to(device).eval()
    global_input = sample['Gx'][None].to(device)
    with torch.no_grad():
        coarse_grid = net.coarse_net(global_input)
        coarse = F.interpolate(coarse_grid, size=(height, width), mode='bilinear',
                               align_corners=False)[0, 0].cpu().numpy() * ds.scale + ds.mu
    tiles = [(y, x) for y in helpers.tile_positions(height, 256, 128)
             for x in helpers.tile_positions(width, 256, 128)
             if valid12[-1, y:y+256, x:x+256].any()]
    total = np.zeros((height, width), dtype='f8')
    weight_sum = np.zeros_like(total)
    squared_sum = np.zeros_like(total)
    for first in range(0, len(tiles), 2):
        chunk = tiles[first:first+2]
        conditions, positions, seeds = [], [], []
        for number, (y, x) in enumerate(chunk):
            sl = (slice(y, y+256), slice(x, x+256))
            cond = np.concatenate([observed[:, sl[0], sl[1]],
                                   visible12[:, sl[0], sl[1]].astype('f4'),
                                   valid12[-1:, sl[0], sl[1]].astype('f4')])
            # Two fixed samples per patch, then their mean.
            for sample_index in range(2):
                conditions.append(cond)
                positions.append([y/height, x/width, 256/height, 256/width])
                seeds.append(1000 + case_id * 100000 + (first+number) * 97 + sample_index)
        with torch.no_grad():
            result = heun_sample(net, torch.from_numpy(np.stack(conditions)).to(device),
                                 (len(conditions), 1, 256, 256), steps=24, seed=seeds,
                                 reinject=True, frames=1, obs_ch=(11, 23),
                                 Gx=global_input.repeat(len(conditions), 1, 1, 1, 1),
                                 pos=torch.tensor(positions, device=device, dtype=torch.float32))
        result = result.reshape(len(chunk), 2, 256, 256).mean(1).cpu().numpy() * ds.scale + ds.mu
        for (y, x), prediction in zip(chunk, result):
            sl = (slice(y, y+256), slice(x, x+256))
            weight = np.outer(helpers.ramp(256, 32, y > 0, y+256 < height),
                              helpers.ramp(256, 32, x > 0, x+256 < width))
            total[sl] += prediction * weight
            squared_sum[sl] += prediction**2 * weight
            weight_sum[sl] += weight
        print(f'case {case_id}: {min(first+2,len(tiles))}/{len(tiles)} patches', flush=True)
    sea, visible, truth = valid12[-1], visible12[-1], truth12[-1]
    assert np.all(weight_sum[sea] > 0), 'uncovered sea pixels'
    recon = total / np.maximum(weight_sum, 1e-12)
    disagreement = np.sqrt(np.maximum(squared_sum / np.maximum(weight_sum, 1e-12) - recon**2, 0))
    recon[visible] = truth[visible]
    assert np.isfinite(recon[sea]).all() and np.isfinite(coarse[sea]).all()
    hole = sea & ~visible
    metadata = dict(case_id=case_id, split=args.split, step=step, checkpoint=str(Path(args.ckpt).resolve()),
                    start=str(ds.t[full['start']]), target=str(ds.t[full['start']+11]),
                    source_start_index=full['start'], cloud_index=full['cloud_index'],
                    shape=[height, width], patch=256, stride=128, sampling_steps=24, k=2,
                    patches=len(tiles), missing_fraction=float(hole.sum()/sea.sum()),
                    empty12_fraction=float((sea & ~visible12.any(0)).sum()/sea.sum()),
                    example_patch_yx=[int(y0), int(x0)])
    for name, prediction in [('diffusion', recon), ('coarse', coarse)]:
        error = prediction[hole] - truth[hole]
        metadata[name] = dict(rmse=float(np.sqrt(np.mean(error**2))),
                              mae=float(np.mean(np.abs(error))), bias=float(error.mean()),
                              max_abs_error=float(np.abs(error).max()), n=int(hole.sum()))
    np.savez_compressed(out / f'full_case{case_id}.npz', truth=truth, sea=sea, visible=visible,
                        visible12=visible12, coarse=coarse, pred=recon.astype('f4'),
                        disagreement=disagreement.astype('f4'), weight_sum=weight_sum.astype('f4'))
    (out / f'full_case{case_id}.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--sample', type=int, default=1, help='Deterministic dataset sample index')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--out', default=str(ROOT / 'outputs/reports/full_llc'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.sample < 0:
        parser.error('--sample must be nonnegative')
    main(args)
