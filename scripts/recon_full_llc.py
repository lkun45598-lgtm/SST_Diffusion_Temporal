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
from training.cond_edm import attach_coarse, build_model, heun_sample, residual_base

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
    # 地形静态通道：优先读 config（新 ckpt 会记录 static_geo），旧 ckpt 才回落按首层通道数推断。
    first_conv = checkpoint['model']['model.enc.256x256_conv.weight']
    cond_channels = int(first_conv.shape[1])
    if cond_channels not in (27, 30):
        raise ValueError(f'未知的条件通道数 {cond_channels}（期望 27 或 30）')
    inferred = cond_channels == 30
    static_geo = bool(cfg.get('static_geo', inferred))
    if static_geo != inferred:
        raise ValueError(f'config.static_geo={static_geo} 与首层通道数 {cond_channels} 不一致')
    ds = SSTDataset('llc', frames=12, patch=256, ratio=(0, 1), seed=20261205,
                    center='global', split=args.split, target='last', min_vis=False,
                    global_in=True, fusion=True, scale=cfg.get('norm_scale'),
                    static_geo=static_geo)
    full = {}
    original_masks = ds._full_masks

    def capture_masks(start, cloud_index):
        arrays = original_masks(start, cloud_index)
        full.update(start=start, cloud_index=cloud_index, arrays=arrays)
        return arrays

    ds._full_masks = capture_masks
    sample = ds[case_id]
    truth12, valid12, visible12 = full['arrays']
    # 逐帧观测场（°C，不可见处 NaN）：只用于出图，不进任何计算
    obs_frames = np.where(visible12, truth12, np.nan).astype('f4')
    height, width = truth12.shape[-2:]
    y0, x0 = sample['yx']
    assert np.array_equal(visible12[:, y0:y0+256, x0:x0+256], sample['V'][:, 0].numpy())
    # Observations alone enter both the local and global conditioning paths.
    observed = np.where(visible12, (truth12 - ds.mu) / ds.scale, 0).astype('f4')
    assert np.all(observed[~visible12] == 0)
    net, _ = build_model(img_resolution=256, cond_channels=cond_channels - 1,
                         sigma_data=cfg['model']['sigma_data'])
    attach_coarse(net, frames=12, share_features=cfg['share_features'])
    net.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    net = net.to(device).eval()
    residual = bool(cfg.get('residual', False))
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
            parts = [observed[:, sl[0], sl[1]],
                     visible12[:, sl[0], sl[1]].astype('f4'),
                     valid12[-1:, sl[0], sl[1]].astype('f4')]
            if static_geo:          # 与 train.py::make_cond 同序：C 之后、背景粗场之前
                parts.append(ds.geo[:, sl[0], sl[1]])
            cond = np.concatenate(parts)
            # K 个固定样本取后验均值；K 越大采样方差越小，代价线性增长
            for sample_index in range(args.k):
                conditions.append(cond)
                positions.append([y/height, x/width, 256/height, 256/width])
                seeds.append(1000 + case_id * 100000 + (first+number) * 97 + sample_index)
        gx = global_input.repeat(len(conditions), 1, 1, 1, 1)
        pos = torch.tensor(positions, device=device, dtype=torch.float32)
        base = None
        if residual:                       # 残差：网络输出 r，重建值 x = c + r；观测也按 y-c 回填
            with torch.no_grad():
                base = residual_base(net, gx, pos, 256)
        with torch.no_grad():
            result = heun_sample(net, torch.from_numpy(np.stack(conditions)).to(device),
                                 (len(conditions), 1, 256, 256), steps=24, seed=seeds,
                                 reinject=True, frames=1, obs_ch=(11, 23), Gx=gx, pos=pos,
                                 **({"reinject_base": base} if residual else {}))
            if residual:
                result = result + base

        result = result.reshape(len(chunk), args.k, 256, 256).mean(1).cpu().numpy() * ds.scale + ds.mu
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
                    shape=[height, width], patch=256, stride=128, sampling_steps=24, k=args.k,
                    patches=len(tiles), missing_fraction=float(hole.sum()/sea.sum()),
                    empty12_fraction=float((sea & ~visible12.any(0)).sum()/sea.sum()),
                    example_patch_yx=[int(y0), int(x0)])
    # 非学习线性插值基线（Delaunay，全场约 3 s）：随 npz 一起落盘，重出图不必再算
    _spec = importlib.util.spec_from_file_location('bl', ROOT / 'scripts/baseline_interp.py')
    _bl = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_bl)
    linear = _bl.fill('linear', truth, visible, sea, fallback=ds.mu)
    for name, prediction in [('diffusion', recon), ('coarse', coarse), ('linear', linear)]:
        error = prediction[hole] - truth[hole]
        metadata[name] = dict(rmse=float(np.sqrt(np.mean(error**2))),
                              mae=float(np.mean(np.abs(error))), bias=float(error.mean()),
                              max_abs_error=float(np.abs(error).max()), n=int(hole.sum()))
    np.savez_compressed(out / f'full_case{case_id}.npz', truth=truth, sea=sea, visible=visible,
                        visible12=visible12, obs_frames=obs_frames, coarse=coarse,
                        linear=linear.astype('f4'),
                        pred=recon.astype('f4'),
                        disagreement=disagreement.astype('f4'), weight_sum=weight_sum.astype('f4'))
    (out / f'full_case{case_id}.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)

    # ---- 出图：观测 / 真值 / 扩散 / 粗场 / 误差 / 样本间分歧 ----
    if args.view == 'timeline':
        plot_timeline(metadata, obs_frames, visible12, truth, sea, recon, coarse, linear, args.k)
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from training import grids
    from training.plotstyle import (apply_paper_style, sst_cmap, err_cmap, compose, draw,
                                    gray_base, style_axes, title, annotate_metric, save_fig, fig_path)
    apply_paper_style()
    land = ~sea
    attr = f'RMSE {metadata["diffusion"]["rmse"]:.2f} °C'
    panels = [(compose(np.where(visible, truth, np.nan), sea, visible), sst_cmap(), '(a) Observation'),
              (compose(truth, sea), sst_cmap(), '(b) Truth'),
              (compose(recon, sea), sst_cmap(), f'(c) Diffusion (K={args.k})  {attr}'),
              (compose(coarse, sea), sst_cmap(), f'(d) Coarse base c  RMSE {metadata["coarse"]["rmse"]:.2f} °C')]
    emax = max(0.05, float(np.percentile(np.concatenate([
        np.abs(recon[hole] - truth[hole]), np.abs(coarse[hole] - truth[hole])]), 99)))
    panels += [(compose(np.where(hole, np.abs(recon - truth), np.nan), sea), err_cmap(), '(e) |Error| diffusion'),
               (compose(np.where(hole, np.abs(coarse - truth), np.nan), sea), err_cmap(), '(f) |Error| coarse'),
               (compose(np.where(hole, disagreement, np.nan), sea), err_cmap(), '(g) Spread (2 samples)')]
    vmin, vmax = np.percentile(truth[sea], [1, 99])
    ext = (float(grids.LON[0]), float(grids.LON[-1]), float(grids.LAT[-1]), float(grids.LAT[0]))
    ncol = len(panels)
    fig, axes = plt.subplots(1, ncol, figsize=(3.4 * ncol + 0.8, 4.8))
    im_sst = im_err = None
    for c, (field, cmap, head) in enumerate(panels):
        ax = axes[c]
        is_err = c >= 4
        gray_base(ax, land, ext)
        im = draw(ax, field, land, cmap, 0.0 if is_err else vmin, emax if is_err else vmax, ext)
        if is_err:
            im_err = im
        else:
            im_sst = im
        style_axes(ax, True, c == 0, ext, np.arange(106, 124, 3), np.arange(16, 30, 2))
        title(ax, head)
    fig.suptitle(f'{metadata["target"][:10]}  full field, cloud {metadata["missing_fraction"]:.0%} of ocean, '
                 f'{metadata["patches"]} patches (K={args.k}, 24 steps)', y=0.99, fontsize=11, fontweight='bold')
    fig.subplots_adjust(right=0.94, wspace=0.1, left=0.02, top=0.88, bottom=0.06)
    fig.colorbar(im_sst, cax=fig.add_axes([0.945, 0.55, 0.007, 0.32]), label='SST (°C)')
    fig.colorbar(im_err, cax=fig.add_axes([0.945, 0.12, 0.007, 0.32]), extend='max', label='|Error| (°C)')
    out_png = fig_path(Path(args.ckpt).resolve().parent.name, 'full',
                       f'full_case{case_id}_{metadata["target"][:10].replace("-", "")}_k{args.k}')
    save_fig(fig, out_png, also_pdf=True)
    print('写出', out_png, flush=True)


def plot_timeline(metadata, obs_frames, visible12, truth, sea, recon, coarse, linear, k):
    """整场时间线：上 2×6 = 12 个连续小时的观测掩码，下两排 真值/重建/粗场/线性插值/两条误差。

    obs_frames (T,H,W) 为 °C，不可见处 NaN。所有面板共用同一经纬度范围与同一色标。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from training import grids
    from training.plotstyle import (apply_paper_style, sst_cmap, err_cmap, compose, draw,
                                    gray_base, style_axes, title, annotate_panel, save_fig, fig_path)
    apply_paper_style()
    T = obs_frames.shape[0]
    land = ~sea
    ext = (float(grids.LON[0]), float(grids.LON[-1]), float(grids.LAT[-1]), float(grids.LAT[0]))
    lon_t = np.arange(106, 124, 3)
    lat_t = np.arange(16, 30, 2)
    vmin, vmax = np.percentile(truth[sea], [1, 99])
    hole = sea & ~visible12[-1]
    err = np.where(hole, np.abs(recon - truth), np.nan)
    err_l = np.where(hole, np.abs(linear - truth), np.nan)
    emax = max(0.05, float(np.nanpercentile(np.concatenate(
        [err[np.isfinite(err)], err_l[np.isfinite(err_l)]]), 99)))
    rmse = metadata['diffusion']['rmse']
    rmse_c = metadata['coarse']['rmse']
    rmse_l = float(np.sqrt(np.mean((linear[hole] - truth[hole]) ** 2)))

    fig = plt.figure(figsize=(6 * 3.05 + 1.0, 2 * 2.25 + 2 * 2.9 + 1.1))
    gs = fig.add_gridspec(4, 6, wspace=0.08, hspace=0.26, height_ratios=[1, 1, 1.30, 1.30],
                          left=0.045, right=0.90, top=0.925, bottom=0.04)
    lon_m = [t for t in lon_t if abs(t % 6) < 1e-6]        # 掩码格窄，经度每 6° 一格
    t0 = np.datetime64(metadata['start'][:19])
    im_sst = im_err = None
    for j in range(T):
        ax = fig.add_subplot(gs[j // 6, j % 6])
        gray_base(ax, land, ext)
        im = draw(ax, compose(obs_frames[j], sea, visible12[j]), land,
                  sst_cmap(), vmin, vmax, ext)
        style_axes(ax, j // 6 == 1, j % 6 == 0, ext,
                   lon_m if j // 6 == 1 else [], lat_t if j % 6 == 0 else [])
        if j // 6 == 1:
            ax.set_xlabel('')
        ax.tick_params(labelsize=7)
        off = j - (T - 1)
        tt = (t0 + np.timedelta64(j, 'h')).astype('datetime64[m]').astype(str)[11:16]
        title(ax, f't{off:+d} h' if off else 't (target)', f'{tt}', size=8)
        vis = 100.0 * (visible12[j] & sea).sum() / max(int(sea.sum()), 1)
        annotate_panel(ax, f'obs {vis:.0f}%', loc='upper left', fontsize=7)
        if j == T - 1:
            im_sst = im

    panels = [
        (2, 0, compose(truth, sea), sst_cmap(), vmin, vmax, '(a) Truth t'),
        (2, 1, compose(recon, sea), sst_cmap(), vmin, vmax,
         f'(b) Reconstruction (K={k})  RMSE {rmse:.2f} °C'),
        (2, 2, compose(coarse, sea), sst_cmap(), vmin, vmax,
         f'(c) Coarse base c  RMSE {rmse_c:.2f} °C'),
        (3, 0, compose(linear, sea), sst_cmap(), vmin, vmax,
         f'(d) Linear interp  RMSE {rmse_l:.2f} °C'),
        (3, 1, compose(err, sea), err_cmap(), 0.0, emax, '(e) |Error| model'),
        (3, 2, compose(err_l, sea), err_cmap(), 0.0, emax, '(f) |Error| linear'),
    ]
    for row, c, field, cmap, v0, v1, head in panels:
        ax = fig.add_subplot(gs[row, 2 * c:2 * c + 2])
        gray_base(ax, land, ext)
        im = draw(ax, field, land, cmap, v0, v1, ext)
        style_axes(ax, True, c == 0, ext, lon_t, lat_t)
        if row == 2:
            ax.set_xlabel('')          # 中间行只留刻度，避免和下一行标题相撞
        title(ax, head)
        if row == 3 and c > 0:
            im_err = im
        else:
            im_sst = im

    fig.text(0.045, 0.972,
             f'{metadata["target"][:10]}  full field, cloud {metadata["missing_fraction"]:.0%} of ocean '
             f'(K={k}, {metadata["patches"]} patches)',
             fontsize=11, fontweight='bold', family='DejaVu Sans', ha='left', va='center')
    fig.colorbar(im_sst, cax=fig.add_axes([0.915, 0.31, 0.010, 0.24])).set_label('SST (°C)', fontweight='bold')
    fig.colorbar(im_err, cax=fig.add_axes([0.915, 0.05, 0.010, 0.24]), extend='max').set_label('|Error| (°C)', fontweight='bold')
    run = Path(metadata['checkpoint']).resolve().parent.name
    out_png = fig_path(run, 'timeline',
                       f'full_case{metadata["case_id"]}_{metadata["target"][:10].replace("-", "")}_k{k}')
    save_fig(fig, out_png, also_pdf=True)
    print('写出', out_png, flush=True)


def replot(npz_path, k=None):
    """从已存的 full_case*.npz 重新出时间线图（不重跑推理）。

    旧 npz 没有 obs_frames，就用 meta 里的 start/cloud_index 重取整场 12 帧（只读 memmap）。
    """
    npz_path = Path(npz_path)
    z = np.load(npz_path)
    meta = json.loads(npz_path.with_suffix('.json').read_text())
    truth, sea, visible = z['truth'], z['sea'], z['visible']
    if 'obs_frames' in z:
        obs = z['obs_frames']
    else:
        ds = SSTDataset('llc', frames=12, patch=256, ratio=(0, 1), seed=20261205,
                        center='global', split=meta['split'], target='last', min_vis=False,
                        global_in=True, fusion=True)
        truth12, _, visible12 = ds._full_masks(meta['source_start_index'], meta['cloud_index'])
        obs = np.where(visible12, truth12, np.nan).astype('f4')
    if 'linear' in z:                       # 新 npz 直接读；旧 npz 现算（全场约 3 s）
        linear = z['linear']
    else:
        _spec = importlib.util.spec_from_file_location('bl', ROOT / 'scripts/baseline_interp.py')
        _bl = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_bl)
        linear = _bl.fill('linear', truth, visible, sea, fallback=float(np.nanmean(truth[sea])))
    if 'coarse' not in meta:                # 旧 metadata 缺粗场指标时补上
        hole = sea & ~visible
        err = z['coarse'][hole] - truth[hole]
        meta['coarse'] = dict(rmse=float(np.sqrt(np.mean(err**2))), n=int(hole.sum()))
    plot_timeline(meta, obs, z['visible12'], truth, sea, z['pred'], z['coarse'], linear,
                  k or meta.get('k', 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', help='训练 checkpoint（--replot 时不需要）')
    parser.add_argument('--sample', type=int, default=1, help='Deterministic dataset sample index')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--out', default=str(ROOT / 'outputs/reports/full_llc'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--k', type=int, default=2, help='每个 patch 的采样数，取后验均值')
    parser.add_argument('--view', choices=['full', 'timeline'], default='full',
                        help='full = 单行多面板（默认）；timeline = 12 帧掩码 + 真值/重建/误差')
    parser.add_argument('--replot', default='', help='只用已存的 npz 重出 timeline 图，不跑推理')
    args = parser.parse_args()
    if args.replot:
        replot(args.replot, args.k)
    else:
        if not args.ckpt:
            parser.error('--ckpt is required unless --replot is given')
        if args.sample < 0:
            parser.error('--sample must be nonnegative')
        main(args)
