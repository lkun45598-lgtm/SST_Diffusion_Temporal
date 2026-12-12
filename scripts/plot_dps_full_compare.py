"""全场 DPS 结果可视化：真值 / 观测 / 气候态 / 先验 / DPS / 误差。

读 dps_full_single.py 落盘的 fields.npz，按项目绘图规范（plotstyle）出图：
RdYlBu_r 共用色标、陆地 tan、缺失灰、最近邻、北向上、两行粗体标题、右侧共用 colorbar。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import plotstyle as ps, grids


def rmse(x, m):
    return float(np.sqrt(np.mean((x[m]) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fields', required=True, help='dps_full_single.py 输出的 fields.npz')
    ap.add_argument('--truth', required=True, help='真值 .npy（3D 取最后一帧）')
    ap.add_argument('--clim', required=True, help='climatology_harmonics.npz')
    ap.add_argument('--target-time', required=True)
    ap.add_argument('--run', default='20261212_llc_uncond_anom_tile_s1c')
    ap.add_argument('--stem', default='dps_full_compare')
    ap.add_argument('--step', type=float, default=0.5)
    a = ap.parse_args()


    z = np.load(a.fields)
    E = z['E'].astype(bool)
    obs = z['observed'].astype('f4')
    val = z['valid'].astype(bool)
    cur = z['current'].astype('f4')
    prior = z['prior'].astype('f4')
    land = ~E
    hole = E & ~val

    tr = np.load(a.truth).astype('f4')
    truth = tr[-1] if tr.ndim == 3 else tr

    zc = np.load(a.clim)
    beta = np.transpose(zc['beta'][:5].astype('f4'), (1, 2, 0))
    from training.jaxa_anom_dataset import annual_basis
    t = np.datetime64(a.target_time)
    doy = int((t.astype('datetime64[D]') - t.astype('datetime64[Y]').astype('datetime64[D]')
               ).astype('timedelta64[D]').astype('i8') + 1)
    C = np.tensordot(annual_basis(np.array([doy]))[0], beta, axes=([0], [-1])).astype('f4')

    vmin, vmax = np.percentile(truth[E], [1, 99])
    emax = float(np.percentile(np.abs(cur - truth)[hole], 99)) if hole.any() else 1.0

    ocean = E
    panels = [
        ('(a) LLC truth', ps.compose(truth, ocean)),
        ('(b) Observations', ps.compose(obs, ocean, val)),
        ('(c) Climatology fill', ps.compose(C, ocean)),
        ('(d) Prior sample', ps.compose(prior, ocean)),
        ('(e) DPS reconstruction', ps.compose(cur, ocean)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2))
    fig.subplots_adjust(left=0.05, right=0.86, top=0.90, bottom=0.07, wspace=0.16, hspace=0.30)
    axes = axes.ravel()
    ims = []
    for k, (ttl, f) in enumerate(panels):
        ax = axes[k]
        ps.gray_base(ax, land)
        im = ps.draw(ax, f, land, ps.sst_cmap(), vmin, vmax)
        ims.append(im)
        ps.style_axes(ax, bottom=(k >= 3), left=(k % 3 == 0))
        ps.title(ax, ttl, a.target_time.replace('T', ' ').replace(':00:00', 'h'))
        if k == 4:
            ps.annotate_metric(ax, [f'Hole RMSE {rmse(cur - truth, hole):.3f} °C',
                                    f'Hole pixels {int(hole.sum()):,}'])
        if k == 3:
            ps.annotate_metric(ax, [f'Hole RMSE {rmse(prior - truth, hole):.3f} °C'])

    ax = axes[5]
    ps.gray_base(ax, land)
    err = ps.compose(cur - truth, ocean & hole)
    ime = ps.draw(ax, err, land, ps.err_cmap(), 0, emax)
    ps.style_axes(ax, bottom=True, left=False)
    ps.title(ax, '(f) DPS − truth (hole only)')
    ps.annotate_metric(ax, [f'RMSE {rmse(cur - truth, hole):.3f} °C',
                            f'bias {np.mean((cur - truth)[hole]):+.3f} °C'])

    cax1 = fig.add_axes([0.875, 0.20, 0.013, 0.62])
    cb = fig.colorbar(ims[0], cax=cax1)
    cb.set_label('SST (°C)', fontsize=ps.FS['cbar_label'])
    cb.ax.tick_params(labelsize=ps.FS['cbar_tick'])
    cax2 = fig.add_axes([0.94, 0.20, 0.011, 0.62])
    cb2 = fig.colorbar(ime, cax=cax2)
    cb2.set_label('Error (°C)', fontsize=ps.FS['cbar_label'] - 1)
    cb2.ax.tick_params(labelsize=ps.FS['cbar_tick'] - 1)
    fig.suptitle('LLC truth with real JAXA cloud mask: unconditional prior and full-field DPS',
                 fontsize=ps.FS['title'] + 1, fontweight='bold', y=0.995)

    out = ps.fig_path(a.run, 'full', a.stem)
    ps.save_fig(fig, out)
    print(out)


if __name__ == '__main__':
    main()
