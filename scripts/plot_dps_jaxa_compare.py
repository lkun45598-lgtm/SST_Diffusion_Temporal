"""真实 JAXA 场景的 DPS 结果可视化（无真值，用 MUR 与 LLC 气候态做参照）。

面板：JAXA 观测 / MUR / LLC 气候态 / 先验 / DPS / DPS − MUR（仅洞内）。
按项目绘图规范：RdYlBu_r 共用色标、陆地 tan、缺失灰、北向上、两行粗体标题。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fields', required=True)
    ap.add_argument('--input', required=True, help='real_jaxa_mur_input.npz（要 mur 字段）')
    ap.add_argument('--clim', required=True)
    ap.add_argument('--target-time', required=True)
    ap.add_argument('--run', default='20261212_llc_uncond_anom_tile_s1c')
    ap.add_argument('--stem', default='dps_jaxa_compare')
    a = ap.parse_args()

    z = np.load(a.fields)
    zin = np.load(a.input, allow_pickle=True)
    E = z['E'].astype(bool)
    obs = z['observed'].astype('f4')
    val = z['valid'].astype(bool)
    cur = z['current'].astype('f4')
    prior = z['prior'].astype('f4')
    mur = zin['mur'].astype('f4')
    land = ~E
    hole = E & ~val

    zc = np.load(a.clim)
    beta = zc['beta'].astype('f4')
    # 兼容两种布局：LLC (5,701,951) 与 JAXA (701,951,5)
    if beta.shape[0] == 5:
        beta = np.transpose(beta[:5], (1, 2, 0))
    else:
        beta = beta[..., :5]
    from training.jaxa_anom_dataset import annual_basis
    t = np.datetime64(a.target_time)
    doy = int((t.astype('datetime64[D]') - t.astype('datetime64[Y]').astype('datetime64[D]')
               ).astype('timedelta64[D]').astype('i8') + 1)
    C = np.tensordot(annual_basis(np.array([doy]))[0], beta, axes=([0], [-1])).astype('f4')

    # 色标范围：观测与 MUR 的联合分位
    ref = np.concatenate([obs[val], mur[E], prior[E], cur[E]])
    ref = ref[np.isfinite(ref)]
    vmin, vmax = np.nanpercentile(ref, [1, 99])
    d = np.abs(cur - mur)[hole]
    d = d[np.isfinite(d)]
    dmax = float(np.percentile(d, 99)) if d.size else 1.0

    panels = [
        ('(a) JAXA observations', ps.compose(obs, E, val)),
        ('(b) MUR analysis', ps.compose(mur, E)),
        ('(c) LLC climatology', ps.compose(C, E)),
        ('(d) Prior sample', ps.compose(prior, E)),
        ('(e) DPS reconstruction', ps.compose(cur, E)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2))
    fig.subplots_adjust(left=0.05, right=0.86, top=0.90, bottom=0.07, wspace=0.16, hspace=0.30)
    axes = axes.ravel()
    ims = []
    for k, (ttl, f) in enumerate(panels):
        ax = axes[k]
        ps.gray_base(ax, land)
        ims.append(ps.draw(ax, f, land, ps.sst_cmap(), vmin, vmax))
        ps.style_axes(ax, bottom=(k >= 3), left=(k % 3 == 0))
        ps.title(ax, ttl, a.target_time.replace('T', ' ')[:16])
        if k == 4:
            ps.annotate_metric(ax, [f'Obs coverage {100*val.sum()/E.sum():.1f}%',
                                    f'Hole pixels {int(hole.sum()):,}'])

    ax = axes[5]
    ps.gray_base(ax, land)
    diff = ps.compose(cur - mur, E & hole)
    ime = ps.draw(ax, diff, land, ps.err_cmap(), 0, dmax)
    ps.style_axes(ax, bottom=True, left=False)
    ps.title(ax, '(f) DPS − MUR (hole only)')
    dd = (cur - mur)[hole]
    dd = dd[np.isfinite(dd)]
    ps.annotate_metric(ax, [f'RMS {np.sqrt(np.mean(dd**2)):.3f} °C',
                            f'bias {np.mean(dd):+.3f} °C'])

    cax1 = fig.add_axes([0.875, 0.20, 0.013, 0.62])
    cb = fig.colorbar(ims[0], cax=cax1)
    cb.set_label('SST (°C)', fontsize=ps.FS['cbar_label'])
    cb.ax.tick_params(labelsize=ps.FS['cbar_tick'])
    cax2 = fig.add_axes([0.94, 0.20, 0.011, 0.62])
    cb2 = fig.colorbar(ime, cax=cax2)
    cb2.set_label('Difference (°C)', fontsize=ps.FS['cbar_label'] - 1)
    cb2.ax.tick_params(labelsize=ps.FS['cbar_tick'] - 1)
    fig.suptitle('Real JAXA observation: unconditional prior and full-field DPS (no ground truth under cloud)',
                 fontsize=ps.FS['title'] + 1, fontweight='bold', y=0.995)

    out = ps.fig_path(a.run, 'full', a.stem)
    ps.save_fig(fig, out)
    print(out)


if __name__ == '__main__':
    main()
