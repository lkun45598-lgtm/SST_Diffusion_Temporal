"""拟合 JAXA 迁移用的季节校正项 Delta。

最终公式
--------
    训练（LLC 域）：A = (LLC - C_LLC) / sigma_A
    推理（JAXA 域）：T = C_LLC + sigma_A * A_hat + Delta(x, doy)

Delta 有两个来源，分开存：

1. delta_phase = C_MUR - C_LLC
   纯解析、无观测噪声。年振幅相同、相位差约 0.17 rad（~10 天）。
   这是"LLC 的季节循环比真实慢/快十天"的修正。

2. delta_jaxa = 对 (JAXA_obs - C_LLC) 的逐月均值做 5 参数谐波拟合
   额外吸收 skin/foundation 与区域偏差（实测均值 +0.44 °C）。
   注意它用的是 2015-2025 的观测，会把年代际差异一起吸收，属于评估期统计量。

只做逐月均值会丢掉月内的高频，但 Delta 本来就只承担季节尺度的确定性偏差。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.grids import jaxa_crop  # noqa: E402


def annual_basis(times):
    year = times.astype('datetime64[Y]').astype('datetime64[s]')
    t_h = (times - year).astype('timedelta64[s]').astype(np.float64) / 3600.0
    ta = 2 * np.pi * t_h / (365.25 * 24.0)
    return np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta),
                     np.sin(2 * ta), np.cos(2 * ta)], axis=1)


def list_jaxa(root, y0, y1, step_days):
    out, last = [], None
    for p in sorted(Path(root).glob('*/*/*.nc')):
        try:
            d = datetime.strptime(p.parent.parent.name + p.parent.name, '%Y%m%d')
        except ValueError:
            continue
        if not (y0 <= d.year <= y1):
            continue
        if last is not None and (d - last).days < step_days:
            continue
        last = d
        out.append((d, p))
    return out


def read_jaxa(path):
    import xarray as xr
    with xr.open_dataset(path) as d:
        v = d['sea_surface_temperature']
        if 'time' in v.dims:
            v = v.isel(time=0)
        return jaxa_crop(v).values.astype('f4') - 273.15


def _task(a):
    d, p = a
    try:
        return d, read_jaxa(p)
    except Exception as e:
        return d, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jaxa-root',
                    default='/data/sst_data/sst_missing_value_imputation/jaxa_data/jaxa_raw_data_L2')
    ap.add_argument('--llc-diag', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    ap.add_argument('--bg-dir', default=str(ROOT / 'outputs/reports/20261211_background_climatology'))
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/20261211_jaxa_background'))
    ap.add_argument('--years', default='2015-2025')
    ap.add_argument('--step-days', type=int, default=3)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    y0, y1 = (int(v) for v in a.years.split('-'))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    diag = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')
    beta_llc = diag['beta'][:5].astype('f4')
    ocean = diag['ocean'].astype(bool)
    beta_mur = np.load(Path(a.bg_dir) / 'beta_mur.npy').astype('f4')

    delta_phase = (beta_mur - beta_llc).astype('f4')
    np.save(out / 'delta_phase.npy', delta_phase)
    amp = np.sqrt(beta_llc[1] ** 2 + beta_llc[2] ** 2)
    print(f'[delta_phase] 年振幅均值 {float(np.nanmean(amp[ocean])):.3f} °C，'
          f'b0 差 {float(np.nanmean(delta_phase[0][ocean])):+.3f} °C', flush=True)

    # ---- JAXA：逐月累计 (JAXA - C_LLC)
    files = list_jaxa(a.jaxa_root, y0, y1, a.step_days)
    print(f'[delta_jaxa] 抽样 {len(files)} 个时次', flush=True)
    key = {m: i for i, m in enumerate(range(1, 13))}
    S = np.zeros((12, 701, 951), dtype='f8')
    C = np.zeros((12, 701, 951), dtype='f8')

    import multiprocessing as mp
    pool = mp.get_context('fork').Pool(a.workers)
    for i, (d, v) in enumerate(pool.imap_unordered(_task, files, chunksize=4)):
        if isinstance(v, Exception):
            continue
        X = annual_basis(np.array([np.datetime64(d, 's')]))[0]
        Cl = np.einsum('k,khw->hw', X, beta_llc)
        fin = ocean & np.isfinite(v) & np.isfinite(Cl)
        if fin.sum() == 0:
            continue
        k = key[d.month]
        S[k] += np.where(fin, v - Cl, 0.0)
        C[k] += fin
        if (i + 1) % 200 == 0:
            print(f'[delta_jaxa] {i + 1}/{len(files)}', flush=True)
    pool.close(); pool.join()

    # 用每月 15 日 0 时作为该月代表时刻，按有效像素数加权拟合 5 参数
    doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    ts = np.datetime64(f'{y0}-01-01', 's') + ((doy - 1) * 24).astype('timedelta64[h]')
    XM = annual_basis(ts.astype('datetime64[s]'))          # (12,5)
    M = np.where(C > 0, S / np.maximum(C, 1), np.nan)      # (12,701,951)
    W = C                                                  # 权重=有效样本数

    delta_jaxa = np.full((5, 701, 951), np.nan, dtype='f4')
    stat = {}
    for nm, Wm in (('weighted', W), ('unweighted', np.ones_like(W))):
        Wf = np.where(np.isfinite(M), Wm, 0.0)
        XtX = np.einsum('mk,mhw,ml->klhw', XM, Wf, XM).reshape(5, 5, -1).transpose(2, 0, 1)
        Xty = np.einsum('mk,mhw->khw', XM, np.where(np.isfinite(M), M * Wf, 0.0)).reshape(5, -1).T
        ok = Wf.sum(0).ravel() >= 30
        XtX[ok] += np.eye(5)[None] * 1e-9
        XtX[~ok] += np.eye(5)[None]
        b = np.linalg.solve(XtX, Xty[..., None])[..., 0].T
        b[:, ~ok] = np.nan
        if nm == 'weighted':
            delta_jaxa = b.reshape(5, 701, 951).astype('f4')
        stat[nm] = {'b0_mean': float(np.nanmean(b[0][ocean.ravel()])),
                    'annual_amp_mean': float(np.nanmean(
                        np.sqrt(b[1] ** 2 + b[2] ** 2)[ocean.ravel()])),
                    'pixels': int(ok.sum())}

    np.save(out / 'delta_jaxa.npy', delta_jaxa)
    res = {
        'delta_phase_b0_mean': float(np.nanmean(delta_phase[0][ocean])),
        'delta_phase_b0_std': float(np.nanstd(delta_phase[0][ocean])),
        'annual_amp_llc_mean': float(np.nanmean(amp[ocean])),
        'delta_jaxa': stat,
        'note': 'delta_phase = C_MUR - C_LLC（解析）；delta_jaxa = 对 (JAXA-C_LLC) 逐月均值的 5 参数拟合',
    }
    (out / 'delta.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
