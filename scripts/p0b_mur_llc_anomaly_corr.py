"""P0b：MUR 大尺度距平能否预测 LLC 同期的大尺度距平。

为什么不是 P0 那个测试
----------------------
P0 比的是两边的**季节循环**，得到 0.53 °C 的差（含约 8 天相位差）。
但那个差是系统性偏差，两边各自减去自己的气候态后就会消掉。
真正决定「MUR 能不能当条件输入」的是：

    同一天，MUR 的低通**距平** 能不能预测 LLC 的低通**距平**？

三件事：
  1. 逐像素 Pearson 相关（MUR 解释了 LLC 大尺度距平的多少）
  2. 逐像素回归斜率（MUR 的距平幅度是否系统性偏小）
  3. MUR 解释后剩下的残差（模型还得自己学多少）

判据：相关系数中位数 > 0.5 且残差明显小于 LLC 距平本身。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.grids import MUR_LAT, MUR_LON  # noqa: E402


def lowpass(x, mask, sigma):
    num = gaussian_filter(np.where(mask, x, 0.0), sigma)
    den = gaussian_filter(mask.astype('f4'), sigma)
    return num / np.maximum(den, 1e-6)


def read_mur(path):
    import xarray as xr
    with xr.open_dataset(path) as d:
        v = d['analysed_sst'].isel(
            time=0,
            lat=slice(MUR_LAT[0], MUR_LAT[0] + MUR_LAT[1] * 701, MUR_LAT[1]),
            lon=slice(MUR_LON[0], MUR_LON[0] + MUR_LON[1] * 951, MUR_LON[1]),
        ).values.astype('f4')
    return v - 273.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mur-root', default='/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mur_sst')
    ap.add_argument('--p0-dir', default=str(ROOT / 'outputs/reports/P0_alignment'))
    ap.add_argument('--llc-diag', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    ap.add_argument('--llc-cache', default=str(ROOT / 'cache' / 'llc'))
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/P0b_anomaly_corr'))
    ap.add_argument('--sigma-px', type=float, default=16.0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    diag = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')
    beta_llc = diag['beta'][:5].astype('f8')
    ocean = diag['ocean'].astype(bool)
    oc = ocean.ravel()

    C_mur = np.load(Path(a.p0_dir) / 'C_mur_doy.npy')          # (366,701,951)
    m_eval = ocean & np.isfinite(C_mur).all(0)

    doy = np.arange(1, 367)
    t0 = np.datetime64('2001-01-01', 's')
    tt = t0 + ((doy - 1) * 24).astype('timedelta64[h]')
    hours = (tt - t0).astype('timedelta64[h]').astype('f8')
    ta = 2 * np.pi * hours / (365.25 * 24.0)
    X = np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta), np.sin(2 * ta), np.cos(2 * ta)], 1)
    C_llc = np.einsum('dk,khw->dhw', X, beta_llc).astype('f4')

    # 预先把两侧气候态都低通（气候态是光滑的，但口径要一致）
    print('[PREP] 低通两侧气候态', flush=True)
    Clp_m = np.stack([lowpass(C_mur[d], m_eval, a.sigma_px) for d in range(366)])
    Clp_l = np.stack([lowpass(C_llc[d], m_eval, a.sigma_px) for d in range(366)])

    idx = json.loads((Path(a.llc_cache) / 'index.json').read_text())
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    src = np.memmap(Path(a.llc_cache) / 'sst.dat', dtype='f4', mode='r', shape=(len(times), 701, 951))
    doy_all = (times.astype('datetime64[D]') - times.astype('datetime64[D]').astype('datetime64[Y]')).astype('i8') + 1

    files = []
    for p in sorted(Path(a.mur_root).glob('raw/*/*/*.nc')):
        try:
            d = datetime.strptime(p.parent.parent.name + p.parent.name, '%Y%m%d')
        except ValueError:
            continue
        if np.datetime64(d, 'D') < times[0].astype('datetime64[D]'):
            continue
        if np.datetime64(d, 'D') > times[-1].astype('datetime64[D]'):
            continue
        files.append((d, p))
    print(f'[RUN] MUR 与 LLC 重叠日期 {len(files)} 天', flush=True)

    n = 0
    base = np.flatnonzero(m_eval)          # 统一用 m_eval 索引，避免和 ocean 混用
    Sx = np.zeros(701 * 951); Sy = np.zeros(701 * 951)
    Sxx = np.zeros(701 * 951); Syy = np.zeros(701 * 951); Sxy = np.zeros(701 * 951)
    cnt = np.zeros(701 * 951)
    dates = times.astype('datetime64[D]')
    for i, (d, p) in enumerate(files):
        # MUR 是逐日、代表基础海温（无日变化）；
        # LLC 是逐小时、带日变化。必须先把 LLC 按日平均，两边物理含义才对齐，
        # 否则 09:00 UTC（当地约 17:00）的日变化增温会系统性地压低相关、拉低斜率。
        dd = np.datetime64(d, 'D')
        ks = np.flatnonzero(dates == dd)
        if ks.size < 20:
            continue
        y = np.asarray(src[ks], dtype='f4').mean(0)
        k = ks[ks.size // 2]
        if not np.isfinite(y[m_eval]).all():
            continue
        try:
            m = read_mur(p)
        except Exception:
            continue
        dj = min(doy_all[k], 366) - 1
        # 两侧各自减自己的气候态 -> 距平，再在同一掩码上低通
        xa = lowpass(m - C_mur[dj], m_eval, a.sigma_px)[m_eval]
        ya = lowpass(y - C_llc[dj], m_eval, a.sigma_px)[m_eval]
        good = np.isfinite(xa) & np.isfinite(ya)
        gi = base[good]
        xg, yg = xa[good], ya[good]
        Sx[gi] += xg; Sy[gi] += yg
        Sxx[gi] += xg ** 2; Syy[gi] += yg ** 2; Sxy[gi] += xg * yg
        cnt[gi] += 1
        n += 1
        if (i + 1) % 50 == 0:
            print(f'[RUN] {i + 1}/{len(files)}  有效 {n}', flush=True)

    print(f'[DONE] 有效配对 {n} 天', flush=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        c = np.maximum(cnt, 1)
        mx = Sx / c; my = Sy / c
        vx = Sxx / c - mx ** 2
        vy = Syy / c - my ** 2
        cxy = Sxy / c - mx * my
        r = cxy / np.sqrt(np.maximum(vx * vy, 1e-12))
        slope = cxy / np.maximum(vx, 1e-12)
    valid = m_eval.ravel() & (cnt > n * 0.9) & np.isfinite(r)
    rv = r[valid]; sv = slope[valid]
    anom_std = float(np.sqrt(np.maximum(vy[valid], 0).mean()))
    resid_std = float(np.sqrt(np.maximum(vy[valid] - 2 * sv * cxy[valid] + sv ** 2 * vx[valid], 0).mean()))

    res = {
        'days': int(n), 'sigma_px': a.sigma_px, 'width_deg': a.sigma_px * 0.02,
        'pixels': int(valid.sum()),
        'corr_median': float(np.median(rv)),
        'corr_mean': float(np.mean(rv)),
        'corr_p10': float(np.percentile(rv, 10)),
        'corr_p90': float(np.percentile(rv, 90)),
        'slope_median': float(np.median(sv)),
        'llc_anom_lp_std': anom_std,
        'resid_after_mur_std': resid_std,
        'explained_fraction': float(1 - (resid_std / anom_std) ** 2) if anom_std > 0 else 0.0,
        'pass_corr0p5': bool(np.median(rv) > 0.5),
    }
    (out / 'summary.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
