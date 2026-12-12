"""P0c：MUR 大尺度距平对 LLC 的解释力 —— 随尺度变化。

为什么这么设计
--------------
前面的 P0（比季节循环）和 P0b（单一 0.32° 尺度比距平）都只给了一个点。
但「MUR 能不能当条件」不是一个是非题，而是**依赖尺度**的问题：

    MUR 是分析产品，越粗越可信；LLC 的涡旋是自己的模拟，越细越对不上。

所以把尺度当作自变量，一次性给出整条曲线，回答：
    「MUR 在哪个尺度以上才能解释 LLC？」

物理对齐
--------
MUR 逐日、代表基础海温（无日变化）；LLC 逐小时、带日变化。
必须先把 LLC 按日平均，否则 09:00 UTC（当地约 17:00）的日变化增温会系统性地
压低相关、拉低斜率。这一步在 P0b 里已经验证过影响不大，但口径必须正确。

输出
----
每个尺度下的：相关系数、回归斜率、LLC 距平 std、解释后残差、解释方差比例。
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
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/P0c_scale_corr'))
    ap.add_argument('--sigmas', default='8,16,32,64,128',
                    help='低通尺度（像素）；×0.02 得度数，即 0.16/0.32/0.64/1.28/2.56°')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sigmas = [float(s) for s in a.sigmas.split(',')]

    diag = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')
    beta_llc = diag['beta'][:5].astype('f8')
    ocean = diag['ocean'].astype(bool)
    C_mur = np.load(Path(a.p0_dir) / 'C_mur_doy.npy')
    m_eval = ocean & np.isfinite(C_mur).all(0)
    base = np.flatnonzero(m_eval)

    doy = np.arange(1, 367)
    t0 = np.datetime64('2001-01-01', 's')
    tt = t0 + ((doy - 1) * 24).astype('timedelta64[h]')
    hours = (tt - t0).astype('timedelta64[h]').astype('f8')
    ta = 2 * np.pi * hours / (365.25 * 24.0)
    X = np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta), np.sin(2 * ta), np.cos(2 * ta)], 1)
    C_llc = np.einsum('dk,khw->dhw', X, beta_llc).astype('f4')

    idx = json.loads((Path(a.llc_cache) / 'index.json').read_text())
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    dates = times.astype('datetime64[D]')
    src = np.memmap(Path(a.llc_cache) / 'sst.dat', dtype='f4', mode='r', shape=(len(times), 701, 951))
    doy_all = (dates - dates.astype('datetime64[Y]')).astype('i8') + 1

    files = []
    for p in sorted(Path(a.mur_root).glob('raw/*/*/*.nc')):
        try:
            d = datetime.strptime(p.parent.parent.name + p.parent.name, '%Y%m%d')
        except ValueError:
            continue
        if np.datetime64(d, 'D') < dates[0] or np.datetime64(d, 'D') > dates[-1]:
            continue
        files.append((d, p))
    print(f'[RUN] 重叠日期 {len(files)} 天，尺度 {[round(s * 0.02, 2) for s in sigmas]} 度', flush=True)

    K = len(sigmas)
    Sx = np.zeros((K, 701 * 951)); Sy = np.zeros((K, 701 * 951))
    Sxx = np.zeros((K, 701 * 951)); Syy = np.zeros((K, 701 * 951)); Sxy = np.zeros((K, 701 * 951))
    cnt = np.zeros((K, 701 * 951))
    n = 0

    for i, (d, p) in enumerate(files):
        dd = np.datetime64(d, 'D')
        ks = np.flatnonzero(dates == dd)
        if ks.size < 20:
            continue
        y = np.asarray(src[ks], dtype='f4').mean(0)          # 日平均，对齐 MUR 的基础海温
        if not np.isfinite(y[m_eval]).all():
            continue
        try:
            m = read_mur(p)
        except Exception:
            continue
        dj = min(int(doy_all[ks[ks.size // 2]]), 366) - 1
        xa_full = m - C_mur[dj]                              # 各自减自己的气候态
        ya_full = y - C_llc[dj]
        for j, sg in enumerate(sigmas):
            xa = lowpass(xa_full, m_eval, sg)[m_eval]
            ya = lowpass(ya_full, m_eval, sg)[m_eval]
            good = np.isfinite(xa) & np.isfinite(ya)
            gi = base[good]
            xg, yg = xa[good], ya[good]
            Sx[j, gi] += xg; Sy[j, gi] += yg
            Sxx[j, gi] += xg ** 2; Syy[j, gi] += yg ** 2; Sxy[j, gi] += xg * yg
            cnt[j, gi] += 1
        n += 1
        if (i + 1) % 50 == 0:
            print(f'[RUN] {i + 1}/{len(files)}  有效 {n}', flush=True)

    print(f'[DONE] 有效配对 {n} 天', flush=True)
    rows = []
    for j, sg in enumerate(sigmas):
        with np.errstate(invalid='ignore', divide='ignore'):
            c = np.maximum(cnt[j], 1)
            mx = Sx[j] / c; my = Sy[j] / c
            vx = Sxx[j] / c - mx ** 2
            vy = Syy[j] / c - my ** 2
            cxy = Sxy[j] / c - mx * my
            r = cxy / np.sqrt(np.maximum(vx * vy, 1e-12))
            slope = cxy / np.maximum(vx, 1e-12)
        valid = m_eval.ravel() & (cnt[j] > n * 0.9) & np.isfinite(r) & (vy > 0)
        rv, sv = r[valid], slope[valid]
        vyv, cxyv, vxv = vy[valid], cxy[valid], vx[valid]
        anom = float(np.sqrt(np.maximum(vyv, 0).mean()))
        resid = float(np.sqrt(np.maximum(vyv - 2 * sv * cxyv + sv ** 2 * vxv, 0).mean()))
        rows.append({
            'sigma_px': sg, 'width_deg': round(sg * 0.02, 3), 'pixels': int(valid.sum()),
            'corr_median': float(np.median(rv)), 'corr_mean': float(np.mean(rv)),
            'corr_p10': float(np.percentile(rv, 10)), 'corr_p90': float(np.percentile(rv, 90)),
            'slope_median': float(np.median(sv)),
            'llc_anom_std': anom, 'resid_std': resid,
            'explained_fraction': float(1 - (resid / anom) ** 2) if anom > 0 else 0.0,
        })

    res = {'days': int(n), 'mur_daily_llc_dailymean': True, 'rows': rows}
    (out / 'summary.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
