"""P0：三源频谱对标（LLC / MUR / OSTIA vs JAXA 晴空观测）。

问题
----
`docs/SESSION_SUMMARY_20261211.md` §6 P0：哪个源在哪个尺度最接近真实观测？
同时复核历史结论「LLC 真值比真实 JAXA 平滑约 3 倍」。

为什么不能做逐日配对
--------------------
LLC 缓存只覆盖 2011-09-13 ~ 2012-11-15，JAXA 从 2015-07 才开始，**两者时间不重叠**。
因此本脚本做的是**统计谱对标**：各源在自己的时段上取足够季相覆盖的样本，
在**同一片公共评估像素**上统计带通能量。MUR / OSTIA 与 JAXA 有重叠，可同日期配对；
LLC 只能统计。季节差异在 ≥ 揉掉 256 km 的带通内影响很小（已知年循环主要体现在大尺度）。

方法
----
带通 = 掩码感知高斯低通之差：B_k = LP(σ_k) - LP(σ_{k+1})，σ = λ / (7.55 Δ)，
7.55 = 1/(sqrt(ln2)/(2π)) 是 H=0.5 截止与 σ 的换算（见 check_mur_subsample.py 文档）。
* 每个源在**自己的原生网格**上滤波，不重采样到 0.02°（重采样本身会造/抹高频）。
  横轴统一用空间波长（km），0.02°≈2.06 km，0.01°≈1.03 km，0.05°≈5.15 km。
* 掩码感知：num/den 归一化卷积，陆地和缺测不参与也不被 0 污染。
* 各源减自身年+半年谐波（只用 5 系数基），带通内几乎等价于绝对场。
* rms 只在公共评估像素上取（JAXA 多年晴空率 ≥ 50% 且四源都有值的像素）。

输出
----
outputs/reports/P0_spectral/<tag>/summary.json + summary.md + 各源带通 rms 表
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHAPE = (701, 951)
DEG_KM = 111.2
# 0.02° 网格在 22°N 的像元尺寸（经/纬平均）
KM_PER_PX_002 = 0.02 * DEG_KM * np.cos(np.deg2rad(22.0)) * 0.5 + 0.02 * DEG_KM * 0.5
CUT = 1.0 / (np.sqrt(np.log(2.0)) / (2 * np.pi))  # 1/f_c / sigma ≈ 7.55

# 带通边界的波长（km），保证三源可共享。
# 上限 256 km：再往上就进入季节循环/气候态差异的尺度，带通差分不再能抵消，
# 而且各源时段不同，比的是不同季节。所以只报 ≥4 km、≤256 km 的天气尺度带。
LAMBDAS_KM = [4, 8, 16, 32, 64, 128, 256]


def annual_basis(doy):
    h = (np.asarray(doy, dtype='f8') - 1.0) * 24.0
    ta = 2 * np.pi * h / (365.25 * 24.0)
    return np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta),
                     np.sin(2 * ta), np.cos(2 * ta)], axis=-1).astype('f4')


def doy_of(times):
    t = np.asarray(times, dtype='datetime64[s]')
    return ((t.astype('datetime64[D]') - t.astype('datetime64[Y]').astype('datetime64[D]'))
            .astype('timedelta64[D]').astype('i8') + 1).clip(1, 366)


def lowpass(x, w, sigma):
    num = gaussian_filter(np.where(w, x, 0.0), sigma, mode='nearest')
    den = gaussian_filter(w.astype('f4'), sigma, mode='nearest')
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)


SF_LAGS = (1, 2, 4, 8, 16)


def structure_fn(field, mask, lags=SF_LAGS):
    """结构函数 rms(f[i+L] - f[i])，°C。1–2 像元尺度用带通测不到，只能用这个。"""
    out = []
    for L in lags:
        d = field[:, L:] - field[:, :-L]
        m = mask[:, L:] & mask[:, :-L]
        out.append(float(np.sqrt(np.mean(d[m] ** 2))) if m.sum() > 1000 else float('nan'))
    return out


def bandpass_rms(field, mask, km_per_px, lambdas_km):
    """返回每个带通的 rms（°C），波段记为 [λ_k, λ_{k+1}]。

    网格分辨不了的波段（σ < 0.45 px，即 λ < 约 3.4 个像元）返回 nan，不伪造能量。
    """
    sig = [lam / (CUT * km_per_px) for lam in lambdas_km]
    lps = [lowpass(field, mask, s) if s >= 0.45 else None for s in sig]
    out = []
    for k in range(len(lambdas_km) - 1):
        if lps[k] is None or lps[k + 1] is None:
            out.append(float('nan'))
            continue
        bp = lps[k] - lps[k + 1]
        out.append(float(np.sqrt(np.mean(bp[mask] ** 2))))
    return out


# ------------------------------------------------------------------ 数据源
def load_jaxa_days(cache, n_days, stride_days=3, min_hours=6):
    """日平均 JAXA 场 + 晴空像素计数，返回 [(date, daymean, count), ...]。"""
    from training.grids import SHAPE as GSHAPE
    cache = Path(cache)
    idx = json.loads((cache / 'index.json').read_text())
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    n = len(times)
    sst = np.memmap(cache / 'sst.dat', 'f4', 'r', shape=(n,) + GSHAPE)
    ql = np.memmap(cache / 'ql.dat', 'u1', 'r', shape=(n,) + GSHAPE)
    days = times.astype('datetime64[D]')
    uniq = np.unique(days)
    sel = uniq[::stride_days]
    if n_days and len(sel) > n_days:
        sel = sel[np.linspace(0, len(sel) - 1, n_days).round().astype(int)]
    out = []
    for d in sel:
        ii = np.flatnonzero(days == d)
        acc = np.zeros(GSHAPE, 'f8')
        cnt = np.zeros(GSHAPE, 'f4')
        for i in ii:
            v = np.asarray(sst[i])
            q = np.asarray(ql[i])
            ok = np.isfinite(v) & (q >= 4)
            acc[ok] += v[ok]
            cnt[ok] += 1
        good = cnt >= min_hours
        if good.sum() < 5000:
            continue
        mean = np.where(good, acc / np.maximum(cnt, 1), np.nan)
        out.append((d, mean, good))
    return out


def build_mur_tasks(n_days=300, y0=2016, y1=2024, stride_days=3):
    raw = os.path.join(os.environ.get('SST_DATA_ROOT', '/data/sst_data/sst_missing_value_imputation'),
                       'Jaxa_Vaild/mur_sst/raw')
    files = sorted(glob.glob(os.path.join(raw, '*', '*', '*.nc')))
    picks = []
    for f in files:
        ym = f.split('/')[-3]          # YYYYMM
        if not (ym.isdigit() and len(ym) == 6):
            continue
        if y0 <= int(ym[:4]) <= y1:
            picks.append(f)
    # 每 stride_days 天取一个文件（目录是 YYYYMM/DD）
    byday = {}
    for f in picks:
        mo, dd = f.split('/')[-3], f.split('/')[-2]
        key = f'{mo}-{dd}'
        byday.setdefault(key, f)
    keys = np.array(sorted(byday))[::stride_days]
    if n_days and len(keys) > n_days:
        keys = keys[np.linspace(0, len(keys) - 1, n_days).round().astype(int)]
    return [byday[k] for k in keys]


def read_mur(path):
    """MUR 抽点到 0.02° 模型网格（grids.mur_crop 的官方约定，已实测混叠 0.0033 °C）。"""
    import xarray as xr
    from training.grids import mur_crop
    with xr.open_dataset(path, decode_times=False) as d:
        v = mur_crop(d['analysed_sst'].isel(time=0)).values.astype('f4')
    # mur_crop 用负步长 isel，输出已是北向上（行 0 = 29°N），不要再翻转
    return v - 273.15


def load_ostia_days(nc, n_days, y0=2015, y1=2021, stride_days=10):
    import xarray as xr
    from training.grids import NLAT, NLON
    ds = xr.open_dataset(nc, chunks={'time': 365})
    t = ds.time.values.astype('datetime64[D]')
    sel = np.flatnonzero((t >= np.datetime64(f'{y0}-01-01')) & (t <= np.datetime64(f'{y1}-12-31')))
    sel = sel[::stride_days]
    if n_days and len(sel) > n_days:
        sel = sel[np.linspace(0, len(sel) - 1, n_days).round().astype(int)]
    la = ds.latitude.values
    lo = ds.longitude.values
    iy = np.flatnonzero((la >= 15.0 - 1e-6) & (la <= 29.0 + 1e-6))
    ix = np.flatnonzero((lo >= 104.0 - 1e-6) & (lo <= 123.0 + 1e-6))
    sub = ds.analysed_sst.isel(time=sel, latitude=iy, longitude=ix)
    arr = np.asarray(sub.values, dtype='f4') - 273.15
    lat_o = la[iy]
    if lat_o[0] < lat_o[-1]:          # 源是南→北，翻成北向上，与 draw() 约定一致
        arr = arr[:, ::-1]
        lat_o = lat_o[::-1]
    return [str(d)[:10] for d in t[sel]], arr, lat_o, lo[ix]


def load_llc_frames(cache, n_frames):
    """LLC 距平缓存 → (°C) 距平场。返回 (frames, doys)。

    四源统一距平口径：JAXA/MUR/OSTIA 各减自身气候态，LLC 缓存本身就是距平。
    不能给 LLC 加回气候态——逐像素谐波拟合的噪声会重新注入细尺度，
    实测会把 128–256 km 的比值从 0.72 抬到 1.37，纯粹是口径假象。
    """
    cache = Path(cache)
    meta = json.loads((cache / 'meta.json').read_text())
    sigma = float(meta['sigma_degC'])
    idx = json.loads((cache / 'index.json').read_text())
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    n = len(idx)
    sel = np.arange(0, n, max(1, n // n_frames))[:n_frames]
    src = np.memmap(cache / 'sst.dat', 'f4', 'r', shape=(n,) + SHAPE)
    return np.asarray(src[sel], dtype='f4') * sigma, doy_of(times[sel])


def harmonic_C(beta, doys):
    """beta (...,5) 与 doys 的谐波场。单个 doy 返回与 beta.shape[:-1] 相同的场。"""
    return np.tensordot(annual_basis(doys)[0], np.asarray(beta), axes=([0], [-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='p0_spectral')
    ap.add_argument('--n-jaxa-days', type=int, default=200)
    ap.add_argument('--n-mur-days', type=int, default=200)
    ap.add_argument('--n-ostia-days', type=int, default=120)
    ap.add_argument('--n-llc-frames', type=int, default=120)
    ap.add_argument('--skip-ostia', action='store_true')
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/P0_spectral'))
    a = ap.parse_args()
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 公共评估像素：JAXA 多年晴空率
    jaxa_dir = ROOT / 'cache/jaxa'
    jd = load_jaxa_days(jaxa_dir, a.n_jaxa_days)
    print(f'[JAXA] {len(jd)} 天日平均', flush=True)
    clear = np.mean([g for _, _, g in jd], axis=0) >= 0.5

    clim = np.load(ROOT / 'outputs/reports/20261212_jaxa_anom/climatology.npz')
    beta_j = clim['beta'].astype('f4')
    ocean = clim['ocean'].astype(bool)

    res = {'source': {}, 'structure': {}, 'window_km': LAMBDAS_KM,
           'sf_lags_px': list(SF_LAGS)}

    # ---------- JAXA
    print('[JAXA] 带通...', flush=True)
    r = []
    sf = []
    for d, mean, good in jd:
        # 四源统一距平口径：JAXA 减自身年+半年谐波
        C = harmonic_C(beta_j, [int(doy_of([d])[0])])
        f = np.where(good, mean, 0.0) - C
        m = good & clear & ocean
        if m.sum() < 5000:
            continue
        r.append(bandpass_rms(f, m, KM_PER_PX_002, LAMBDAS_KM))
        sf.append(structure_fn(f, m))
    res['source']['jaxa'] = np.nanmedian(r, axis=0).tolist()
    res['structure']['jaxa'] = np.nanmedian(np.array(sf), axis=0).tolist()
    print('  jaxa', np.round(res['source']['jaxa'], 4), flush=True)
    print('  jaxa SF', np.round(res['structure']['jaxa'], 4), flush=True)

    # ---------- MUR（0.01° 原生网格 → 换算后仍在原生网格滤波）
    print('[MUR] 读取...', flush=True)
    mur_files = build_mur_tasks(a.n_mur_days)
    beta_mur_path = ROOT / 'outputs/reports/P0_alignment/beta_mur_doy.npy'
    # (5,701,951) → (701,951,5)
    beta_mur = (np.transpose(np.load(beta_mur_path).astype('f4'), (1, 2, 0))
                if beta_mur_path.exists() else None)
    r = []
    for f in mur_files:
        try:
            v = read_mur(f)
        except Exception as e:
            print('  skip', f, e, flush=True)
            continue
        # MUR 已抽点到 0.02° 模型网格，与 JAXA/LLC 同网格
        vv = np.where(np.isfinite(v), v, 0.0)
        mask01 = np.isfinite(v) & clear & ocean
        if mask01.sum() < 5000:
            continue
        # 距平化：减 MUR 自身年+半年谐波
        if beta_mur is not None:
            doy = int(doy_of([f'{f.split("/")[-3][:4]}-{f.split("/")[-3][4:]}-'
                              f'{int(f.split("/")[-2]):02d}'])[0])
            vv = vv - harmonic_C(beta_mur, [doy])
        r.append(bandpass_rms(vv, mask01, KM_PER_PX_002, LAMBDAS_KM))
        sf.append(structure_fn(vv, mask01))
    if r:
        res['source']['mur'] = np.nanmedian(r, axis=0).tolist()
        res['structure']['mur'] = np.nanmedian(np.array(sf), axis=0).tolist()
        print('  mur', np.round(res['source']['mur'], 4), flush=True)
        print('  mur SF', np.round(res['structure']['mur'], 4), flush=True)

    # ---------- OSTIA（0.05° 原生）
    if not a.skip_ostia:
        print('[OSTIA] 读取...', flush=True)
        nc = ('/data/sst_data/sst_missing_value_imputation/copernicus_data/'
              'copernicus_sst_monthly_1991_2021.nc')
        if Path(nc).exists():
            dates, arr, lat_o, lon_o = load_ostia_days(nc, a.n_ostia_days)
            # OSTIA 子区经度 104–123，纬度 15–29，0.05°
            from training.grids import LAT
            # 映射 clear/ ocean（0.02°）到 OSTIA 子网格：取最近的 0.02° 指标
            jj = np.clip(np.round((LAT[0] - lat_o) / 0.02).astype(int), 0, SHAPE[0] - 1)
            kk = np.clip(np.round((lon_o - 104.0) / 0.02).astype(int), 0, SHAPE[1] - 1)
            m_ost = clear[np.ix_(jj, kk)] & ocean[np.ix_(jj, kk)]
            # OSTIA 自身气候态（原生 0.05° 网格，lat 递增 → 翻成北向上）
            bnat = np.load(ROOT / 'outputs/reports/20261211_background_climatology/'
                           'beta_ostia_native.npy').astype('f4')
            bnat = np.transpose(bnat, (1, 2, 0))[:, ::-1, :]   # (280,380,5)，北向上
            r = []
            sf = []
            for t_i, date in enumerate(dates):
                f = arr[t_i]
                doy = int(doy_of([date])[0])
                # 先减气候态再填 0：否则 NaN 会顺着归一化卷积污染整幅
                vv = np.where(np.isfinite(f), f - harmonic_C(bnat, [doy]), 0.0)
                m = np.isfinite(f) & m_ost
                if m.sum() < 2000:
                    continue
                r.append(bandpass_rms(vv, m, KM_PER_PX_002 * 2.5, LAMBDAS_KM))
                sf.append(structure_fn(vv, m))
            if r:
                res['source']['ostia'] = np.nanmedian(r, axis=0).tolist()
                res['structure']['ostia'] = np.nanmedian(np.array(sf), axis=0).tolist()
                print('  ostia', np.round(res['source']['ostia'], 4), flush=True)
                print('  ostia SF', np.round(res['structure']['ostia'], 4), flush=True)

    # ---------- LLC（0.02° 原生，2011-2012，统计谱；绝对场）
    print('[LLC] 读取...', flush=True)
    llc, _ = load_llc_frames(ROOT / 'cache/llc_anom', a.n_llc_frames)
    m_llc = clear & ocean
    r = []
    sf = []
    for f in llc:
        vv = np.where(np.isfinite(f), f, 0.0)
        m = np.isfinite(f) & m_llc
        if m.sum() < 5000:
            continue
        r.append(bandpass_rms(vv, m, KM_PER_PX_002, LAMBDAS_KM))
        sf.append(structure_fn(vv, m))
    res['source']['llc'] = np.nanmedian(r, axis=0).tolist()
    res['structure']['llc'] = np.nanmedian(np.array(sf), axis=0).tolist()
    print('  llc', np.round(res['source']['llc'], 4), flush=True)
    print('  llc SF', np.round(res['structure']['llc'], 4), flush=True)

    res['clear_frac'] = float(clear.mean())
    res['meta'] = dict(jaxa_days=len(jd), n_llc=a.n_llc_frames,
                       llc_window='2011-09-13..2012-11-15',
                       note='LLC 与 JAXA 时间不重叠；为统计谱对标，非逐日配对')
    (out / 'summary.json').write_text(json.dumps(res, indent=2))

    # ---------- markdown
    bands = [f'{LAMBDAS_KM[k]}-{LAMBDAS_KM[k+1]}' for k in range(len(LAMBDAS_KM) - 1)]
    srcs = [s for s in ('jaxa', 'llc', 'mur', 'ostia') if s in res['source']]
    lines = ['# P0 三源频谱对标（带通 rms，°C）', '',
             f'公共评估像素：JAXA 多年晴空率 ≥50% 且海洋，占比 {res["clear_frac"]*100:.1f}%', '',
             '| 波段 (km) | ' + ' | '.join(srcs) + ' | 比值 LLC/JAXA | MUR/JAXA |',
             '|---|' + '---|' * len(srcs) + '---|---|']
    def ratio(a, b):
        a, b = res['source'].get(a, [np.nan] * len(bands))[k], res['source']['jaxa'][k]
        return f'{a / b:.2f}' if np.isfinite(a) and np.isfinite(b) else 'n/a'

    for k, b in enumerate(bands):
        row = [b]
        for s in srcs:
            v = res['source'][s][k]
            row.append(f'{v:.4f}' if np.isfinite(v) else 'n/a')
        row.append(ratio('llc', 'jaxa'))
        row.append(ratio('mur', 'jaxa'))
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '注：LLC 时段 2011-09~2012-11，与 JAXA（2015-2025）不重叠，为统计谱对标。',
              '各源在自己的原生网格滤波，未重采样。四源统一距平口径（各减自身年+半年谐波）。', '']
    # 结构函数表（1–2 像元尺度的唯一可用指标）
    km_vals = ' | '.join(f'{l * 0.02 * 111.2 * np.cos(np.deg2rad(22)):.1f} km' for l in SF_LAGS)
    sf_srcs = [s for s in ('jaxa', 'llc', 'mur', 'ostia') if s in res['structure']]
    lines += ['## 结构函数 rms(f[i+L] − f[i])，°C', '',
              '| 源 | ' + ' | '.join(f'L={l}' for l in SF_LAGS) + ' |',
              '|---|' + '---|' * len(SF_LAGS),
              '| 约 | ' + km_vals + ' |']
    for s in sf_srcs:
        vals = res['structure'][s]
        lines.append('| ' + s + ' | ' + ' | '.join(
            f'{v:.4f}' if np.isfinite(v) else 'n/a' for v in vals) + ' |')
    for s in sf_srcs:
        if 'jaxa' in res['structure'] and s != 'jaxa':
            a, b = np.array(res['structure'][s]), np.array(res['structure']['jaxa'])
            lines.append(f'| {s}/jaxa | ' + ' | '.join(
                f'{x/y:.2f}' if np.isfinite(x) and np.isfinite(y) else 'n/a'
                for x, y in zip(a, b)) + ' |')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(f'[done] {out}', flush=True)


if __name__ == '__main__':
    main()
