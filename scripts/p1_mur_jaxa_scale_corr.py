"""P-1：MUR ↔ JAXA 多尺度距平相关（决定 MUR 条件输入路线生死）。

为什么必须测 MUR↔JAXA 而不是复用 P0c
------------------------------------
P0c 测的是 MUR↔LLC，而 LLC 是自由运行的模拟，两边的天气实现本来就不是同一次。
相关低可能只说明「两个独立实现对不上」，不说明「MUR 没信息」。
只有 MUR 与**真实观测**（JAXA 晴空像素）在同期、同尺度上对得上，MUR 当条件输入才成立。

设计
----
* 只在 JAXA 晴空像素上比较，避免 MUR 的插值把云下也算进相关。
* 两边都对齐到「日平均」：MUR 是逐日 foundation SST，JAXA 逐小时，按日平均降采样。
* 各自减自己的季节循环：MUR 用 C_mur_doy（P0_alignment 已拟合），
  JAXA 用本脚本从日平均场逐像素逐月均值估计（有循环性，见报告说明）。
* 尺度用掩码感知高斯低通（同 P0c），σ=8/16/32/64/128 px → 0.16/0.32/0.64/1.28/2.56°。
* 逐像素在时间维累积一/二阶矩，得到 Pearson 相关、回归斜率、解释方差。

判定线（文档 §6 P-1）：
  2.5° 处相关中位 > 0.8 → MUR 条件输入成立
  仍 ~0.6 → MUR 只能当弱提示，大尺度问题靠降容量 + 分尺度解决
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

SHAPE = (701, 951)

_G = {}


def lowpass(x, mask, sigma):
    num = gaussian_filter(np.where(mask, x, 0.0), sigma)
    den = gaussian_filter(mask.astype('f4'), sigma)
    return num / np.maximum(den, 1e-6)


def read_mur_anom(path, doy_idx):
    import xarray as xr
    from training.grids import mur_crop
    with xr.open_dataset(path) as d:
        v = mur_crop(d['analysed_sst'].isel(time=0)).values.astype('f4')
    return v - 273.15 - _G['C_mur'][doy_idx]


def day_task(job):
    """返回 (slot, daymean, mur_anom)；任一步失败返回 None。"""
    k, date_str, mur_path, doy_idx, jaxa_idx = job
    sst = _G['sst']
    ql = _G['ql']
    try:
        acc = np.zeros(SHAPE, 'f8')
        cnt = np.zeros(SHAPE, 'u1')
        for i in jaxa_idx:
            v = np.asarray(sst[i])
            q = np.asarray(ql[i])
            ok = np.isfinite(v) & (q >= 4)
            acc[ok] += v[ok]
            cnt[ok] += 1
        good = cnt >= 6
        if good.sum() < 5000:
            return None
        dm = np.full(SHAPE, np.nan, 'f4')
        dm[good] = (acc[good] / cnt[good]).astype('f4')
        if mur_path is None:
            ma = np.full(SHAPE, np.nan, 'f4')
        else:
            ma = read_mur_anom(mur_path, doy_idx)
        return k, dm, ma
    except Exception:
        return None


def annual_basis(doy):
    """与 C_mur/C_llc 一致的 5 项基：[1, sin, cos, sin2, cos2]，doy 为 1..366。"""
    h = (doy - 1) * 24.0
    ta = 2 * np.pi * h / (365.25 * 24.0)
    return np.array([1.0, np.sin(ta), np.cos(ta), np.sin(2 * ta), np.cos(2 * ta)])


def clim_chunk(day_items):
    """逐像素累积谐波法方程：NX (5,5,P)、Ny (5,P)、nvalid (P,)。"""
    dm = _G['dm']
    P = SHAPE[0] * SHAPE[1]
    NX = np.zeros((5, 5, P), 'f8')
    Ny = np.zeros((5, P), 'f8')
    nvalid = np.zeros(P, 'f4')
    for k, doy in day_items:
        v = np.asarray(dm[k]).ravel()
        ok = np.isfinite(v)
        if not ok.any():
            continue
        x = annual_basis(doy).astype('f4')
        X = np.outer(x, x).astype('f8')[:, :, None] * ok[None, None, :]
        NX += X
        Ny[:, ok] += x[:, None] * v[ok]
        nvalid[ok] += 1
    return NX, Ny, nvalid


def corr_chunk(day_items):
    """在一个 chunk 内按尺度累积一/二阶矩。

    day_items: [(slot, doy), ...]。返回 (被使用的天数, (K,6,701,951) float64)。
    gaussian_filter 是主要开销，所以按 chunk 多进程分摊；每个进程只在本地累积，
    最后在父进程里求和，避免每天 160 MB 的结果来回传输。
    """
    sigmas = _G['sigmas']
    beta_j = _G['beta_j']
    ocean = _G['ocean']
    dm = _G['dm']
    ma = _G['ma']
    K = len(sigmas)
    acc = np.zeros((K, 6, *SHAPE), 'f8')
    used = 0
    for k, doy in day_items:
        J_clim = np.einsum('pk,k->p', beta_j.reshape(-1, 5), annual_basis(doy).astype('f4'))
        aj = np.asarray(dm[k]) - J_clim.reshape(SHAPE)
        am = np.asarray(ma[k])
        if not np.isfinite(aj[ocean]).any() or not np.isfinite(am[ocean]).any():
            continue
        for s_i, sg in enumerate(sigmas):
            x = lowpass(am, ocean & np.isfinite(am), sg)
            y = lowpass(aj, ocean & np.isfinite(aj), sg)
            good = ocean & np.isfinite(x) & np.isfinite(y)
            if not good.any():
                continue
            xs = x[good].astype('f8'); ys = y[good].astype('f8')
            a = acc[s_i]
            a[0][good] += xs; a[1][good] += ys
            a[2][good] += xs * xs; a[3][good] += ys * ys
            a[4][good] += xs * ys
            a[5][good] += 1
        used += 1
    return used, acc


def build_days(jaxa_root, out, years, step_days):
    idx = json.loads((Path(jaxa_root) / 'index.json').read_text())
    per_day = {}
    for r in idx:
        d = r['time'][:10]
        per_day.setdefault(d, []).append(r['i'])
    y0, y1 = years
    dates = sorted(d for d in per_day if y0 <= int(d[:4]) <= y1)
    # MUR 路径：raw/YYYY/MM/DD/*.nc
    mur_root = _G['mur_root']
    jobs = []
    k = 0
    last = None
    for ds in dates:
        dd = datetime.strptime(ds, '%Y-%m-%d')
        if last is not None and (dd - last).days < step_days:
            continue
        last = dd
        mp = mur_root / f'{dd.year:04d}{dd.month:02d}' / f'{dd.day:02d}'
        cand = sorted(mp.glob('*.nc')) if mp.exists() else []
        mur_path = cand[0] if cand else None
        doy_idx = min(dd.timetuple().tm_yday, 366) - 1
        jobs.append((k, ds, mur_path, doy_idx, sorted(per_day[ds])))
        k += 1
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jaxa-cache', default=str(ROOT / 'cache' / 'jaxa'))
    ap.add_argument('--mur-root',
                    default='/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mur_sst/raw')
    ap.add_argument('--p0-dir', default=str(ROOT / 'outputs/reports/P0_alignment'))
    ap.add_argument('--llc-diag', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/P1_mur_jaxa_corr'))
    ap.add_argument('--years', default='2016-2024')
    ap.add_argument('--step-days', type=int, default=3)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--sigmas', default='8,16,32,64,128')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sigmas = [float(s) for s in a.sigmas.split(',')]
    y0, y1 = (int(v) for v in a.years.split('-'))

    diag = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')
    ocean = diag['ocean'].astype(bool)
    _G['C_mur'] = np.load(Path(a.p0_dir) / 'C_mur_doy.npy').astype('f4')
    _G['mur_root'] = Path(a.mur_root)

    meta = json.loads((Path(a.jaxa_cache) / 'meta.json').read_text())
    assert tuple(meta['grid']) == SHAPE, meta
    n = meta['n']
    _G['sst'] = np.memmap(Path(a.jaxa_cache) / 'sst.dat', dtype='f4', mode='r', shape=(n,) + SHAPE)
    _G['ql'] = np.memmap(Path(a.jaxa_cache) / 'ql.dat', dtype='u1', mode='r', shape=(n,) + SHAPE)

    jobs = build_days(a.jaxa_cache, out, (y0, y1), a.step_days)
    print(f'[RUN] 抽样 {len(jobs)} 天 ({a.years}, 每 {a.step_days} 天)，尺度 {[round(s*0.02,2) for s in sigmas]}°', flush=True)

    nd = len(jobs)
    dm_map = np.memmap(out / 'jaxa_daymean.dat', dtype='f4', mode='w+', shape=(nd,) + SHAPE)
    ma_map = np.memmap(out / 'mur_anom.dat', dtype='f4', mode='w+', shape=(nd,) + SHAPE)
    dm_map[:] = np.nan; ma_map[:] = np.nan
    valid = np.zeros(nd, bool)

    import multiprocessing as mp
    ctx = mp.get_context('fork')
    done = 0
    with ctx.Pool(a.workers) as pool:
        for r in pool.imap_unordered(day_task, jobs, chunksize=2):
            done += 1
            if r is None:
                continue
            k, dm, ma = r
            dm_map[k] = dm
            ma_map[k] = ma
            valid[k] = True
            if done % 100 == 0:
                print(f'[RUN] {done}/{nd}  有效 {int(valid.sum())}', flush=True)
    dm_map.flush(); ma_map.flush()
    print(f'[DONE] 日场有效 {int(valid.sum())}/{nd}', flush=True)

    vid = np.flatnonzero(valid)
    doys = np.array([min(datetime.strptime(jobs[k][1], '%Y-%m-%d').timetuple().tm_yday, 366)
                     for k in vid])

    # JAXA 气候态：逐像素拟合年+半年谐波（5 项基），与 C_mur/C_llc 同口径。
    # 不用「逐月均值」——抽样后每月只有约 3 个有效日，气候态噪声 ~0.4 °C 会系统性压低相关。
    # 循环性（拟合与评估同段）在报告中注明。
    _G.update({'dm': dm_map, 'ocean': ocean})
    clim_items = [(int(k), int(d)) for k, d in zip(vid, doys)]
    nchunk = max(1, a.workers * 2)
    chunks_c = [clim_items[i::nchunk] for i in range(nchunk)]
    NX = np.zeros((5, 5, SHAPE[0] * SHAPE[1]), 'f8')
    Ny = np.zeros((5, SHAPE[0] * SHAPE[1]), 'f8')
    nvalid = np.zeros(SHAPE[0] * SHAPE[1], 'f4')
    with ctx.Pool(a.workers) as pool:
        for part in pool.imap_unordered(clim_chunk, chunks_c, chunksize=1):
            NX += part[0]; Ny += part[1]; nvalid += part[2]
    print(f'[CLIM] 谐波法方程已累积，有效样本中位 {np.median(nvalid):.0f} 天', flush=True)
    A = NX.transpose(2, 0, 1).copy()
    b = Ny.T.copy()
    del NX, Ny
    A += 1e-6 * np.eye(5)[None]
    beta_j = np.linalg.solve(A, b[..., None])[..., 0].astype('f4')   # (P,5)
    beta_j[nvalid < 10] = np.nan
    beta_j = beta_j.reshape(SHAPE[0], SHAPE[1], 5)
    del A, b
    print(f'[CLIM] 像素样本不足被弃 {int((nvalid < 10).sum())}', flush=True)

    # 距平：多进程按 chunk 累积一/二阶矩（gaussian_filter 是主要开销，必须并行）
    K = len(sigmas)
    _G.update({'sigmas': sigmas, 'beta_j': beta_j, 'ocean': ocean,
               'dm': dm_map, 'ma': ma_map})
    day_items = [(int(k), int(d)) for k, d in zip(vid, doys)]
    chunks = [day_items[i::nchunk] for i in range(nchunk)]

    acc = np.zeros((K, 6, *SHAPE), 'f8')
    used = 0
    with ctx.Pool(a.workers) as pool:
        for c, part in enumerate(pool.imap_unordered(corr_chunk, chunks, chunksize=1)):
            n_used, part_acc = part
            acc += part_acc
            used += n_used
            print(f'[CORR] chunk {c + 1}/{len(chunks)}  已用 {used}/{vid.size} 天', flush=True)
    Sx, Sy, Sxx, Syy, Sxy, cnt = (acc[:, i] for i in range(6))
    print(f'[DONE] 用于相关统计 {used} 天', flush=True)

    rows = []
    for s_i, sg in enumerate(sigmas):
        c = np.maximum(cnt[s_i], 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            mx = Sx[s_i] / c; my = Sy[s_i] / c
            vx = Sxx[s_i] / c - mx * mx
            vy = Syy[s_i] / c - my * my
            cxy = Sxy[s_i] / c - mx * my
            rr = cxy / np.sqrt(np.maximum(vx * vy, 1e-12))
            slope = cxy / np.maximum(vx, 1e-12)
        valid_px = ocean & (cnt[s_i] >= 0.1 * used) & np.isfinite(rr) & (vy > 0)
        if valid_px.sum() < 100:
            rows.append({'sigma_px': sg, 'width_deg': round(sg * 0.02, 3),
                         'pixels': int(valid_px.sum()), 'note': 'insufficient pairs'})
            continue
        rv, sv = rr[valid_px], slope[valid_px]
        vyv, cxyv, vxv = vy[valid_px], cxy[valid_px], vx[valid_px]
        jav = float(np.sqrt(np.maximum(vyv, 0).mean()))
        mav = float(np.sqrt(np.maximum(vxv, 0).mean()))
        resid = float(np.sqrt(np.maximum(vyv - 2 * sv * cxyv + sv * sv * vxv, 0).mean()))
        rows.append({
            'sigma_px': sg, 'width_deg': round(sg * 0.02, 3),
            'pixels': int(valid_px.sum()),
            'corr_median': float(np.median(rv)), 'corr_mean': float(np.mean(rv)),
            'corr_p10': float(np.percentile(rv, 10)), 'corr_p90': float(np.percentile(rv, 90)),
            'slope_median': float(np.median(sv)),
            'jaxa_anom_std': jav, 'mur_anom_std': mav,
            'resid_std': resid,
            'explained_fraction': float(1 - (resid / jav) ** 2) if jav > 0 else 0.0,
        })

    res = {'days': int(used), 'days_total': nd, 'years': a.years, 'step_days': a.step_days,
           'mur_vs': 'jaxa', 'jaxa_daymean_min_hours': 6, 'ql_min': 4,
           'jaxa_clim': 'per-pixel monthly mean from same sample (circular, see report)',
           'rows': rows}
    (out / 'summary.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
