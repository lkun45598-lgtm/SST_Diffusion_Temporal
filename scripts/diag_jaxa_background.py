"""T1b：在真实 JAXA 观测像素上比较三套背景气候态。

为什么需要这一步
----------------
T1 在 LLC 上比，用的是 C_LLC = LLC 自身谐波，它必然最优（自证）。
真正的判据是**迁移到真实观测**：三套 C 各自减到 JAXA L3C 的有效像素上，
看谁的残差更小、月间更平。只有 MUR/OSTIA 在 JAXA 上明显更好，才值得重建距平缓存。

做法
----
按步长抽样 JAXA 小时文件（默认每 3 天取 1 个时次），裁到模型网格，只保留有效像素，
逐月累计 sum / sumsq / count，分别对三个 beta 计算残差统计。

不改任何已有数据，只写 outputs/reports/<run>/。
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
    """与 build_llc_anomaly_cache.py 一致的 5 列基。"""
    year = times.astype('datetime64[Y]').astype('datetime64[s]')
    t_h = (times - year).astype('timedelta64[s]').astype(np.float64) / 3600.0
    ta = 2 * np.pi * t_h / (365.25 * 24.0)
    return np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta),
                     np.sin(2 * ta), np.cos(2 * ta)], axis=1)


def list_jaxa(root, y0, y1, step_days):
    out = []
    last = None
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


def _task(args):
    d, p = args
    try:
        return d, read_jaxa(p)
    except Exception as e:
        return d, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jaxa-root',
                    default='/data/sst_data/sst_missing_value_imputation/jaxa_data/jaxa_raw_data_L2')
    ap.add_argument('--llc-diag',
                    default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    ap.add_argument('--bg-dir',
                    default=str(ROOT / 'outputs/reports/20261211_background_climatology'))
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/20261211_jaxa_background'))
    ap.add_argument('--years', default='2015-2025')
    ap.add_argument('--step-days', type=int, default=3)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    y0, y1 = (int(v) for v in a.years.split('-'))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bg = Path(a.bg_dir)

    beta = {
        'llc': np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')['beta'][:5].astype('f4'),
        'mur': np.load(bg / 'beta_mur.npy').astype('f4'),
        'ostia': np.load(bg / 'beta_ostia.npy').astype('f4'),
    }
    ocean = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')['ocean'].astype(bool)

    files = list_jaxa(a.jaxa_root, y0, y1, a.step_days)
    print(f'[JAXA] 抽样 {len(files)} 个时次 ({a.years}, 每 {a.step_days} 天)', flush=True)

    # 逐月累计：sum / sumsq / count，按背景分三份
    acc = {k: {} for k in beta}
    n_files = 0
    for i, (d, v) in enumerate(_map(files, a.workers)):
        if isinstance(v, Exception):
            continue
        n_files += 1
        m = f'{d.year}-{d.month:02d}'
        ts = np.datetime64(d, 's')
        X = annual_basis(np.array([ts]))[0]           # (5,)
        # 三套背景共用同一个有效掩码，保证比较的是同一批像素
        Cs = {k: np.einsum('k,khw->hw', X, b) for k, b in beta.items()}
        fin = ocean & np.isfinite(v)
        for C in Cs.values():
            fin &= np.isfinite(C)
        if fin.sum() == 0:
            continue
        y = v[fin]
        for k in beta:
            A = y - Cs[k][fin]
            s, ss, c = acc[k].get(m, (0.0, 0.0, 0))
            acc[k][m] = (s + A.sum(), ss + (A * A).sum(), c + A.size)
        if (i + 1) % 100 == 0:
            print(f'[JAXA] {i + 1}/{len(files)}', flush=True)

    res = {'config': {'years': a.years, 'step_days': a.step_days,
                      'files_used': n_files}, 'per_background': {}}
    for k in beta:
        ms = {}
        tot_s = tot_ss = tot_c = 0.0
        for m, (s, ss, c) in sorted(acc[k].items()):
            mean = s / c
            var = max(ss / c - mean ** 2, 0.0)
            ms[m] = float(np.sqrt(var))
            tot_s += s; tot_ss += ss; tot_c += c
        mean = tot_s / tot_c
        res['per_background'][k] = {
            'resid_mean_degC': float(mean),
            'resid_std_degC': float(np.sqrt(max(tot_ss / tot_c - mean ** 2, 0))),
            'monthly_std_degC': ms,
            'month_ratio': float(max(ms.values()) / min(ms.values())),
            'pixels': int(tot_c),
        }
    (out / 'summary.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print('\n=== JAXA 有效像素上的残差 ===')
    for k, r in res['per_background'].items():
        print(f"{k:6s} std {r['resid_std_degC']:.4f}  mean {r['resid_mean_degC']:+.4f}"
              f"  月比 {r['month_ratio']:.2f}  像素 {r['pixels']}")


def _map(files, workers):
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context('fork').Pool(workers)
        it = pool.imap_unordered(_task, files, chunksize=4)
        for r in it:
            yield r
        pool.close(); pool.join()
    else:
        for f in files:
            yield _task(f)


if __name__ == '__main__':
    main()
