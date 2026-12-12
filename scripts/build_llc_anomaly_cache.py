"""Build the LLC anomaly cache: A = (SST - annual+semiannual climatology) / sigma.

Climatology coefficients come from scripts/diag_llc_hourly_climatology.py.
Writes cache/llc_anom + a manifest compatible with training/uncond_dataset.py.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROWS = 8


def annual_basis(times):
    year = times.astype('datetime64[Y]').astype('datetime64[s]')
    t_h = (times - year).astype('timedelta64[s]').astype(np.float64) / 3600.0
    ta = 2 * np.pi * t_h / (365.25 * 24.0)
    return np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta),
                     np.sin(2 * ta), np.cos(2 * ta)], axis=1).astype('f4')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src-cache', default=str(ROOT / 'cache' / 'llc'))
    p.add_argument('--dst-cache', default=str(ROOT / 'cache' / 'llc_anom'))
    p.add_argument('--diag', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    p.add_argument('--report', default=str(ROOT / 'outputs/reports/20261211_llc_anom/data_24x1h'))
    p.add_argument('--domain', help='domain.npz 来源；缺省沿用报告目录里已有的')
    p.add_argument('--report-only', action='store_true',
                   help='不重算缓存，只按已有 stats 重写 manifest.json / norm.yaml（收尾崩溃时用）')
    args = p.parse_args()
    SRC, DST, DIAG, REPORT = (Path(args.src_cache), Path(args.dst_cache),
                              Path(args.diag), Path(args.report))

    idx = json.loads((SRC / 'index.json').read_text())
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    n = len(times)
    h, w = 701, 951
    beta = np.load(DIAG / 'climatology_harmonics.npz')['beta']  # (9,H,W)
    summary = json.loads((DIAG / 'summary.json').read_text())
    sigma = float(summary['resid_std_C_annual_only'])
    ocean = np.load(DIAG / 'climatology_harmonics.npz')['ocean']

    DST.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(DST, REPORT, times, sigma, int(ocean.sum()), args.domain)
        print('report-only: manifest.json / norm.yaml 已按已有 stats 重写')
        return

    src = np.memmap(SRC / 'sst.dat', dtype='f4', mode='r', shape=(n, h, w))
    dst = np.memmap(DST / 'sst.dat', dtype='f4', mode='w+', shape=(n, h, w))
    X = annual_basis(times)
    beta_a = beta[:5].reshape(5, -1)
    om = ocean.reshape(-1)

    s = np.zeros(w * h); ss = np.zeros(w * h); cnt = np.zeros(w * h)
    months = times.astype('datetime64[M]')
    um = np.unique(months); mi = np.searchsorted(um, months)
    ms = np.zeros((len(um), w * h)); mss = np.zeros((len(um), w * h)); mc = np.zeros((len(um), w * h))
    d_sum = np.zeros(w * h); d_ss = np.zeros(w * h); d_cnt = 0

    for y0 in range(0, h, ROWS):
        y1 = min(y0 + ROWS, h)
        Y = np.asarray(src[:, y0:y1, :], dtype='f4').reshape(n, -1)
        C = X @ beta_a[:, y0 * w:y1 * w]
        A = (Y - C) / sigma
        dst[:, y0:y1, :] = A.reshape(n, y1 - y0, w)
        fin = np.isfinite(A)
        A0 = np.where(fin, A, 0.0)
        sl = slice(y0 * w, y1 * w)
        s[sl] += A0.sum(0); ss[sl] += (A0 * A0).sum(0); cnt[sl] += fin.sum(0)
        for k in range(len(um)):
            sel = mi == k
            A0k = A0[sel]; fk = fin[sel]
            ms[k, sl] += np.where(fk, A0k, 0).sum(0)
            mss[k, sl] += (np.where(fk, A0k, 0) ** 2).sum(0)
            mc[k, sl] += fk.sum(0)
        D = A[1:] - A[:-1]
        d_sum[sl] += np.nansum(D, 0); d_ss[sl] += np.nansum(D * D, 0)
        d_cnt += D.shape[0]
        print(f'{y0}/{h}', flush=True)

    dst.flush(); del dst
    mean = s / np.maximum(cnt, 1)
    var = ss / np.maximum(cnt, 1) - mean ** 2
    mstd = []
    for k in range(len(um)):
        m = ms[k] / np.maximum(mc[k], 1)
        v = mss[k] / np.maximum(mc[k], 1) - m ** 2
        mstd.append(float(np.sqrt(v[om][mc[k][om] > 0].mean())))
    d1 = float(np.sqrt(d_ss[om].sum() / (np.maximum(cnt[om], 1).sum() - om.sum()) - (d_sum[om].sum() / (np.maximum(cnt[om], 1).sum() - om.sum())) ** 2))
    stats = {
        'frames': int(n), 'ocean_px': int(om.sum()), 'sigma_degC': sigma,
        'anom_std_ocean': float(np.sqrt(var[om][cnt[om] > 0].mean())),
        'anom_mean_ocean': float(mean[om][cnt[om] > 0].mean()),
        'monthly_anom_std': {str(m): v for m, v in zip(um, mstd)},
        'd1h_std_anom': d1,
    }
    (DST / 'stats.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    (DST / 'index.json').write_text((SRC / 'index.json').read_text())
    (DST / 'meta.json').write_text(json.dumps({'shape': [h, w], 'dtype': 'f4',
                                               'source': 'LLC SST minus annual+semiannual climatology, divided by residual std',
                                               'sigma_degC': sigma}, indent=2))

    write_report(DST, REPORT, times, sigma, int(om.sum()), args.domain)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def write_report(DST, REPORT, times, sigma, ocean_px, domain=None):
    """写 manifest.json + norm.yaml。

    注意顺序：manifest 必须在一切可能抛异常的操作**之前**写，否则中途崩溃会留下
    上一版（绝对场）的旧 manifest，而 train_uncond 的保护条件只看 patch_std 是否存在，
    不会发现 norm 是错的 —— 会静默按绝对场归一化训练距平缓存。
    """
    REPORT.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in ('sst.dat', 'index.json', 'stats.json', 'meta.json'):
        st = (DST / p).stat(); files[str(DST / p)] = {'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
    norm = {'mu': 0.0, 'scale': 1.0, 'sigma_data': 1.0, 'patch_std': 1.0, 'unit': 'sigma',
            'source': f'LLC anomaly / {sigma:.6f} degC (annual+semiannual climatology removed)'}
    manifest = {
        'cache': str(DST), 'shape': [701, 951], 'frames': int(len(times)),
        'sequence_frames': 1, 'stride_hours': 1,
        'first': str(times[0]), 'last': str(times[-1]),
        'norm': norm, 'ocean_pixels': int(ocean_px), 'files': files,
    }
    (REPORT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    import yaml
    (REPORT / 'norm.yaml').write_text(yaml.safe_dump(norm, allow_unicode=True, sort_keys=False))

    # domain.npz：--domain 可能就指向报告目录内部，同文件时不能 copy
    if domain:
        src, dst = Path(domain).resolve(), (REPORT / 'domain.npz').resolve()
        if src != dst:
            shutil.copy(src, dst)


if __name__ == '__main__':
    main()
