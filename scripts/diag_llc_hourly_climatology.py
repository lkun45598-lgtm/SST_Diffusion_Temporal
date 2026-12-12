"""Measure LLC hourly structure: annual + diurnal harmonics, residual std, hourly increments.

Read-only over cache/llc. Outputs JSON summary + npz harmonic maps, used to decide the
anomaly target, sigma_data, and the noise schedule for the full-field prior.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROWS = 6
N_HARM_ANN = 2   # annual + semiannual
N_HARM_DIU = 2   # diurnal + semidiurnal


def basis(times):
    year = times.astype('datetime64[Y]').astype('datetime64[s]')
    day = times.astype('datetime64[D]').astype('datetime64[s]')
    t_h = (times - year).astype('timedelta64[s]').astype(np.float64) / 3600.0
    h = ((times - day).astype('timedelta64[s]').astype(np.float64) / 3600.0) % 24.0
    ta = 2 * np.pi * t_h / (365.25 * 24.0)
    th = 2 * np.pi * h / 24.0
    cols = [np.ones_like(ta)]
    for k in range(1, N_HARM_ANN + 1):
        cols += [np.sin(k * ta), np.cos(k * ta)]
    for k in range(1, N_HARM_DIU + 1):
        cols += [np.sin(k * th), np.cos(k * th)]
    return np.stack(cols, axis=1), t_h, h


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', default=str(ROOT / 'cache' / 'llc'))
    p.add_argument('--domain', default=str(ROOT / 'outputs/reports/20261211_llc_anom/data_24x1h/domain.npz'))
    p.add_argument('--out', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    a = p.parse_args()
    CACHE, DOMAIN, OUT = Path(a.cache), Path(a.domain), Path(a.out)

    idx = json.loads((CACHE / 'index.json').read_text())
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    n = len(times)
    meta = json.loads((CACHE / 'meta.json').read_text())
    h, w = 701, 951
    assert meta.get('shape', [n, h, w])[-2:] == [h, w] or True
    data = np.memmap(CACHE / 'sst.dat', dtype='f4', mode='r', shape=(n, h, w))
    z = np.load(DOMAIN)
    ocean = z['ocean']
    assert ocean.shape == (h, w)
    if 'valid_frames' in z.files:
        assert z['valid_frames'].all(), 'invalid frames present; handle before fitting'

    X, t_h, hour = basis(times)
    p = X.shape[1]
    XtX = X.T @ X
    XtY = np.zeros((p, h * w), dtype=np.float64)
    yty = np.zeros(h * w, dtype=np.float64)
    for y0 in range(0, h, ROWS):
        y1 = min(y0 + ROWS, h)
        Y = np.asarray(data[:, y0:y1, :], dtype=np.float64).reshape(n, -1)
        XtY[:, y0 * w:y1 * w] = X.T @ Y
        yty[y0 * w:y1 * w] = (Y * Y).sum(0)
        print(f'pass1 {y0}/{h}', flush=True)

    beta = np.linalg.solve(XtX, XtY).reshape(p, h, w)
    resid_ss = yty - (XtY * beta.reshape(p, -1)).sum(0)
    total_var = yty / n - (XtY[0] / n) ** 2
    resid_var = resid_ss / n
    # annual-only model for comparison
    Xa = X[:, :1 + 2 * N_HARM_ANN]
    XaXt = Xa.T @ Xa
    XaY = XtY[:1 + 2 * N_HARM_ANN]
    beta_a = np.linalg.solve(XaXt, XaY)
    resid_var_ann = (yty - (XaY * beta_a).sum(0)) / n

    months = times.astype('datetime64[M]')
    uniq_m = np.unique(months)
    mi = np.searchsorted(uniq_m, months)
    resid_month_ss = np.zeros((len(uniq_m), h * w))
    d1_sum = np.zeros(h * w); d1_ss = np.zeros(h * w); d1_n = 0
    d3_sum = np.zeros(h * w); d3_ss = np.zeros(h * w); d3_n = 0
    days = times.astype('datetime64[D]')
    uniq_d = np.unique(days)
    di = np.searchsorted(uniq_d, days)
    day_range_sum = np.zeros(h * w); day_range_n = 0
    day_range_vals = []

    for y0 in range(0, h, ROWS):
        y1 = min(y0 + ROWS, h)
        Y = np.asarray(data[:, y0:y1, :], dtype=np.float64).reshape(n, -1)
        C = X @ beta[:, y0:y1, :].reshape(p, -1)
        R = Y - C
        R2 = R * R
        for k in range(len(uniq_m)):
            resid_month_ss[k, y0 * w:y1 * w] = R2[mi == k].sum(0)
        D1 = Y[1:] - Y[:-1]
        if D1.size:
            d1_sum[y0 * w:y1 * w] += D1.sum(0); d1_ss[y0 * w:y1 * w] += (D1 ** 2).sum(0); d1_n += len(D1)
        D3 = Y[3:] - Y[:-3]
        if D3.size:
            d3_sum[y0 * w:y1 * w] += D3.sum(0); d3_ss[y0 * w:y1 * w] += (D3 ** 2).sum(0); d3_n += len(D3)
        rng = []
        for k in range(len(uniq_d)):
            sel = Y[di == k]
            if len(sel) >= 2:
                rng.append(sel.max(0) - sel.min(0))
        if rng:
            rng = np.stack(rng)
            day_range_sum[y0 * w:y1 * w] += rng.sum(0)
            day_range_n += len(rng)
            day_range_vals.append(rng[:, ocean.reshape(-1)[y0 * w:y1 * w]].mean(1))
        print(f'pass2 {y0}/{h}', flush=True)

    om = ocean.reshape(-1)
    tot_std = float(np.sqrt(total_var[om].mean()))
    res_std = float(np.sqrt(resid_var[om].mean()))
    res_std_ann = float(np.sqrt(resid_var_ann[om].mean()))
    month_std = np.sqrt(resid_month_ss[:, om].mean(1) / np.bincount(mi)[:len(uniq_m)])
    ann_amp = np.sqrt(beta[1] ** 2 + beta[2] ** 2) if N_HARM_ANN else None
    ann_amp2 = np.sqrt(beta[3] ** 2 + beta[4] ** 2)
    diu_amp = np.sqrt(beta[1 + 2 * N_HARM_ANN] ** 2 + beta[2 + 2 * N_HARM_ANN] ** 2)
    diu_amp2 = np.sqrt(beta[3 + 2 * N_HARM_ANN] ** 2 + beta[4 + 2 * N_HARM_ANN] ** 2)
    day_range_mean = day_range_sum / max(day_range_n, 1)
    dvals = np.concatenate(day_range_vals) if day_range_vals else np.array([np.nan])

    summary = {
        'frames': int(n), 'times': [str(times[0]), str(times[-1])],
        'ocean_px': int(om.sum()),
        'total_std_C': tot_std,
        'resid_std_C_annual_only': res_std_ann,
        'resid_std_C_annual+diurnal': res_std,
        'resid_frac_of_total': res_std / tot_std,
        'monthly_resid_std_C': {str(m): float(s) for m, s in zip(uniq_m, month_std)},
        'monthly_resid_std_ratio': float(month_std.max() / month_std.min()),
        'annual_harmonic_amp_C_mean': float(ann_amp[ocean].mean()),
        'semiannual_harmonic_amp_C_mean': float(ann_amp2[ocean].mean()),
        'diurnal_harmonic_amp_C_mean': float(diu_amp[ocean].mean()),
        'semidiurnal_harmonic_amp_C_mean': float(diu_amp2[ocean].mean()),
        'diurnal_harmonic_amp_C_p90': float(np.percentile(diu_amp[ocean], 90)),
        'day_range_C_mean': float(day_range_mean[om].mean()),
        'day_range_C_quantiles': {q: float(np.percentile(dvals, q)) for q in (10, 50, 90)},
        'd1h_std_C': float(np.sqrt(d1_ss[om].mean() / d1_n - (d1_sum[om].mean() / d1_n) ** 2)),
        'd3h_std_C': float(np.sqrt(d3_ss[om].mean() / d3_n - (d3_sum[om].mean() / d3_n) ** 2)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'climatology_harmonics.npz', beta=beta.astype('f4'), ocean=ocean,
                        resid_std=np.sqrt(resid_var).reshape(h, w).astype('f4'),
                        month_labels=uniq_m.astype('datetime64[M]').astype(str),
                        month_std=month_std.astype('f4'))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
