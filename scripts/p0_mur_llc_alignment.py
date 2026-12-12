"""P0：MUR 多年气候态与 LLC 季节循环的对齐验证。

问题
----
计划 `docs/PLAN_PRIOR_V2.md` §3 P0：能不能把 MUR 的低通场当作条件输入，
让模型只学生成细结构？

关键判据不是「LLC 实时场和 MUR 气候态差多少」——那个差里同时含了 LLC 自己的天气变化，
而那是**要学的东西**，不是误差。正确的比法是拿**两边的季节循环**比：

    C_LLC(doy) = LLC 自身年+半年谐波
    C_MUR(doy) = MUR 多年日历日气候态

两者都是平滑的季节场，它们之间的差才是真正的「对不齐」。
对齐手段逐级加强，看残差能压到多少：
    1. 直接相减
    2. 减逐像素平均偏差
    3. 逐像素线性  a·C_MUR + b

全部在低通（默认 sigma=16 px ≈ 0.32°）上评估，因为 MUR 只会以低频形式进模型。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def lowpass(x, mask, sigma):
    """掩码感知低通（归一化卷积）。"""
    num = gaussian_filter(np.where(mask, x, 0.0), sigma)
    den = gaussian_filter(mask.astype('f4'), sigma)
    return num / np.maximum(den, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mur-sums',
                    default=str(ROOT / 'outputs/reports/20261211_background_climatology/mur_daily_sums.npz'))
    ap.add_argument('--llc-diag',
                    default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/P0_alignment'))
    ap.add_argument('--sigma-px', type=float, default=16.0)
    ap.add_argument('--accept', type=float, default=0.2, help='对齐后低通残差验收线 (°C)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    diag = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')
    beta_llc = diag['beta'][:5].astype('f8')
    ocean = diag['ocean'].astype(bool)

    # ---- 基函数（与 build_llc_anomaly_cache.py 一致）
    doy = np.arange(1, 367)
    t0 = np.datetime64('2001-01-01', 's')
    t = t0 + ((doy - 1) * 24).astype('timedelta64[h]')
    hours = (t - t0).astype('timedelta64[h]').astype('f8')
    ta = 2 * np.pi * hours / (365.25 * 24.0)
    X = np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta), np.sin(2 * ta), np.cos(2 * ta)], 1)

    # ---- MUR 日历日气候态
    z = np.load(a.mur_sums)
    V, N = z['V'].astype('f8'), z['N'].astype('f8')
    C_mur = np.where(N > 0, V / np.maximum(N, 1), np.nan).reshape(366, 701, 951)
    del V, N
    ok = np.isfinite(C_mur[:, ocean]).all(0)
    beta_mur = np.full((5, 701, 951), np.nan)
    Ym = C_mur[:, ocean]
    beta_mur[:, ocean] = np.linalg.solve(X.T @ X + np.eye(5) * 1e-9, X.T @ Ym)
    print(f'[MUR] 日历日气候态就绪，可用海洋像素 {int(ok.sum())}', flush=True)

    # ---- LLC 季节循环（谐波在 366 个代表日上的取值）
    C_llc = np.einsum('dk,khw->dhw', X, beta_llc).astype('f4')

    amp = lambda b: np.hypot(b[1], b[2])
    ph = lambda b: np.arctan2(b[1], b[2])
    amp_l, amp_m = amp(beta_llc), amp(beta_mur)
    ph_l, ph_m = ph(beta_llc), ph(beta_mur)

    # ---- 低通后逐日比较
    sigma = a.sigma_px
    m_eval = ocean & np.isfinite(C_mur).all(0)
    R_raw = np.zeros((366, 701, 951), 'f4')
    for d in range(366):
        cl = lowpass(C_llc[d], m_eval, sigma)
        cm = lowpass(C_mur[d], m_eval, sigma)
        R_raw[d] = np.where(m_eval, cl - cm, np.nan)
    R = R_raw[:, m_eval]                      # (366, n)

    def stats(R):
        n = R.shape[0]
        Sy, Sm = R.sum(0), None
        m = R.mean(0)
        raw = float(np.sqrt(np.mean((R - R.mean()) ** 2) + m.var()))  # 总离散度
        deb = float(np.sqrt(np.mean((R - m) ** 2)))
        # 逐像素线性 a*Cm + b：这里 R 是 Cl - Cm，等价于对 Cl 拟合 Cm
        Cm = None
        return raw, deb

    # 直接按公式算三档（需要 Cm 的低通本身）
    Cm_lp = np.zeros_like(R)
    Cl_lp = np.zeros_like(R)
    for d in range(366):
        Cl_lp[d] = lowpass(C_llc[d], m_eval, sigma)[m_eval]
        Cm_lp[d] = lowpass(C_mur[d], m_eval, sigma)[m_eval]

    n = 366
    dR = Cl_lp - Cm_lp
    mean_d = dR.mean(0)
    raw_std = float(np.sqrt(np.mean(dR ** 2) - np.mean(dR) ** 2))
    debias_std = float(np.sqrt(np.mean((dR - mean_d) ** 2)))

    Sy, Sm = Cl_lp.sum(0), Cm_lp.sum(0)
    Syy = (Cl_lp ** 2).sum(0); Smm = (Cm_lp ** 2).sum(0); Sym = (Cl_lp * Cm_lp).sum(0)
    denom = n * Smm - Sm ** 2
    aa = np.where(np.abs(denom) > 1e-12, (n * Sym - Sy * Sm) / np.where(np.abs(denom) > 1e-12, denom, 1), 0.0)
    bb = (Sy - aa * Sm) / n
    rss = Syy - 2 * aa * Sym - 2 * bb * Sy + aa ** 2 * Smm + 2 * aa * bb * Sm + bb ** 2 * n
    lin_std = float(np.sqrt(np.maximum(rss, 0).mean() / n))

    res = {
        'sigma_px': sigma, 'width_deg': sigma * 0.02, 'pixels': int(m_eval.sum()),
        'annual_amp_llc_mean': float(np.nanmean(amp_l[m_eval])),
        'annual_amp_mur_mean': float(np.nanmean(amp_m[m_eval])),
        'phase_llc_median': float(np.nanmedian(ph_l[m_eval])),
        'phase_mur_median': float(np.nanmedian(ph_m[m_eval])),
        'phase_diff_days': float((np.nanmedian(ph_l[m_eval]) - np.nanmedian(ph_m[m_eval])) / (2 * np.pi) * 365.25),
        'clim_lp_raw_std': raw_std,
        'clim_lp_debias_std': debias_std,
        'clim_lp_linear_std': lin_std,
        'accept_degC': a.accept,
        'accepted': bool(lin_std < a.accept),
    }
    (out / 'summary.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    np.save(out / 'C_mur_doy.npy', C_mur.astype('f4'))
    np.save(out / 'beta_mur_doy.npy', beta_mur.astype('f4'))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
