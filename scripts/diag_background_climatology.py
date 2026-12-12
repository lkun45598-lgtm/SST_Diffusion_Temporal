"""T1：背景气候态三方对照（LLC 谐波 / MUR / OSTIA-Copernicus）。

问题
----
距平定义 A = (SST - C) / sigma 里的背景 C 该用哪一个？
当前 `cache/llc_anom` 用的是 LLC 自身年+半年谐波（sigma=0.6944 degC）。
DESIGN_ANOM_PRIOR_20261211 §1.2 要求先比较 LLC 谐波 / MUR 多年气候态 / OSTIA 气候态。

做法
----
三套 C 用**同一个函数形式**拟合（逐像素 5 参数：常数 + 年 sin/cos + 半年 sin/cos），
这样 beta 可以直接逐项对比，而不是拿"谐波 vs 日历日均值"两种不同平滑度的东西比。

  1. MUR：0.01° 逐日，按 training/grids.py 的 MUR_LAT/MUR_LON 抽点到 701x951，不插值。
  2. OSTIA：0.05° 逐日，先在原生子网格上拟合 beta，再把 5 个系数双线性插值到模型网格
     （气候态是光滑量，插值系数与插值场均等价，但便宜得多）。
  3. LLC：直接读 outputs/reports/20261211_llc_hourly_climatology/climatology_harmonics.npz。

然后只用**采样**的 LLC 帧（不扫全 27 GB）算三种 C 下的残差统计：
全海残差 std、逐月残差 std、径向功率谱、梯度幅值。

不改动任何已有缓存，只写 outputs/reports/<run>/。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:      # 以 scripts/xxx.py 方式运行时需要仓库根在 path 上
    sys.path.insert(0, str(ROOT))


def annual_basis(times):
    """与 build_llc_anomaly_cache.py 完全一致的 5 列基（t 为 datetime64[s]）。"""
    year = times.astype('datetime64[Y]').astype('datetime64[s]')
    t_h = (times - year).astype('timedelta64[s]').astype(np.float64) / 3600.0
    ta = 2 * np.pi * t_h / (365.25 * 24.0)
    return np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta),
                     np.sin(2 * ta), np.cos(2 * ta)], axis=1)


def doy_index(times):
    """1..366 的日序号。"""
    d = times.astype('datetime64[D]')
    year = d.astype('datetime64[Y]')
    return (d - year).astype(np.int64) + 1


def fit_beta(V, N):
    """由逐日累计量拟合 beta（逐像素加权最小二乘）。

    V: (366, H*W) 各 doy 上的温度累加；N: (366, H*W) 计数。
    每个像素的权重不同（陆地/缺测），所以 XᵀX 也是逐像素的 (5,5)，
    不能像无权情形那样共享同一个矩阵。
    """
    doy = np.arange(1, 367)
    base = np.datetime64('2001-01-01', 's')          # 非闰年参考年
    t = base + ((doy - 1) * 24).astype('timedelta64[h]')
    X = annual_basis(t.astype('datetime64[s]'))      # (366,5)

    XtX = np.einsum('dk,dh,dl->klh', X, N, X)        # (5,5,H*W)
    Xty = np.einsum('dk,dh->kh', X, V)               # (5,H*W)
    n = N.sum(0)                                      # (H*W,)

    XtX = XtX.reshape(5, 5, -1).transpose(2, 0, 1)   # (H*W,5,5)
    XtX = XtX + np.eye(5)[None] * 1e-9                # 极小岭项，防奇异
    Xty = Xty.reshape(5, -1).T                        # (H*W,5)

    bad = n < 30                                      # 样本太少的像素不拟合
    XtX[bad] += np.eye(5)[None]
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0].T   # (5,H*W)
    beta[:, bad] = np.nan
    return beta


# ------------------------------------------------------------------ MUR
def list_mur_files(root, y0, y1):
    out = []
    for p in sorted(Path(root).glob('raw/*/*/*.nc')):
        try:
            d = datetime.strptime(p.parent.parent.name + p.parent.name, '%Y%m%d')
        except ValueError:
            continue
        if y0 <= d.year <= y1:
            out.append((d, p))
    return out


def read_mur_day(path):
    import xarray as xr
    from training.grids import MUR_LAT, MUR_LON
    with xr.open_dataset(path) as d:
        v = d['analysed_sst'].isel(
            time=0,
            lat=slice(MUR_LAT[0], MUR_LAT[0] + MUR_LAT[1] * 701, MUR_LAT[1]),
            lon=slice(MUR_LON[0], MUR_LON[0] + MUR_LON[1] * 951, MUR_LON[1]),
        ).values.astype('f4')
    return v - 273.15


def _mur_task(args):
    d, p = args
    try:
        return d, read_mur_day(p)
    except Exception as e:  # 单文件坏不拖垮整批
        return d, e


def build_mur(root, y0, y1, workers, out):
    files = list_mur_files(root, y0, y1)
    print(f'[MUR] {len(files)} 个日文件，{y0}-{y1}', flush=True)
    V = np.zeros((366, 701 * 951), dtype='f8')
    N = np.zeros((366, 701 * 951), dtype='f8')
    bad = []
    if workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context('fork')
        pool = ctx.Pool(workers)
        it = pool.imap_unordered(_mur_task, files, chunksize=4)
    else:
        it = (_mur_task(f) for f in files)
    for i, (d, v) in enumerate(it):
        if isinstance(v, Exception):
            bad.append(str(d)); continue
        k = (datetime(d.year, d.month, d.day).timetuple().tm_yday) - 1
        fin = np.isfinite(v)
        V[k] += np.where(fin, v, 0.0).ravel()
        N[k] += fin.ravel()
        if (i + 1) % 500 == 0:
            print(f'[MUR] {i + 1}/{len(files)}', flush=True)
    if workers > 1:
        pool.close(); pool.join()
    np.savez(out / 'mur_daily_sums.npz', V=V.astype('f4'), N=N.astype('f4'))
    return fit_beta(V, N).reshape(5, 701, 951), len(files), bad


# ---------------------------------------------------------------- OSTIA
def build_ostia(path, y0, y1, out):
    import xarray as xr
    d = xr.open_dataset(path, chunks={'time': 365})
    sub = d['analysed_sst'].sel(latitude=slice(15.0, 29.0), longitude=slice(104.0, 123.0))
    times = sub['time'].values
    sel = (times >= np.datetime64(f'{y0}-01-01')) & (times <= np.datetime64(f'{y1}-12-31'))
    times = times[sel]
    lat = sub['latitude'].values.astype('f8')
    lon = sub['longitude'].values.astype('f8')
    hh, ww = lat.size, lon.size
    print(f'[OSTIA] {times.size} 天，原生子网格 {hh}x{ww}，{y0}-{y1}', flush=True)
    V = np.zeros((366, hh * ww), dtype='f8')
    N = np.zeros((366, hh * ww), dtype='f8')
    k = doy_index(times) - 1
    for i in range(0, times.size, 365):
        blk = sub.isel(time=slice(i, min(i + 365, times.size))).values.astype('f4') - 273.15
        kb = k[i:i + blk.shape[0]]
        for j, kk in enumerate(kb):
            fin = np.isfinite(blk[j])
            V[kk] += np.where(fin, blk[j], 0).ravel()
            N[kk] += fin.ravel()
        print(f'[OSTIA] {min(i + 365, times.size)}/{times.size}', flush=True)
    beta = fit_beta(V, N).reshape(5, hh, ww)
    return beta, lat, lon


def regrid_beta(beta, lat_src, lon_src, lat_dst, lon_dst):
    """把 5 个系数双线性插到目标网格（目标 LAT 北向上，源一般南向北）。"""
    from scipy.interpolate import RegularGridInterpolator
    order_lat = np.argsort(lat_src); order_lon = np.argsort(lon_src)
    la = lat_src[order_lat]; lo = lon_src[order_lon]
    b = beta[:, order_lat][:, :, order_lon]
    out = np.empty((5, lat_dst.size, lon_dst.size), dtype='f4')
    for i in range(5):
        # fill_value=None：边界外做线性外推（OSTIA 子网格只到 15.02-28.98，盖不住 15.00/29.00）
        f = RegularGridInterpolator((la, lo), b[i], bounds_error=False, fill_value=None)
        LA, LO = np.meshgrid(lat_dst, lon_dst, indexing='ij')
        out[i] = f((LA, LO))
    return out


# ------------------------------------------------------------ 残差诊断
def radial_psd(field, mask, nbins=40):
    """径向平均功率谱（field 已去均值，mask 为海洋布尔）。返回 (k, P)。"""
    z = np.where(mask & np.isfinite(field), field, 0.0)
    z = z - z[mask].mean()
    F = np.fft.rfft2(z)
    P = (F.real ** 2 + F.imag ** 2)
    ky = np.fft.fftfreq(field.shape[0])[:, None]
    kx = np.fft.rfftfreq(field.shape[1])[None, :]
    k = np.sqrt(ky ** 2 + kx ** 2).ravel()
    p = P.ravel()
    edges = np.linspace(0, k.max(), nbins + 1)
    idx = np.digitize(k, edges) - 1
    kk, pp = [], []
    for i in range(nbins):
        s = idx == i
        if s.any():
            kk.append(0.5 * (edges[i] + edges[i + 1])); pp.append(p[s].mean())
    return np.array(kk), np.array(pp)


def evaluate(ys, times, beta_llc, beta_mur, beta_ostia, ocean, sigma_llc):
    res = {}
    X = annual_basis(times.astype('datetime64[s]'))
    Cs = {'llc': np.einsum('tk,khw->thw', X, beta_llc),
          'mur': np.einsum('tk,khw->thw', X, beta_mur),
          'ostia': np.einsum('tk,khw->thw', X, beta_ostia)}
    months = times.astype('datetime64[M]')
    um = np.unique(months)
    for name, C in Cs.items():
        A = ys - C
        fin = ocean[None] & np.isfinite(A)
        std_all = float(np.std(A[fin]))
        mstd = {}
        for m in um:
            s = (months == m)
            f = fin[s]
            mstd[str(m)] = float(np.std(A[s][f])) if f.any() else None
        gr = np.gradient(np.where(fin, A, np.nan), axis=(1, 2))
        gmag = np.sqrt(gr[0] ** 2 + gr[1] ** 2)
        # 功率谱按帧平均（时间平均场趋近 0，不能代表残差能量）
        step = max(1, A.shape[0] // 80)
        ks, Ps = [], []
        for t0 in range(0, A.shape[0], step):
            k, P = radial_psd(A[t0], ocean)
            ks.append(k); Ps.append(P)
        k = ks[0]; P = np.mean(np.stack(Ps), axis=0)
        res[name] = {
            'resid_std_degC': std_all,
            'monthly_std_degC': mstd,
            'grad_mag_mean': float(np.nanmean(gmag)),
            'radial_psd_k': k.tolist(), 'radial_psd_P': P.tolist(),
        }
    # 三套背景两两之差
    for a, b in (('mur', 'ostia'), ('mur', 'llc'), ('ostia', 'llc')):
        D = Cs[a] - Cs[b][:, ocean]
        v = (Cs[a] - Cs[b])[:, ocean]
        v = v[:, np.isfinite(v).all(0)]      # 海岸线附近个别像素缺测，nan 安全的统计
        res[f'diff_{a}_minus_{b}'] = {
            'mean_degC': float(np.mean(v)),
            'std_degC': float(np.std(v)),
            'max_abs_degC': float(np.max(np.abs(v))),
            'pixels': int(v.shape[1]),
        }
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mur-root', default='/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mur_sst')
    p.add_argument('--ostia-nc', default='/data/sst_data/sst_missing_value_imputation/'
                                          'copernicus_data/copernicus_sst_monthly_1991_2021.nc')
    p.add_argument('--llc-diag', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    p.add_argument('--llc-cache', default=str(ROOT / 'cache' / 'llc'))
    p.add_argument('--out', default=str(ROOT / 'outputs/reports/20261211_background_climatology'))
    p.add_argument('--years', default='2003-2014', help='基准窗口，避让 JAXA 评估期 2015-2025')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--n-eval-frames', type=int, default=400)
    p.add_argument('--skip-mur', action='store_true')
    p.add_argument('--skip-ostia', action='store_true')
    a = p.parse_args()
    y0, y1 = (int(v) for v in a.years.split('-'))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from training.grids import LAT, LON
    diag = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')
    beta_llc = diag['beta'][:5].astype('f4')
    ocean = diag['ocean'].astype(bool)
    summary = json.loads((Path(a.llc_diag) / 'summary.json').read_text())
    sigma_llc = float(summary['resid_std_C_annual_only'])
    print(f'[LLC] beta 已载入，sigma={sigma_llc:.6f}', flush=True)

    if a.skip_mur:
        beta_mur = np.load(out / 'beta_mur.npy')
    else:
        beta_mur, nmur, bad = build_mur(a.mur_root, y0, y1, a.workers, out)
        np.save(out / 'beta_mur.npy', beta_mur.astype('f4'))
        print(f'[MUR] 完成 {nmur} 个文件，失败 {len(bad)}', flush=True)

    if a.skip_ostia:
        beta_ostia = np.load(out / 'beta_ostia.npy')
    else:
        b_nat, lat_o, lon_o = build_ostia(a.ostia_nc, y0, y1, out)
        np.save(out / 'beta_ostia_native.npy', b_nat.astype('f4'))
        np.savez(out / 'ostia_native_grid.npz', lat=lat_o, lon=lon_o)
        beta_ostia = regrid_beta(b_nat, lat_o, lon_o, LAT.astype('f8'), LON.astype('f8'))
        np.save(out / 'beta_ostia.npy', beta_ostia.astype('f4'))
        print('[OSTIA] 插值到模型网格完成', flush=True)

    # ---- LLC 帧采样评估
    idx = json.loads((Path(a.llc_cache) / 'index.json').read_text())
    times_all = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    n = len(times_all)
    stride = max(1, n // a.n_eval_frames)
    sel = np.arange(0, n, stride)
    src = np.memmap(Path(a.llc_cache) / 'sst.dat', dtype='f4', mode='r', shape=(n, 701, 951))
    ys = np.asarray(src[sel], dtype='f4')
    times = times_all[sel]
    print(f'[EVAL] 采样 {len(sel)} 帧', flush=True)

    res = evaluate(ys, times, beta_llc, beta_mur, beta_ostia, ocean, sigma_llc)
    res['config'] = {'years': a.years, 'n_eval_frames': int(len(sel)),
                     'sigma_llc_degC': sigma_llc, 'mur_lon_offset_deg': 0.01,
                     'note': 'MUR 抽点索引取 grids.py 的 28400，实测对齐到 104.01E（偏移 0.01 度）'}
    (out / 'summary.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # 逐月 std 的"季节压缩"指标：max/min
    print('\n=== 残差 std (degC) ===')
    for k in ('llc', 'mur', 'ostia'):
        ms = [v for v in res[k]['monthly_std_degC'].values() if v]
        print(f"{k:6s} 全海 {res[k]['resid_std_degC']:.4f}  月比 {max(ms) / min(ms):.2f}"
              f"  ({min(ms):.3f}-{max(ms):.3f})  梯度 {res[k]['grad_mag_mean']:.5f}")
    print('\n=== 背景两两之差 ===')
    for k in ('diff_mur_minus_ostia', 'diff_mur_minus_llc', 'diff_ostia_minus_llc'):
        d = res[k]
        print(f"{k:24s} mean {d['mean_degC']:+.3f}  std {d['std_degC']:.3f}  max {d['max_abs_degC']:.3f}")


if __name__ == '__main__':
    main()
