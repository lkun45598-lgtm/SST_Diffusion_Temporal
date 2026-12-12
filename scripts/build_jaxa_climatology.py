"""拟合 JAXA 自己的逐像素年+半年谐波气候态（推理/微调用，替代 C_LLC）。

为什么必须单独拟合
------------------
训练在 LLC 上用 C_LLC，自洽。但 C_LLC 是 LLC 自由运行的季节循环：在真实 JAXA 晴空
像素上实测残差 std 1.20 °C，而 MUR 气候态是 1.04 °C；年相位差 8.2 天，季节偏差年振幅
0.767 °C（20261211_jaxa_background）。直接拿 C_LLC 去减 JAXA 会把这点偏差喂进模型。
所以推理/微调要用 JAXA 自己拟合的气候态。

做法
----
只读 cache/jaxa（已有 sst.dat / ql.dat），按 --step-hours 抽样，逐像素累积 5 项基的
法方程，最后一次性求解。不复制 222 GB 缓存；只产出 (5,701,951) 的常数项 + 归一化尺度。

输出 outputs/reports/<run>/climatology.npz：
  beta  (5,701,951) float32   逐像素谐波系数（度为 doy 的函数，见 annual_basis）
  count (701,951)   float32   每像素有效观测数
  ocean (701,951)   bool
  resid_std_degC   标量       有效像素上的残差 std（归一化分母）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHAPE = (701, 951)
_G = {}


def annual_basis(doy):
    """与 build_llc_anomaly_cache 一致的 5 项基（doy 为 1..366 的整数）。"""
    h = (doy - 1) * 24.0
    ta = 2 * np.pi * h / (365.25 * 24.0)
    return np.array([1.0, np.sin(ta), np.cos(ta), np.sin(2 * ta), np.cos(2 * ta)], 'f8')


def job(items):
    """items: [(i, doy)]。累积一/二阶矩，返回 (NX, Ny, cnt)。"""
    sst, ql, ocean = _G['sst'], _G['ql'], _G['ocean']
    P = SHAPE[0] * SHAPE[1]
    NX = np.zeros((5, 5, P), 'f8')
    Ny = np.zeros((5, P), 'f8')
    cnt = np.zeros(P, 'f4')
    for i, doy in items:
        v = np.asarray(sst[i]).ravel()
        q = np.asarray(ql[i]).ravel()
        ok = np.isfinite(v) & (q >= 4) & ocean.ravel()
        if not ok.any():
            continue
        x = annual_basis(doy)
        NX += np.outer(x, x)[:, :, None] * ok[None, None, :]
        Ny[:, ok] += x[:, None] * v[ok]
        cnt[ok] += 1
    return NX, Ny, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jaxa-cache', default=str(ROOT / 'cache' / 'jaxa'))
    ap.add_argument('--llc-diag', default=str(ROOT / 'outputs/reports/20261211_llc_hourly_climatology'))
    ap.add_argument('--out', default=str(ROOT / 'outputs/reports/20261212_jaxa_anom'))
    ap.add_argument('--step-hours', type=int, default=6)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--min-count', type=int, default=50, help='像素有效样本少于此数则弃用')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    idx = json.loads((Path(a.jaxa_cache) / 'index.json').read_text())
    meta = json.loads((Path(a.jaxa_cache) / 'meta.json').read_text())
    assert tuple(meta['grid']) == SHAPE, meta
    n = meta['n']
    times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
    ocean = np.load(Path(a.llc_diag) / 'climatology_harmonics.npz')['ocean'].astype(bool)

    sel = np.arange(0, n, a.step_hours)
    doys = ((times[sel] - times[sel].astype('datetime64[Y]').astype('datetime64[s]'))
            .astype('timedelta64[h]').astype('i8') // 24 + 1)
    items = [(int(i), int(min(d, 366))) for i, d in zip(sel, doys)]
    print(f'[JAXA-CLIM] 抽样 {len(items)} 帧（每 {a.step_hours} 小时），海洋像素 {int(ocean.sum())}', flush=True)

    _G['sst'] = np.memmap(Path(a.jaxa_cache) / 'sst.dat', 'f4', 'r', shape=(n,) + SHAPE)
    _G['ql'] = np.memmap(Path(a.jaxa_cache) / 'ql.dat', 'u1', 'r', shape=(n,) + SHAPE)
    _G['ocean'] = ocean

    nc = max(1, a.workers * 2)
    chunks = [items[k::nc] for k in range(nc)]
    P = SHAPE[0] * SHAPE[1]
    NX = np.zeros((5, 5, P), 'f8'); Ny = np.zeros((5, P), 'f8'); cnt = np.zeros(P, 'f4')
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, (cx, cy, cc) in enumerate(pool.imap_unordered(job, chunks, chunksize=1)):
            NX += cx; Ny += cy; cnt += cc
            print(f'[JAXA-CLIM] chunk {k + 1}/{nc}', flush=True)

    A = NX.transpose(2, 0, 1).copy(); b = Ny.T.copy()
    A += 1e-6 * np.eye(5)[None]
    beta = np.linalg.solve(A, b[..., None])[..., 0].astype('f4')   # (P,5)
    beta = beta.reshape(SHAPE[0], SHAPE[1], 5)
    good = cnt.reshape(SHAPE) >= a.min_count
    beta[~good] = np.nan
    print(f'[JAXA-CLIM] 样本中位 {np.median(cnt):.0f}，弃用像素 {int((~good).sum())}', flush=True)

    # 残差 std：再流一遍抽样帧（只取有效像素，代价可接受）
    beta_flat = beta.reshape(-1, 5)
    s = ss = c = 0.0
    for i, doy in items:
        v = np.asarray(_G['sst'][i]).ravel()
        q = np.asarray(_G['ql'][i]).ravel()
        ok = np.isfinite(v) & (q >= 4) & np.isfinite(beta_flat[:, 0])
        if not ok.any():
            continue
        C = annual_basis(doy) @ beta_flat[ok].T
        r = v[ok] - C
        s += r.sum(); ss += (r * r).sum(); c += r.size
    mean = s / c
    resid = float(np.sqrt(ss / c - mean ** 2))
    print(f'[JAXA-CLIM] 残差 mean {mean:+.4f}  std {resid:.4f} °C', flush=True)

    np.savez_compressed(out / 'climatology.npz', beta=beta.astype('f4'),
                        count=cnt.reshape(SHAPE), ocean=ocean,
                        ocean_jaxa=ocean & good.reshape(SHAPE),
                        resid_std_degC=np.float32(resid))
    (out / 'summary.json').write_text(json.dumps(dict(
        step_hours=a.step_hours, frames=len(items), min_count=a.min_count,
        resid_mean_degC=float(mean), resid_std_degC=resid,
        pixels_used=int(good.sum()), ocean_pixels=int(ocean.sum()),
    ), indent=2, ensure_ascii=False))
    print('[JAXA-CLIM] 写出', out / 'climatology.npz')


if __name__ == '__main__':
    main()
