"""第一步诊断：持续缺测时长与历史观测的有效性（纯 CPU，只读缓存）。

A. 真实 JAXA：目标时刻缺测像素“距最近一次有效观测”多久；过去 12/24/42/72 h 分别能补多少；
   256×256 patch 级别：12 h 全空 patch 占比，以及这些 patch 在 24/42/72 h 窗口里能补回多少像素。
   取多个季节的连续 7 天块，逐小时滚动更新“最近观测时刻”，用真实时间戳计龄（有缺帧也不算错）。
B. LLC：同一位置 SST 随时间间隔的变化。RMS(x(t)-x(t-Δ)) 与滞后相关，
   分 沿岸(离岸 ≤20 km) / 锋面(大尺度梯度前 10%) / 开阔海，且把场拆成大尺度(高斯 σ=10 px≈20 km)
   与细尺度(残差)分别统计——对应"尺度相关时间窗口"的问题。

用法：python scripts/diag_persistence.py --out outputs/reports/<tag>
"""
import argparse, json, os, sys
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids  # noqa: E402

H, W = grids.SHAPE
P = 256
WINDOWS = [12, 24, 42, 72]


def load(src):
    d = os.path.join(ROOT, "cache", src)
    idx = json.load(open(os.path.join(d, "index.json")))
    t = np.array([np.datetime64(e["time"], "h") for e in idx])
    sst = np.memmap(os.path.join(d, "sst.dat"), "f4", "r", shape=(len(idx), H, W))
    ql = (np.memmap(os.path.join(d, "ql.dat"), "u1", "r", shape=(len(idx), H, W))
          if src == "jaxa" else None)
    done = np.load(os.path.join(d, "done.npy"))
    return t, sst, ql, done


def patch_grid(ocean):
    """步长 128 的 256 patch 网格，只保留海域 ≥50% 的块（与训练 MIN_OCEAN 同量级）。"""
    out = []
    for y in list(range(0, H - P + 1, 128)) + [H - P]:
        for x in list(range(0, W - P + 1, 128)) + [W - P]:
            if ocean[y:y + P, x:x + P].mean() >= 0.5:
                out.append((y, x))
    return sorted(set(out))


def part_jaxa(ocean, nblocks, block_h, rng):
    t, sst, ql, done = load("jaxa")
    warm = max(WINDOWS)
    # 均匀铺开的块起点（覆盖不同年份/季节）
    starts = np.linspace(0, len(t) - block_h - warm - 1, nblocks).astype(int)
    patches = patch_grid(ocean)
    pix_age = []                       # 目标时刻缺测海洋像素的“距上次观测小时数”（inf=72h 内无）
    vis_now = []
    p_rows = []
    for s in starts:
        last = np.full((H, W), -np.inf)                    # 最近有效观测的时间（小时，相对 epoch）
        hist = []                                           # 最近 warm 小时的有效掩码（patch 统计用）
        t0 = t[s]
        for i in range(s, s + warm + block_h):
            if (t[i] - t0) > np.timedelta64(warm + block_h + 24, "h"):
                break
            th = (t[i] - t0).astype(int)
            v = (np.isfinite(sst[i]) & (ql[i] >= 4) & ocean) if done[i] else np.zeros((H, W), bool)
            hist.append((th, v))
            hist = [(a, b) for a, b in hist if th - a < warm]
            if i - s < warm:
                last[v] = th
                continue
            # —— 目标时刻 th：只用 th 之前（不含 th）的历史，与模型因果设定一致
            miss = ocean & ~v
            age = th - last                                  # 历史中最近观测距今
            age[~np.isfinite(age)] = np.inf
            if (i - s) % 6 == 0:                             # 每 6 h 取一个目标时刻，降低自相关
                pix_age.append(np.minimum(age[miss], 999).astype("f4"))
                vis_now.append(v.sum() / ocean.sum())
                for (y, x) in patches:
                    sl = (slice(y, y + P), slice(x, x + P))
                    eo = ocean[sl]
                    a = age[sl][eo]
                    vt = v[sl][eo]
                    # 12 h 窗口含目标帧本身：目标帧 + 前 11 h
                    row = dict(t=str(t[i]), y=y, x=x, vis_t=float(vt.mean()))
                    for w in WINDOWS:
                        row[f"cov{w}"] = float((vt | (a <= w - 1)).mean())
                    p_rows.append(row)
            last[v] = th
    pix_age = np.concatenate(pix_age)
    res = dict(n_targets=len(vis_now), vis_rate_mean=float(np.mean(vis_now)),
               miss_pixels=int(pix_age.size))
    for w in WINDOWS:
        res[f"miss_recovered_within_{w - 1}h_before"] = float((pix_age <= w - 1).mean())
    res["age_quantiles_h"] = {q: float(np.quantile(pix_age, q)) for q in (0.25, 0.5, 0.75, 0.9)}
    # 分小时直方图（1..72）
    res["age_hist"] = {int(k): float((pix_age == k).mean()) for k in range(1, 73)}
    # patch 级
    cov = {w: np.array([r[f"cov{w}"] for r in p_rows]) for w in WINDOWS}
    empty12 = cov[12] == 0
    res["patch"] = dict(
        n=len(p_rows),
        frac_empty_t=float(np.mean([r["vis_t"] == 0 for r in p_rows])),
        frac_empty_12h=float(empty12.mean()),
        frac_cov12_lt5pct=float((cov[12] < 0.05).mean()),
        **{f"empty12_cov{w}_mean": float(cov[w][empty12].mean()) if empty12.any() else None
           for w in WINDOWS[1:]},
        **{f"empty12_still_empty_{w}h": float((cov[w][empty12] == 0).mean()) if empty12.any() else None
           for w in WINDOWS[1:]},
        **{f"all_cov{w}_mean": float(cov[w].mean()) for w in WINDOWS})
    return res, p_rows


def part_llc(ocean, nref, rng):
    t, sst, _, done = load("llc")
    lags = [1, 2, 3, 6, 12, 24, 36, 42, 72]
    land = ~ocean
    dist = ndimage.distance_transform_edt(~land)              # 到陆地的格点距离（0.02°≈2 km）
    coast = ocean & (dist <= 10)
    acc = {}
    good_ref = [i for i in range(max(lags), len(t)) if done[i]]
    refs = rng.choice(good_ref, nref, replace=False)
    for i in refs:
        x0 = np.asarray(sst[i], "f8")
        m0 = np.isfinite(x0) & ocean
        f0 = np.where(m0, x0, np.nanmean(x0[m0]))
        L0 = ndimage.gaussian_filter(f0, 10)
        S0 = f0 - L0
        gy, gx = np.gradient(L0)
        g = np.hypot(gy, gx)
        front = m0 & ~coast & (g >= np.quantile(g[m0 & ~coast], 0.9))
        regions = dict(coast=coast & m0, front=front, open=m0 & ~coast & ~front)
        for lag in lags:
            j = i - lag
            if not done[j] or (t[i] - t[j]) != np.timedelta64(lag, "h"):
                continue
            x1 = np.asarray(sst[j], "f8")
            m = m0 & np.isfinite(x1)
            f1 = np.where(m, x1, f0)
            L1 = ndimage.gaussian_filter(f1, 10)
            S1 = f1 - L1
            for rn, rm in regions.items():
                r = rm & m
                if r.sum() < 100:
                    continue
                for comp, (a, b) in dict(full=(f0, f1), large=(L0, L1), small=(S0, S1)).items():
                    d = a[r] - b[r]
                    # 去掉区域平均差后再算相关：避免日变化整体偏移掩盖结构相关
                    aa, bb = a[r] - a[r].mean(), b[r] - b[r].mean()
                    c = float((aa * bb).sum() / np.sqrt((aa ** 2).sum() * (bb ** 2).sum() + 1e-12))
                    k = (rn, comp, lag)
                    acc.setdefault(k, []).append((float(np.sqrt((d ** 2).mean())), c,
                                                  float(np.std(a[r]))))
    out = {}
    for (rn, comp, lag), v in sorted(acc.items()):
        v = np.array(v)
        out.setdefault(rn, {}).setdefault(comp, {})[lag] = dict(
            rms_diff=float(v[:, 0].mean()), corr=float(v[:, 1].mean()),
            std=float(v[:, 2].mean()), n=len(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jaxa-blocks", type=int, default=24)
    ap.add_argument("--block-h", type=int, default=168)
    ap.add_argument("--llc-ref", type=int, default=60)
    ap.add_argument("--skip", choices=["jaxa", "llc", "none"], default="none")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(20261207)
    ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"].astype(bool)
    if a.skip != "jaxa":
        rj, rows = part_jaxa(ocean, a.jaxa_blocks, a.block_h, rng)
        json.dump(rj, open(os.path.join(a.out, "jaxa_persistence.json"), "w"), indent=1)
        json.dump(rows, open(os.path.join(a.out, "jaxa_patch_rows.json"), "w"))
        print(json.dumps({k: v for k, v in rj.items() if k != "age_hist"}, indent=1), flush=True)
    if a.skip != "llc":
        rl = part_llc(ocean, a.llc_ref, rng)
        json.dump(rl, open(os.path.join(a.out, "llc_decorrelation.json"), "w"), indent=1)
        for rn, d in rl.items():
            for comp, dd in d.items():
                print(rn, comp, {lag: (round(v["rms_diff"], 3), round(v["corr"], 3)) for lag, v in dd.items()})


if __name__ == "__main__":
    main()
