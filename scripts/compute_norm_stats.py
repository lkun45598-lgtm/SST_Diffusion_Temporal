"""归一化统计：从缓存抽样算 mu / scale（°C），写入 configs/data/norm.yaml。

原则（AGENTS.md §2）：三阶段共用同一组 mu/scale，物理意义不变。
基准源默认 MUR（Stage 1 数据）；LLC / JAXA 只算对照数字，不参与取值。
只统计联合海洋掩码内的有效像素；JAXA 另加 quality_level >= 4。

用法: python scripts/compute_norm_stats.py [--n 400] [--base mur]
"""
import argparse, json, os, sys
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids

OUT = os.path.join(ROOT, "configs", "data", "norm.yaml")


def stat(source, n, ocean, rng, jaxa_done_only=True):
    d = os.path.join(ROOT, "cache", source)
    idx = json.load(open(os.path.join(d, "index.json")))
    N = len(idx)
    sst = np.memmap(os.path.join(d, "sst.dat"), "f4", "r", shape=(N, *grids.SHAPE))
    ql = (np.memmap(os.path.join(d, "ql.dat"), "u1", "r", shape=(N, *grids.SHAPE))
          if source == "jaxa" else None)
    pool = np.arange(N)
    if source == "jaxa" and jaxa_done_only:            # 构建中：只取已完成帧
        pool = np.where(np.load(os.path.join(d, "done.npy")))[0]
    pick = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
    s1 = s2 = 0.0
    cnt = 0
    lo, hi = np.inf, -np.inf
    qs = []
    for i in pick:
        x = np.asarray(sst[i])
        m = np.isfinite(x) & ocean
        if ql is not None:
            m &= np.asarray(ql[i]) >= 4
        v = x[m].astype("f8")
        if v.size == 0:
            continue
        s1 += v.sum(); s2 += (v * v).sum(); cnt += v.size
        lo, hi = min(lo, v.min()), max(hi, v.max())
        qs.append(np.percentile(v[:: max(1, v.size // 2000)], [0.5, 50, 99.5]))
    mu = s1 / cnt
    sd = float(np.sqrt(s2 / cnt - mu * mu))
    q = np.mean(qs, axis=0)
    return dict(mean=float(mu), std=sd, min=float(lo), max=float(hi),
                p005=float(q[0]), p50=float(q[1]), p995=float(q[2]),
                frames=int(len(pick)), pixels=int(cnt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--base", default="mur", choices=["mur", "llc", "jaxa"])
    a = ap.parse_args()
    rng = np.random.default_rng(20261204)
    ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"]
    res = {}
    for s in ["mur", "llc", "jaxa"]:
        try:
            res[s] = stat(s, a.n, ocean, rng)
            print(s, res[s], flush=True)
        except Exception as e:
            print(f"[skip {s}] {type(e).__name__}: {e}")
    b = res[a.base]
    # mu 取基准源均值；scale 取基准源标准差，取整到 0.01 以便人读
    cfg = dict(unit="degC", base_source=a.base,
               mu=round(b["mean"], 3), scale=round(b["std"], 3),
               formula="x_norm = (x_degC - mu) / scale",
               stats=res,
               note="三阶段共用；缺失用 NaN+mask，归一化后缺失位置填 0 并由 mask 通道区分")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    yaml.safe_dump(cfg, open(OUT, "w"), allow_unicode=True, sort_keys=False)
    print("wrote", OUT)
