"""全空区 / 远观测区误差的结构诊断（零训练、纯 CPU）。

  D1 误差随「到最近观测的距离」怎么变？——区分「信息天花板」与「模型没把观测传过去」。
  D2 残差 r = pred − coarse 的行为——网络在远处是否在自造结构。
  D3 距离分档的最优线性融合 oracle：w·pred + (1−w)·coarse，后处理还能拿回多少。
     这一档的 w* 正是「按局部观测支撑自适应」的可实现形式，直接对应研究问题。

用法:
  python scripts/diag_empty_region.py
输出:
  outputs/reports/empty_region/{per_case.json, summary.json}
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.dataset import SSTDataset

SHOW = ROOT / "outputs/reports/full_llc_show"
OUT = ROOT / "outputs/reports/empty_region"
BINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 1e9)]


def run_case(cid):
    meta = json.loads((SHOW / f"full_case{cid}.json").read_text())
    z = np.load(SHOW / f"full_case{cid}.npz")
    ds = SSTDataset("llc", frames=12, patch=256, ratio=(0, 1), seed=20261205,
                    center="global", split=meta["split"], target="last", min_vis=False,
                    global_in=True, fusion=True, scale=meta.get("norm_scale"))
    truth12, valid12, visible12 = ds._full_masks(meta["source_start_index"], meta["cloud_index"])
    sea, truth = valid12[-1], truth12[-1]
    pred, coarse = z["pred"].astype("f8"), z["coarse"].astype("f8")
    hole = sea & ~visible12[-1] & np.isfinite(truth)
    obs_any = visible12.any(0) & sea
    empty = hole & ~obs_any

    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~obs_any) * 0.02 * 111.0          # km

    out = dict(case=cid, date=meta["target"][:10], k=meta.get("k"),
               hole_px=int(hole.sum()), empty_px=int(empty.sum()),
               empty_frac=float(empty.sum() / max(hole.sum(), 1)), bins=[])
    for lo, hi in BINS:
        m = hole & (dist >= lo) & (dist < hi) & np.isfinite(pred) & np.isfinite(coarse)
        if not m.any():
            continue
        ep, ec = pred[m] - truth[m], coarse[m] - truth[m]
        out["bins"].append(dict(
            lo=lo, hi=(None if hi > 1e8 else hi), n=int(m.sum()),
            spp=float((ep ** 2).sum()), scc=float((ec ** 2).sum()),
            spc=float((ep * ec).sum()),
            rmse_model=float(np.sqrt((ep ** 2).mean())),
            rmse_coarse=float(np.sqrt((ec ** 2).mean())),
            r_absmean=float(np.abs(pred[m] - coarse[m]).mean())))
    if empty.any():
        r = pred[empty] - coarse[empty]
        de = pred[empty] - truth[empty]
        out["empty"] = dict(r_absmean=float(np.abs(r).mean()), r_std=float(r.std()),
                            err_absmean=float(np.abs(de).mean()),
                            ratio=float(np.abs(r).mean() / max(np.abs(de).mean(), 1e-9)))
    return out


def main():
    global SHOW, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--dir", default=str(SHOW), help="含 full_case*.npz 的推理结果目录")
    ap.add_argument("--out", default=str(OUT), help="输出目录")
    a = ap.parse_args()
    SHOW, OUT = Path(a.dir), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = a.cases or sorted(int(p.stem.replace("full_case", ""))
                              for p in SHOW.glob("full_case*.npz"))
    recs = [r for r in (run_case(c) for c in cases) if r]
    json.dump(recs, open(OUT / "per_case.json", "w"), indent=1)

    print("\nD1 误差 vs 到最近观测的距离（所有 case 合并）")
    print(f"{'距离(km)':>12} {'像素数':>8} {'模型RMSE':>9} {'粗场RMSE':>9} {'模型−粗场':>9}")
    agg = {}
    for lo, hi in BINS:
        n = spp = scc = spc = 0
        for r in recs:
            for b in r["bins"]:
                if b["lo"] == lo:
                    n += b["n"]; spp += b["spp"]; scc += b["scc"]; spc += b["spc"]
        if not n:
            continue
        rm, rc = np.sqrt(spp / n), np.sqrt(scc / n)
        w = (scc - spc) / max(spp + scc - 2 * spc, 1e-12)           # 最小二乘最优融合权重
        rb = np.sqrt(max(w * w * spp + (1 - w) ** 2 * scc + 2 * w * (1 - w) * spc, 0) / n)
        tag = f"{lo}-{'inf' if hi > 1e8 else int(hi)}"
        print(f"{tag:>12} {n:>8} {rm:>9.3f} {rc:>9.3f} {rm - rc:>+9.3f}   "
              f"最优w={w:.2f} 融合RMSE={rb:.3f}")
        agg[tag] = dict(n=n, rmse_model=rm, rmse_coarse=rc, w_opt=float(w), rmse_blend=float(rb))

    print("\nD2 残差 r = pred − coarse 在全空区的行为")
    for r in recs:
        e = r.get("empty")
        if e:
            print(f"  case {r['case']:>3} 全空 {r['empty_px']:>7}px({r['empty_frac']*100:.0f}% of 洞) "
                  f"|r|均值 {e['r_absmean']:.3f}  |误差|均值 {e['err_absmean']:.3f}  比例 {e['ratio']:.2f}")

    json.dump(agg, open(OUT / "summary.json", "w"), indent=1)
    print("\n写出", OUT / "per_case.json", OUT / "summary.json")


if __name__ == "__main__":
    main()
