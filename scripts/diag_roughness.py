"""高频/粗糙度诊断：真值 vs 模型 vs 粗场，并与真实 JAXA 晴空区对照。

用结构函数 S(L) = E[(f(x+L) − f(x))²]（L 为格距）衡量细尺度能量，避免 FFT 在
不规则云洞掩码上的泄漏问题。sqrt(S) 的单位是 °C，可直接读作"相邻 L 格的典型温差"。

要回答：
  R1 模型在洞内是不是比真值平滑？（sqrt(S) 在短 L 处偏低）
  R2 存盘的 pred 是 K 次采样均值，平滑有多少来自这个平均？（用 disagreement 估计）
  R3 **LLC 真值本身有多粗糙？**——与真实 JAXA 晴空区对照。若 LLC 明显更平滑，
     那"恢复高频"这件事在 LLC 上就没有正确的参照，必须换评估对象。

用法:
  python scripts/diag_roughness.py
输出:
  outputs/reports/roughness/{summary.json, README.md}
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.dataset import SSTDataset

SHOW = ROOT / "outputs/reports/full_llc_show"
OUT = ROOT / "outputs/reports/roughness"
LAGS = (1, 2, 4, 8, 16)


def structure(f, mask, lags=LAGS, axis=1):
    """沿指定轴的结构函数 sqrt(E[(f(x+L)-f(x))²])，只取两侧都有效的格点对。"""
    out = {}
    for L in lags:
        if axis == 1:
            a, b = f[:, :-L], f[:, L:]
            m = mask[:, :-L] & mask[:, L:]
        else:
            a, b = f[:-L, :], f[L:, :]
            m = mask[:-L, :] & mask[L:, :]
        d = (b - a)[m]
        d = d[np.isfinite(d)]
        out[L] = float(np.sqrt((d ** 2).mean())) if d.size else np.nan
    return out


def jaxa_reference(days=6):
    """真实 JAXA 晴空区的结构函数（作为"真实 SST 有多粗糙"的参照）。"""
    idx = json.load(open(ROOT / "cache/jaxa/index.json"))
    sst = np.memmap(ROOT / "cache/jaxa/sst.dat", "f4", "r", shape=(len(idx), 701, 951))
    ql = np.memmap(ROOT / "cache/jaxa/ql.dat", "u1", "r", shape=(len(idx), 701, 951))
    ocean = np.load(ROOT / "cache/target_mask.npz")["ocean"]
    step = max(1, len(idx) // days)
    acc = {L: [] for L in LAGS}
    for i in range(0, len(idx), step):
        f = np.asarray(sst[i]).astype("f8")
        m = np.isfinite(f) & (np.asarray(ql[i]) >= 4) & ocean
        if m.sum() < 50000:
            continue
        for L, v in structure(f, m).items():
            acc[L].append(v)
    return {L: float(np.nanmedian(v)) if v else np.nan for L, v in acc.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(SHOW), help="含 full_case*.npz 的目录")
    ap.add_argument("--tag", default="", help="输出文件名后缀，避免覆盖")
    a = ap.parse_args()
    src = Path(a.dir)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(src.glob("full_case*.npz")):
        cid = int(p.stem.replace("full_case", ""))
        meta = json.loads((p.with_suffix(".json")).read_text())
        z = np.load(p)
        ds = SSTDataset("llc", frames=12, patch=256, ratio=(0, 1), seed=20261205,
                        center="global", split=meta["split"], target="last", min_vis=False,
                        global_in=True, fusion=True, scale=meta.get("norm_scale"))
        truth12, valid12, visible12 = ds._full_masks(meta["source_start_index"], meta["cloud_index"])
        sea, truth = valid12[-1], truth12[-1]
        hole = sea & ~visible12[-1] & np.isfinite(truth)
        obs = sea & visible12[-1]
        pred, coarse = z["pred"].astype("f8"), z["coarse"].astype("f8")
        dis = z["disagreement"].astype("f8") if "disagreement" in z.files else np.full_like(pred, np.nan)
        rec = dict(case=cid, date=meta["target"][:10], k=meta.get("k"),
                   hole_px=int(hole.sum()),
                   truth_hole=structure(truth, hole), pred_hole=structure(pred, hole),
                   coarse_hole=structure(coarse, hole),
                   truth_obs=structure(truth, obs), pred_obs=structure(pred, obs),
                   # 采样离散度 vs 实际误差：判断"平滑"有多少来自 K 次平均
                   dis_mean=float(np.nanmean(dis[hole])) if np.isfinite(dis).any() else np.nan,
                   err_mean=float(np.mean(np.abs(pred[hole] - truth[hole]))))
        rows.append(rec)
        print(f"case {cid}: 洞内 L=1 真值 {rec['truth_hole'][1]:.4f} "
              f"模型 {rec['pred_hole'][1]:.4f} 粗场 {rec['coarse_hole'][1]:.4f} | "
              f"晴空区 真值 {rec['truth_obs'][1]:.4f} 模型 {rec['pred_obs'][1]:.4f} | "
              f"离散 {rec['dis_mean']:.3f} 误差 {rec['err_mean']:.3f}", flush=True)

    jx = jaxa_reference()
    print("\nJAXA 晴空区参照：", {L: round(v, 4) for L, v in jx.items()})
    json.dump(dict(cases=rows, jaxa=jx), open(OUT / f"summary{a.tag}.json", "w"), indent=1)

    print("\n汇总（6 case 中位，sqrt(S) 单位 °C）")
    print(f"{'L(格)':>6} {'LLC真值(洞)':>12} {'模型(洞)':>10} {'粗场(洞)':>10} "
          f"{'LLC真值(晴)':>12} {'模型(晴)':>10} {'JAXA(晴)':>10}")
    for L in LAGS:
        med = lambda k: float(np.nanmedian([r[k][L] for r in rows]))
        print(f"{L:>6} {med('truth_hole'):>12.4f} {med('pred_hole'):>10.4f} "
              f"{med('coarse_hole'):>10.4f} {med('truth_obs'):>12.4f} "
              f"{med('pred_obs'):>10.4f} {jx[L]:>10.4f}")
    print(f"\n{'case':>5} {'离散度':>8} {'实际误差':>9} {'离散/误差':>9}")
    for r in rows:
        print(f"{r['case']:>5} {r['dis_mean']:>8.3f} {r['err_mean']:>9.3f} "
              f"{r['dis_mean']/max(r['err_mean'],1e-9):>9.2f}")


if __name__ == "__main__":
    main()
