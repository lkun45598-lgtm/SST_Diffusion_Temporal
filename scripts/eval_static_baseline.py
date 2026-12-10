"""静止时间平均 baseline 与扩散模型的配对对比（零训练）。

动机：流场诊断发现「12 帧直接平均」在 LLC 云洞内已有 0.155 °C。若它追平甚至超过扩散
模型，那么任何新增条件通道的增益都无从谈起。必须在**同一批 case、同一套掩码**下配对比较。

对每个已落盘 case（full_case*.npz）：
  - 用 metadata 里的 source_start_index / cloud_index 重建 12 帧观测（与推理时逐位相同）
  - 洞 = 目标帧海域里不可见的位置（与 npz 指标同口径）
  - 计算 4 个无学习基线：等权时间平均、时间中位、最近一次观测、线性插值
  - 与 npz 里已有的 pred（扩散，K 次采样均值）/ coarse / linear 并列

用法:
  python scripts/eval_static_baseline.py
输出:
  outputs/reports/static_baseline/{summary.json, README.md}
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.dataset import SSTDataset

SHOW = ROOT / "outputs/reports/full_llc_show"
OUT = ROOT / "outputs/reports/static_baseline"


def baselines(truth12, visible12, sea):
    """返回四个无学习预测（°C）；洞内无观测支撑处为 NaN。"""
    obs = np.where(visible12, truth12, np.nan)
    w = visible12.astype("f8")
    den = w.sum(0)
    mean = np.where(den > 0, np.nansum(obs, 0) / np.maximum(den, 1e-9), np.nan)
    with np.errstate(all="ignore"):
        median = np.nanmedian(np.where(visible12, truth12, np.nan), axis=0)
    # 最近一次观测：从目标帧往回找第一个有效帧
    T = truth12.shape[0]
    recent = np.full(sea.shape, np.nan)
    for k in range(T - 1, -1, -1):
        take = np.isnan(recent) & visible12[k]
        recent[take] = truth12[k][take]
    return dict(mean=mean, median=median, recent=recent)


def main():
    global SHOW, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--dir", default=str(SHOW), help="含 full_case*.npz 的推理结果目录")
    ap.add_argument("--out", default=str(OUT), help="输出目录")
    a = ap.parse_args()
    SHOW, OUT = Path(a.dir), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = a.cases or sorted(int(p.stem.replace("full_case", "")) for p in SHOW.glob("full_case*.npz"))

    rows = []
    for cid in cases:
        npz, js = SHOW / f"full_case{cid}.npz", SHOW / f"full_case{cid}.json"
        z, meta = np.load(npz), json.loads(js.read_text())
        ds = SSTDataset("llc", frames=12, patch=256, ratio=(0, 1), seed=20261205,
                        center="global", split=meta["split"], target="last", min_vis=False,
                        global_in=True, fusion=True, scale=meta.get("norm_scale"))
        truth12, valid12, visible12 = ds._full_masks(meta["source_start_index"], meta["cloud_index"])
        sea = valid12[-1]
        truth = truth12[-1]
        hole = sea & ~visible12[-1] & np.isfinite(truth)
        bl = baselines(truth12, visible12, sea)
        if "linear" in z.files:
            bl["linear"] = z["linear"].astype("f8")
        else:                                        # 旧 npz 没存线性基线，按 replot 同口径现算
            import importlib.util
            spec = importlib.util.spec_from_file_location("bl", ROOT / "scripts/baseline_interp.py")
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            bl["linear"] = mod.fill("linear", truth, visible12[-1], sea, fallback=ds.mu)
        bl["diffusion"] = z["pred"].astype("f8")
        bl["coarse"] = z["coarse"].astype("f8")

        # 12 帧全无观测的像素：没有任何时间基线可比，只能看模型自己
        empty = hole & ~visible12.any(0)
        e_rec = {}
        for name in ("diffusion", "coarse"):
            d = bl[name][empty] - truth[empty]; d = d[np.isfinite(d)]
            e_rec[name] = float(np.sqrt((d ** 2).mean())) if d.size else np.nan
        rec = dict(case=cid, date=meta["target"][:10], k=meta.get("k"),
                   empty_px=int(empty.sum()),
                   empty_rmse_diffusion=e_rec["diffusion"], empty_rmse_coarse=e_rec["coarse"],
                   hole_frac=float(hole.sum() / max(sea.sum(), 1)),
                   empty12=float(meta.get("empty12_fraction", np.nan)))
        # 公平口径：只在「所有方法都有值」的共同子集上比，否则覆盖率低的基线只算了容易像素
        common = hole.copy()
        for p in bl.values():
            common &= np.isfinite(p)
        for name, p in bl.items():
            d_full = (p[hole] - truth[hole]); d_full = d_full[np.isfinite(d_full)]
            d = (p[common] - truth[common]); d = d[np.isfinite(d)]
            rec[name] = dict(rmse=float(np.sqrt((d ** 2).mean())) if d.size else np.nan,
                             rmse_own=float(np.sqrt((d_full ** 2).mean())) if d_full.size else np.nan,
                             bias=float(d.mean()) if d.size else np.nan,
                             cover=float(np.isfinite(p[hole]).mean()),
                             n_common=int(common.sum()))
        rows.append(rec)
        print(f"case {cid} {rec['date']} 洞 {rec['hole_frac']*100:.0f}% 共同子集 {rec['diffusion']['n_common']}px | "
              f"模型 {rec['diffusion']['rmse']:.3f} | 平均 {rec['mean']['rmse']:.3f} "
              f"最近 {rec['recent']['rmse']:.3f} 线性 {rec['linear']['rmse']:.3f} "
              f"粗场 {rec['coarse']['rmse']:.3f} | 全空区 模型 {rec['empty_rmse_diffusion']:.3f} "
              f"粗场 {rec['empty_rmse_coarse']:.3f}", flush=True)

    json.dump(rows, open(OUT / "summary.json", "w"), indent=1)
    names = ["diffusion", "coarse", "mean", "median", "recent", "linear"]
    print("\n汇总（6 个 case 的中位/均值）")
    for n in names:
        v = np.array([r[n]["rmse"] for r in rows])
        print(f"  {n:>10}: 中位 {np.nanmedian(v):.3f} 均值 {np.nanmean(v):.3f}")


if __name__ == "__main__":
    main()
