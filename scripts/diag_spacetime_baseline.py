"""E0 评价补丁：与模型信息范围相近的整场时空基线（纯 CPU，不加载网络）。

在同一批固定 case、同一掩码上算三种不学参数的基线，供与扩散模型配对比较：

  persistence   每个像素取窗口内最近一次观测值；窗内从未观测的像素用 mu 兜底
  temporal      帧距离高斯加权的历史观测（= evaluate.py 的 baseline_temporal）
  linear        只用目标帧的观测做空间线性插值（= evaluate.py 的 baseline_linear，
                用于与已有 b1j_*.json 交叉核对，数字必须一致）

用法：
  SST_EVAL_IDS=outputs/reports/20261207_b1_joint/ids16.json \
  python scripts/diag_spacetime_baseline.py --ckpt outputs/experiments/XXX/ckpt_last.pt \
      --out outputs/reports/20261208_e0_baseline
"""
import argparse, importlib.util, json, os, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset, load_norm
from training.cond_edm import build_model


def _load(path, name):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


make_cond = _load("train.py", "proj_train").make_cond
_bl = _load("scripts/baseline_interp.py", "proj_baseline")


def persistence(yT, VT, t, fallback):
    """每像素取 [0, t] 内最近一次观测；窗内没观测过 → fallback。"""
    T = VT.shape[0]
    out = np.full(yT.shape[1:], fallback, dtype=np.float64)
    seen = np.zeros(yT.shape[1:], dtype=bool)
    for k in range(t, -1, -1):           # 从当前帧往回，先写者优先（即最近的）
        v = VT[k] & ~seen
        out[v] = yT[k][v]
        seen |= VT[k]
    return out


def metrics(pred_c, gt_c, mask):
    valid = mask & np.isfinite(pred_c) & np.isfinite(gt_c)
    if not valid.any():
        return np.nan
    return float(np.sqrt(((pred_c[valid] - gt_c[valid]) ** 2).mean()))


def bucket(v):
    return "empty" if v == 0 else ("near" if v <= 0.05 else ("mid" if v <= 0.2 else "obs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="只用来读 config（patch/frames/center/scale），不加载权重")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ratio", type=float, nargs=2, default=(0.0, 1.0))
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    patch, frames = int(cfg.get("patch", 256)), int(cfg.get("frames", 12))
    fusion = bool(cfg.get("fusion", False))
    scale = cfg.get("norm_scale") or load_norm()[1]
    ds = SSTDataset(cfg.get("stage", "llc"), patch=patch, frames=frames, length=10 ** 6, seed=20261205,
                    center=cfg.get("center", "global"), scale=scale, split=a.split, ratio=tuple(a.ratio),
                    global_ctx=bool(cfg.get("global_ctx", False)),
                    gctx_gy=int((cfg.get("gctx") or [96, 72])[0]),
                    gctx_gx=int((cfg.get("gctx") or [96, 72])[1]),
                    target=cfg.get("target", "last"), min_vis=bool(cfg.get("min_vis", True)),
                    global_in=fusion, fusion=fusion)
    ids = json.load(open(os.environ["SST_EVAL_IDS"]))
    t0 = frames - 1

    rows = []
    for i in ids:
        batch = {k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        x, _, L = make_cond(batch)
        tn = 0 if fusion else t0
        mask = L[tn, 0].numpy() > 0.5
        mu = float(batch["mu"])
        gt_c = x[tn, 0].numpy() * scale + mu
        yT = batch["x"][0, :, 0].numpy() * scale + mu
        VT = batch["V"][0, :, 0].numpy() > 0.5
        ET = batch["E"][0, :, 0].numpy() > 0.5
        yT = np.where(VT, yT, 0.0)
        vis = float(VT[t0].sum() / max(ET[t0].sum(), 1))

        preds = {
            "persistence_mu": persistence(yT, VT, t0, mu),
            "persistence_lin": persistence(yT, VT, t0, np.nan),
            "temporal": _bl.fill_temporal(yT, VT, t0, ET[t0], base="linear", fallback=mu),
            "linear": _bl.fill("linear", yT[t0], VT[t0], ET[t0], fallback=mu),
        }
        # persistence_lin：窗内从未观测的像素改用目标帧空间线性插值兜底
        lin = preds["linear"]
        p = preds.pop("persistence_lin")
        p = np.where(np.isfinite(p), p, lin)
        preds["persistence_lin"] = p

        for name, pr in preds.items():
            rows.append(dict(sample=i, key=name, vis=vis, rmse=metrics(pr, gt_c, mask),
                             npx=int(mask.sum())))

    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "baseline_cases.json"), "w"), indent=1)
    names = ["persistence_mu", "persistence_lin", "temporal", "linear"]
    bins = ["empty", "near", "mid", "obs"]
    md = ["# E0 时空基线（16 固定 case，`" + a.split + "`，patch "
          f"{patch}，T={frames}）", "",
          "RMSE 单位 °C，只在 L 区（被遮挡且有真值）计算；分档按目标帧 patch 可见率。", "",
          "| 基线 | " + " | ".join(bins) + " | 全体 |", "|---|" + "---|" * (len(bins) + 1)]
    for n in names:
        cells = []
        for b in bins:
            v = [r["rmse"] for r in rows if r["key"] == n and bucket(r["vis"]) == b]
            v = [q for q in v if q == q]
            cells.append(f"{np.mean(v):.3f} ({len(v)})" if v else "–")
        allv = [r["rmse"] for r in rows if r["key"] == n]
        cells.append(f"{np.nanmean(allv):.3f}")
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md += ["", "`linear` 一行应与 `b1j_*_k8.json` 里 `baseline_linear` 的对应分档一致，用来交叉校验。"]
    open(os.path.join(a.out, "baseline_cases.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
