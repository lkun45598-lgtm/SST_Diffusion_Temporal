"""非学习插值基线：给扩散模型的云洞 RMSE 一个参照。

样本与 scripts/evaluate.py 完全相同（SSTDataset(seed=VAL_SEED) 的前 n 个），指标只在 L 区、单位 °C。
方法（只用 V 内观测，不碰真值）：
  mean     云洞填 patch 可见均值
  nearest  最近邻
  linear   Delaunay 线性插值（凸包外退回最近邻）
  gauss    归一化高斯卷积 sum(G*yV)/sum(G*V)，多尺度取最小可用尺度（σ=2,4,8,16,32,64 像素）

用法：python scripts/baseline_interp.py --stage mur --n 8
"""
import argparse, os, sys

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import distance_transform_edt, gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset  # noqa: E402

VAL_SEED = 20261205          # 必须与 evaluate.py / plot_recon.py 相同


def fill(method, y, V, E):
    """y 为 °C（V 外无意义），V/E bool；返回整幅填充场。"""
    if method == "mean":
        return np.full_like(y, y[V].mean())
    if method == "nearest":
        _, (iy, ix) = distance_transform_edt(~V, return_indices=True)
        return y[iy, ix]
    if method == "linear":
        pts = np.argwhere(V)
        tgt = np.argwhere(E & ~V)
        out = fill("nearest", y, V, E)
        v = griddata(pts, y[V], tgt, method="linear")
        ok = np.isfinite(v)
        out[tgt[ok, 0], tgt[ok, 1]] = v[ok]
        return out
    if method == "gauss":
        Vf = V.astype(np.float64)
        yv = np.where(V, y, 0.0)
        out = np.full(y.shape, np.nan)
        for s in (2, 4, 8, 16, 32, 64):          # 小尺度优先，保留能保留的细节
            num, den = gaussian_filter(yv, s), gaussian_filter(Vf, s)
            ok = np.isnan(out) & (den > 0.05)
            out[ok] = num[ok] / den[ok]
        out[np.isnan(out)] = y[V].mean()
        return out
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="mur", choices=["mur", "llc"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--patch", type=int, default=256)
    a = ap.parse_args()

    ds = SSTDataset(a.stage, patch=a.patch, frames=1, length=10 ** 6, seed=VAL_SEED)
    mu, scale = ds.mu, ds.scale
    methods = ["mean", "nearest", "linear", "gauss"]
    err = {m: [] for m in methods}           # 每样本 (rmse, mae, bias)
    for i in range(a.n):
        b = ds[i]
        gt = b["x"][0, 0].numpy() * scale + mu
        V, E, L = (b[k][0, 0].numpy() > 0.5 for k in ("V", "E", "L"))
        for m in methods:
            d = fill(m, gt, V, E)[L] - gt[L]
            err[m].append((np.sqrt(np.mean(d ** 2)), np.mean(np.abs(d)), np.mean(d)))
        print(f"样本 {i}: 云洞 {L.sum()} px（占海域 {L.sum()/E.sum():.0%}）  " +
              "  ".join(f"{m} {err[m][-1][0]:.3f}" for m in methods), flush=True)

    print(f"\n## 插值基线 / {a.stage} / n={a.n}（seed {VAL_SEED}，L 区，°C，样本平均）\n")
    print("| 方法 | RMSE | MAE | 平均偏差 |\n|---|---|---|---|")
    for m in methods:
        r = np.array(err[m]).mean(0)
        print(f"| {m} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:+.3f} |")


if __name__ == "__main__":
    main()
