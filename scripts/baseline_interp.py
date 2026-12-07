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


def fill(method, y, V, E, fallback=np.nan):
    """y 为 °C（V 外无意义），V/E bool；返回整幅填充场。

    观测点不足 3 个（本地全缺失）时插值无定义，整幅返回 fallback（评估时传全局 mu，
    即"无观测就猜气候均值"，让基线与模型在同一批像素上配对）。
    """
    if int(V.sum()) < 3:
        return np.full(y.shape, fallback, dtype=np.float64)
    if method == "mean":
        return np.full_like(y, y[V].mean())
    if method == "nearest":
        _, (iy, ix) = distance_transform_edt(~V, return_indices=True)
        return y[iy, ix]
    if method == "linear":
        pts = np.argwhere(V)
        tgt = np.argwhere(E & ~V)
        out = fill("nearest", y, V, E)
        try:
            v = griddata(pts, y[V], tgt, method="linear")
        except Exception:                           # 点全部共线等退化情形：保留最近邻
            v = np.full(len(tgt), np.nan)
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


def fill_temporal(yT, VT, t, E, base="nearest", sig_t=1.0, fallback=np.nan):
    """多帧基线：目标帧 t 的云洞，用同一像素在其它帧的观测补。

    yT/VT 为 (T,P,P) 的 °C 场与可见掩码；只用观测，不碰真值。
    base 决定"整窗都看不见"的像素怎么兜底（nearest/linear）。
    时间权重按帧距离高斯衰减，越近的帧越可信。
    """
    T = yT.shape[0]
    w = np.exp(-0.5 * ((np.arange(T) - t) / sig_t) ** 2)
    wn = (VT.astype(np.float64) * w[:, None, None])
    num = (np.where(VT, yT, 0.0) * wn).sum(0)
    den = wn.sum(0)
    out = fill(base, yT[t], VT[t], E, fallback)       # 兜底先铺满
    ok = den > 1e-8                                   # 至少有一帧看见
    filled = np.where(ok, num / np.maximum(den, 1e-8), out)
    # 完全没观测的像素仍用兜底值
    return np.where(ok, filled, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="mur", choices=["mur", "llc"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--frames", type=int, default=1, help=">1 时加时间基线，指标只算中间帧")
    ap.add_argument("--sig-t", type=float, default=1.0)
    a = ap.parse_args()

    ds = SSTDataset(a.stage, patch=a.patch, frames=a.frames, length=10 ** 6, seed=VAL_SEED)
    mu, scale = ds.mu, ds.scale
    methods = ["mean", "nearest", "linear", "gauss"]
    if a.frames > 1:
        methods += ["temporal", "temporal+linear"]
    t0 = a.frames // 2
    err = {m: [] for m in methods}           # 每样本 (rmse, mae, bias)
    for i in range(a.n):
        b = ds[i]
        gtT = b["x"][:, 0].numpy() * scale + mu
        VT, ET, LT = (b[k][:, 0].numpy() > 0.5 for k in ("V", "E", "L"))
        gt, V, E, L = gtT[t0], VT[t0], ET[t0], LT[t0]
        for m in methods:
            if m == "temporal":
                p = fill_temporal(gtT, VT, t0, E, base="nearest", sig_t=a.sig_t)
            elif m == "temporal+linear":
                p = fill_temporal(gtT, VT, t0, E, base="linear", sig_t=a.sig_t)
            else:
                p = fill(m, gt, V, E)
            d = p[L] - gt[L]
            err[m].append((np.sqrt(np.mean(d ** 2)), np.mean(np.abs(d)), np.mean(d)))
        print(f"样本 {i}: 云洞 {L.sum()} px（占海域 {L.sum()/E.sum():.0%}）  " +
              "  ".join(f"{m} {err[m][-1][0]:.3f}" for m in methods), flush=True)

    print(f"\n## 插值基线 / {a.stage} / n={a.n} / T={a.frames}"
          f"（seed {VAL_SEED}，L 区，°C，样本平均）\n")
    print("| 方法 | RMSE | MAE | 平均偏差 |\n|---|---|---|---|")
    for m in methods:
        r = np.array(err[m]).mean(0)
        print(f"| {m} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:+.3f} |")


if __name__ == "__main__":
    main()
