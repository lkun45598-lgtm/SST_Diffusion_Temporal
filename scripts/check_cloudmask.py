"""Check：人工云洞是否真的复现了 JAXA 真实缺失掩码的形状。

对同一批 patch 位置比较两组掩码：
  real : JAXA 原始缺失（未做任何筛选）
  gen  : RealCloudBank.sample() 输出（训练实际使用）
比较覆盖率分布、连通域个数/面积/紧致度/长宽比，并画三联图。
输出 outputs/reports/cloudmask/cloudmask_check.md + masks.png
"""
import os, sys
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids, plotstyle as ps
from training.cloudmask import get_bank

import matplotlib.pyplot as plt

OUTD = os.path.join(ROOT, "outputs", "reports", "cloudmask")
P, NPATCH = 256, 200


def comp_stats(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    objs = ndimage.find_objects(lab)
    areas, fills, ar = [], [], []
    for k, s in enumerate(objs, 1):
        a = int((lab[s] == k).sum())
        if a < 20:                                   # 忽略碎点
            continue
        h, w = lab[s].shape
        areas.append(a); fills.append(a / (h * w)); ar.append(max(h, w) / max(min(h, w), 1))
    if not areas:
        return 0, np.nan, np.nan, np.nan
    return len(areas), float(np.median(areas)), float(np.median(fills)), float(np.median(ar))


if __name__ == "__main__":
    os.makedirs(OUTD, exist_ok=True)
    bank = get_bank()
    ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"]
    rng = np.random.default_rng(7)
    H, W = grids.SHAPE
    real_cov, gen_cov, real_st, gen_st = [], [], [], []
    real_m, gen_m, ex = [], [], []
    for t in range(NPATCH):
        y0, x0 = int(rng.integers(0, H - P)), int(rng.integers(0, W - P))
        sl = (slice(y0, y0 + P), slice(x0, x0 + P))
        region = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"][sl]
        if region.sum() < 0.3 * region.size:
            continue
        i = int(bank.pool[rng.integers(len(bank.pool))])
        r = bank.raw(i, sl, region, 1)[0]
        g = bank.sample(sl, region, 1, rng, ratio=(0.1, 0.8))[0]
        real_cov.append(r.sum() / region.sum()); gen_cov.append(g.sum() / region.sum())
        real_st.append(comp_stats(r)); gen_st.append(comp_stats(g))
        if len(real_m) < 4:
            real_m.append(r); gen_m.append(g); ex.append((y0, x0))

    def summ(c):
        c = np.array(c, float); return f"{np.nanmedian(c):.2f}（{np.nanpercentile(c,10):.2f}–{np.nanpercentile(c,90):.2f}）"
    rs, gs = np.array(real_st, float), np.array(gen_st, float)
    lines = ["# 云洞掩码 Check（check_cloudmask.py）", "",
             f"patch {P}×{P}，样本 {len(real_cov)} 个（海域占比 ≥30%）", "",
             "| 指标 | JAXA 真实缺失 | 生成掩码 |", "|---|---|---|",
             f"| 覆盖率（中位，10–90%） | {summ(real_cov)} | {summ(gen_cov)} |",
             f"| 连通域个数 | {summ(rs[:,0])} | {summ(gs[:,0])} |",
             f"| 连通域面积（px） | {summ(rs[:,1])} | {summ(gs[:,1])} |",
             f"| 紧致度（面积/bbox） | {summ(rs[:,2])} | {summ(gs[:,2])} |",
             f"| 长宽比 | {summ(rs[:,3])} | {summ(gs[:,3])} |", "",
             "生成掩码 = 真实缺失掩码原样裁出（不改形状），只按缺失率区间 0.10–0.80 换帧重抽。"]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUTD, "cloudmask_check.md"), "w").write(txt)

    fig, axes = plt.subplots(2, len(ex), figsize=(4.2 * len(ex), 8.4))
    lat = grids.LAT; lon = grids.LON
    for j, (y0, x0) in enumerate(ex):
        ext = (lon[x0], lon[x0 + P - 1], lat[y0 + P - 1], lat[y0])
        for r, (m, name) in enumerate([(real_m[j], "JAXA missing"), (gen_m[j], "generated")]):
            ax = axes[r, j]
            ax.imshow(m, extent=ext, origin="upper", interpolation="nearest",
                      cmap=ps.ListedColormap(["#F2F2F2", "#4C72B0"]), vmin=0, vmax=1)
            ps.style_axes(ax, bottom=(r == 1), left=(j == 0), extent=ext,
                          lon_ticks=np.arange(round(ext[0]), ext[1], 5), lat_ticks=np.arange(round(ext[2]), ext[3], 5))
            ps.title(ax, name if r == 0 else "", f"coverage {m.mean():.0%}", size=11)
    fig.suptitle("Cloud-hole masks: real JAXA vs generated", fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTD, "masks.png"), dpi=200, bbox_inches="tight")
    print("saved", os.path.join(OUTD, "masks.png"))
