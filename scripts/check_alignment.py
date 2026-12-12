"""Step 1.5 对齐检查：三源在同一目标网格上的形状、海陆、统计、功率谱，并画 quicklook。
选取同一时刻（UTC 2018-01-15 09 时附近）：MUR 当日、LLC 同一小时、JAXA 同一小时。
LLC 的时间覆盖 2011-09–2012-11，JAXA 2015-07 起，二者没有同期，所以用各自合适的一帧，
对比的是**网格与统计**而不是逐像素。
用法: python scripts/check_alignment.py
输出: outputs/reports/alignment/{alignment.md, quicklook.png/pdf, psd.png}
"""
import os, sys, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import grids, sstdata, plotstyle as ps
import matplotlib.pyplot as plt

S = os.environ.get("SST_DATA_ROOT", "/data/sst_data/sst_missing_value_imputation")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "reports", "alignment")
os.makedirs(OUT, exist_ok=True)

mur_f = f"{S}/Jaxa_Vaild/mur_sst/raw/201801/15/20180115090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1.nc"
jaxa_f = f"{S}/jaxa_data/jaxa_raw_data_L2/202105/01/20210501020000-JAXA-L3C_GHRSST-SSTskin-H08_AHI-v2.0-v02.0-fv02.0.nc"
llc_f = f"{S}/Jaxa_Vaild/mitgcm_llc4320_sst/global_top/raw/201109/13/MITgcm_LLC4320_SST_20110913T180000Z.nc"

L = ["# 三源对齐报告（check_alignment.py）", ""]
def rep(s=""):
    print(s); L.append(s)

mur, mur_ocean = sstdata.read_mur(mur_f)
jaxa, jaxa_valid = sstdata.read_jaxa(jaxa_f)
llc, llc_frac = sstdata.read_llc(llc_f)
llc_ocean = np.isfinite(llc)

for name, a, m in [("MUR", mur, mur_ocean), ("JAXA", jaxa, jaxa_valid), ("LLC", llc, llc_ocean)]:
    rep(f"- {name}: shape {a.shape}  海/有效占比 {m.mean()*100:.1f}%  范围 {np.nanmin(a):.2f}~{np.nanmax(a):.2f} °C  均值 {np.nanmean(a):.2f}")

# 海陆一致率：MUR（全海洋无云）vs LLC 海洋；JAXA 有效点必须在 MUR 海洋内
both = mur_ocean & llc_ocean
rep(f"- MUR 与 LLC 海洋掩码一致率: {((mur_ocean==llc_ocean).mean())*100:.2f}%  (LLC 独有海 {(llc_ocean&~mur_ocean).sum()} 点, MUR 独有海 {(mur_ocean&~llc_ocean).sum()} 点)")
rep(f"- JAXA 有效点中落在 MUR 陆地的比例: {((jaxa_valid&~mur_ocean).sum()/max(jaxa_valid.sum(),1))*100:.3f}%")

# 逐行 NaN 方向检查：南北向是否反了（上缘应为 28°N 一侧，那里应当更冷于下缘）
rep(f"- 纬向平均：北缘(行0-20) {np.nanmean(mur[:20]):.2f} °C, 南缘(行-20:) {np.nanmean(mur[-20:]):.2f} °C  (北向上，应为北冷南暖)")

# PSD（径向平均）：只在无 NaN 的海域块上算，避免陆地边缘泄漏
def psd2d(a):
    a = a - a.mean()
    F = np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))
    P = np.abs(F) ** 2
    cy, cx = np.array(P.shape) // 2
    y, x = np.indices(P.shape)
    r = np.hypot(y - cy, x - cx).astype(int)
    k = np.bincount(r.ravel(), P.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return k[: min(cy, cx)]

def clean_block(a, size=160):
    best = None
    for i in range(0, a.shape[0] - size, 40):
        for j in range(0, a.shape[1] - size, 40):
            b = a[i:i+size, j:j+size]
            f = np.isfinite(b).mean()
            if f == 1.0 and (best is None or np.nanstd(b) > best[0]):
                best = (np.nanstd(b), i, j)
    return None if best is None else a[best[1]:best[1]+size, best[2]:best[2]+size]

fig, ax = plt.subplots(figsize=(5.2, 4))
for name, a in [("MUR (0.01° subsampled)", mur), ("LLC4320 (regridded)", llc), ("JAXA L3C", jaxa)]:
    b = clean_block(a)
    if b is None:
        rep(f"- PSD {name}: 无完整无 NaN 块，跳过"); continue
    p = psd2d(b)
    ax.loglog(np.arange(1, len(p)), p[1:], label=name)
ax.set_xlabel("radial wavenumber (cycles per 160 px)"); ax.set_ylabel("PSD")
ax.legend(fontsize=8); fig.savefig(f"{OUT}/psd.png", dpi=200, bbox_inches="tight"); plt.close(fig)
rep("- PSD 图: outputs/reports/alignment/psd.png")

# quicklook：三面板，共用 colorbar，陆地米黄 / 缺失灰
ext = (grids.LON0 - 0.01, grids.LON1 + 0.01, grids.LAT_S - 0.01, grids.LAT_N + 0.01)
land = ~mur_ocean                                 # 陆地来自 MUR 的无值区（后续换成统一海陆掩码）
vals = np.concatenate([mur[np.isfinite(mur)], llc[np.isfinite(llc)], jaxa[np.isfinite(jaxa)]])
vmin, vmax = np.percentile(vals, [1, 99])
fig, axes = plt.subplots(3, 1, figsize=(6.2, 10), sharex=True)
for ax, (nm, sub, a) in zip(axes, [("MUR", "(L4 analysis, 2018-01-15)", mur), ("LLC4320", "(surface, 2011-09-13 18Z)", llc), ("JAXA L3C", "(quality ≥ 4, 2021-05-01 02Z)", jaxa)]):
    ps.gray_base(ax, land, extent=ext)
    im = ps.draw(ax, a, land, ps.sst_cmap(), vmin, vmax, extent=ext)
    ps.style_axes(ax, bottom=(ax is axes[-1]), left=True, extent=ext, lon_ticks=[106, 110, 114, 118, 122], lat_ticks=[16, 20, 24, 28])
    ps.title(ax, nm, sub)
ps.shared_colorbar(fig, axes, im, "SST (°C)", step=2.0)
fig.savefig(f"{OUT}/quicklook.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT}/quicklook.pdf", bbox_inches="tight"); plt.close(fig)
rep("- quicklook: outputs/reports/alignment/quicklook.png")
open(f"{OUT}/alignment.md", "w").write("\n".join(L))
