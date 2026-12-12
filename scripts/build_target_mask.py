"""构建目标网格的统一海陆掩码，并统计三源各自的"可用像素"。

规则（可复现）：
  * MUR 是 L4 分析场，陆地/冰为 NaN、无云。跨多个月份抽样，若某点在多数样本里有效，
    则该点是有观测意义的海域。
  * JAXA 是真实卫星，云下为 NaN。长时间抽样得到"曾经有效"比例，用于区分
    "真陆地"和"只是常年有云"。
  * LLC 只有静态 maskC，重采样后得到海洋覆盖率。
  * 最终 ocean = MUR 有效比例 >= 0.5 且 LLC 覆盖率 >= 0.5；
    只满足其一的像素单独记入 report，作为岸带差异，默认当陆地/边缘处理。

用法: python scripts/build_target_mask.py [--mur-n 24] [--jaxa-n 24]
输出: cache/target_mask.npz, outputs/reports/alignment/mask.md + mask.png
"""
import argparse, os, sys, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import grids, sstdata, plotstyle as ps
import matplotlib.pyplot as plt

S = os.environ.get("SST_DATA_ROOT", "/data/sst_data/sst_missing_value_imputation")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "reports", "alignment")


def sample_mur(n):
    days = sorted(glob.glob(f"{S}/Jaxa_Vaild/mur_sst/raw/*/*/*.nc"))
    # 均匀跨年份抽样，避免只取到同一季节
    idx = np.linspace(0, len(days) - 1, n).astype(int)
    acc = np.zeros(grids.SHAPE, "f4")
    for k, i in enumerate(idx):
        _, ocean = sstdata.read_mur(days[i])
        acc += ocean
        if (k + 1) % 8 == 0:
            print(f"  MUR {k+1}/{n}")
    return acc / n


def sample_jaxa(n):
    files = sorted(glob.glob(f"{S}/jaxa_data/jaxa_raw_data_L2/*/*/*-L3C_*-v02.0-fv02.0.nc"))
    idx = np.linspace(0, len(files) - 1, n).astype(int)
    acc = np.zeros(grids.SHAPE, "f4")
    for k, i in enumerate(idx):
        _, valid = sstdata.read_jaxa(files[i])
        acc += valid
        if (k + 1) % 8 == 0:
            print(f"  JAXA {k+1}/{n}")
    return acc / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mur-n", type=int, default=24)
    ap.add_argument("--jaxa-n", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    llc_w = grids.load_llc_weights()
    _, llc_frac = sstdata.read_llc(
        f"{S}/Jaxa_Vaild/mitgcm_llc4320_sst/global_top/raw/201109/13/MITgcm_LLC4320_SST_20110913T180000Z.nc",
        weights=llc_w)
    mur_frac = sample_mur(a.mur_n)
    jaxa_frac = sample_jaxa(a.jaxa_n)

    mur_ocean = mur_frac >= 0.5
    llc_ocean = llc_frac >= 0.5
    jaxa_ever = jaxa_frac >= 0.05
    ocean = mur_ocean & llc_ocean

    L = ["# 统一海陆掩码（build_target_mask.py）", "",
         f"- 抽样：MUR {a.mur_n} 天（跨全时段），JAXA {a.jaxa_n} 帧（跨 2015–2025）",
         f"- MUR 海域 {mur_ocean.sum()} ({mur_ocean.mean()*100:.2f}%)",
         f"- LLC 海域 {llc_ocean.sum()} ({llc_ocean.mean()*100:.2f}%)",
         f"- 最终 ocean = MUR ∧ LLC：{ocean.sum()} ({ocean.mean()*100:.2f}%)",
         f"- MUR 海但 LLC 陆/边缘：{(mur_ocean & ~llc_ocean).sum()} 点 ({(mur_ocean & ~llc_ocean).sum()/max(mur_ocean.sum(),1)*100:.2f}% of MUR ocean)",
         f"- LLC 海但 MUR 陆：{(llc_ocean & ~mur_ocean).sum()} 点",
         f"- JAXA 至少一次有效但最终判为陆：{(jaxa_ever & ~ocean).sum()} 点",
         f"- JAXA 从未有效（2015–2025 抽样）而最终判为海：{(ocean & ~jaxa_ever).sum()} 点",
         ""]
    print("\n".join(L))
    np.savez_compressed(os.path.join(ROOT, "cache", "target_mask.npz"),
                        ocean=ocean, mur_frac=mur_frac, llc_frac=llc_frac, jaxa_frac=jaxa_frac)

    ext = (grids.LON0 - 0.01, grids.LON1 + 0.01, grids.LAT_S - 0.01, grids.LAT_N + 0.01)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (nm, arr, lbl) in zip(axes, [("MUR valid fraction", mur_frac, "fraction"), ("LLC ocean fraction", llc_frac, "fraction"), ("JAXA valid fraction", jaxa_frac, "fraction")]):
        ax.imshow(arr, extent=ext, origin="upper", interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
        ps.title(ax, nm, "(2015–2025 sampling)" if "JAXA" in nm else "")
        ax.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    fig.savefig(os.path.join(OUT, "mask.png"), dpi=200, bbox_inches="tight")
    open(os.path.join(OUT, "mask.md"), "w").write("\n".join(L))
