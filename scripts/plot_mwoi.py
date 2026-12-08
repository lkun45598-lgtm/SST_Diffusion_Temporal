"""RSS MW_OI SST v5.1（微波最优插值，日平均 0.25°）在模型域上的可视化与覆盖率统计。

数据事实（2026-12-09 核实）：
  路径  raw/YYYYMM/DD/YYYYMMDD120000-REMSS-L4_GHRSST-SSTfnd-MW_OI-GLOB-v02.0-fv05.1.nc
  变量  analysed_sst (K)、analysis_error (K)、sea_ice_fraction、mask（位掩码）
  mask  flag_masks [1,2,4,8,16,32,64] = water, land, lake, sea_ice, river, IR_data, MW_data
  **analysed_sst 只在带 MW_data(64) 位的格点上有值**——这是微波观测的覆盖，不是全格点 OI。
  范围  2011-01 – 2025-12，全球 0.25°（720×1440），日平均（12:00 UTC 时标）

用法:
  python scripts/plot_mwoi.py --fields 20111129 20120630 20120831 20200630
  python scripts/plot_mwoi.py --coverage          # 每月抽 1 天统计海域覆盖率
"""
import argparse, glob, os, sys
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids
from training.plotstyle import (apply_paper_style, sst_cmap, draw, gray_base, style_axes,
                                title, annotate_panel, annotate_metric, save_fig, fig_path, MISSING)

SRC = "/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/rss_mw_oi_sst_v5.1/raw"
BIT_WATER, BIT_LAND, BIT_ICE, BIT_MW = 1, 2, 8, 64
EXTENT = (grids.LON0, grids.LON1, grids.LAT_S, grids.LAT_N)
RUN = "mw_oi_v5.1"


def load(day):
    """day = 'YYYYMMDD'，返回模型域内的 (sst°C, water, mw) 三个 (H,W) 数组。"""
    f = os.path.join(SRC, day[:6], day[6:], f"{day}120000-REMSS-L4_GHRSST-SSTfnd-MW_OI-"
                                              f"GLOB-v02.0-fv05.1.nc")
    if not os.path.exists(f):
        cand = glob.glob(os.path.join(SRC, day[:6], day[6:], "*.nc"))
        if not cand:
            raise FileNotFoundError(f)
        f = cand[0]
    ds = xr.open_dataset(f)
    sub = ds.sel(lon=slice(EXTENT[0], EXTENT[1]), lat=slice(EXTENT[2], EXTENT[3])).isel(time=0)
    sst = sub["analysed_sst"].values.astype("f8") - 273.15          # K → °C
    mask = sub["mask"].values.astype("int16")
    lat = sub["lat"].values
    if lat[0] < lat[-1]:        # 统一成北→南（行 0 = 北），与 plotstyle.draw 的 origin='upper' 一致
        sst, mask = sst[::-1], mask[::-1]
    water = (mask & BIT_WATER).astype(bool)
    mw = (mask & BIT_MW).astype(bool) & np.isfinite(sst)
    sst = np.where(mw, sst, np.nan)
    return sst, water, mw


def plot_fields(days, out_dir=None):
    apply_paper_style()
    n = len(days)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n + 0.9, 3.4))
    axes = np.atleast_1d(axes)
    arrs = [load(d) for d in days]
    vmin, vmax = np.percentile(np.concatenate([a[0][np.isfinite(a[0])] for a in arrs]), [2, 98])
    im = None
    lon_t = np.arange(106, 124, 3)
    lat_t = np.arange(16, 30, 2)
    for c, (d, (sst, water, mw)) in enumerate(zip(days, arrs)):
        ax = axes[c]
        land = ~water
        gray_base(ax, land, EXTENT)
        im = draw(ax, np.where(water, sst, np.nan), land, sst_cmap(), vmin, vmax, EXTENT)
        style_axes(ax, True, c == 0, EXTENT, lon_t, lat_t)
        title(ax, f"{d[:4]}-{d[4:6]}-{d[6:]}", f"MW_OI (daily 0.25°)")
        cov = 100.0 * mw.sum() / max(int(water.sum()), 1)
        annotate_panel(ax, f"valid {cov:.0f}% of water\n(coastal cells excluded)",
                       loc="upper left", fontsize=7)
    fig.subplots_adjust(right=0.92, wspace=0.12, left=0.04, top=0.90, bottom=0.10)
    fig.colorbar(im, cax=fig.add_axes([0.94, 0.15, 0.010, 0.70])).set_label("SST (°C)", fontweight="bold")
    out = fig_path(RUN, "fields", "mwoi_fields_" + "_".join(days[:3]))
    save_fig(fig, out, also_pdf=True)
    print("写出", out)
    return out


def coverage_series(out_dir=None):
    """每月抽 1 天（1 日）统计模型域海域覆盖率与 SST 分布，画 2011–2025 时间线。"""
    apply_paper_style()
    days = [os.path.basename(p)[:8] for p in sorted(glob.glob(os.path.join(SRC, "*", "*", "*.nc")))
            if os.path.basename(p)[6:8] == "01"]
    cov, temp = [], []
    for d in days:
        try:
            sst, water, mw = load(d)
        except FileNotFoundError:
            continue
        cov.append(100.0 * mw.sum() / max(int(water.sum()), 1))
        temp.append(float(np.nanmean(sst)) if np.isfinite(sst).any() else np.nan)
    t = [np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in days[:len(cov)]]
    cov = np.array(cov)
    print(f"{len(cov)} 个月：覆盖率 中位 {np.median(cov):.1f}%  "
          f"10–90 分位 {np.percentile(cov,10):.1f}–{np.percentile(cov,90):.1f}%")

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(t, cov, color="#1f4e79", lw=1.0)
    ax.fill_between(t, 0, cov, color="#1f4e79", alpha=0.15)
    for lo, hi in (("2011-01", "2012-12"), ("2015-07", "2025-02")):
        ax.axvspan(np.datetime64(lo), np.datetime64(hi), color="#c44", alpha=0.06, lw=0)
    ax.set_ylabel("Ocean coverage (%)")
    ax.set_ylim(0, max(60, cov.max() * 1.15))
    ax.set_title("RSS MW_OI v5.1 — microwave data coverage over model domain (1st of each month)",
                 fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3, lw=0.5)
    out = fig_path(RUN, "coverage", "mwoi_coverage_monthly")
    save_fig(fig, out, also_pdf=True)
    print("写出", out)
    return out




# ---------------- 与参考场对比（LLC 真值 / JAXA 观测） ----------------
def _edges(c):
    d = 0.5 * (c[1] - c[0]) if len(c) > 1 else 0.125
    return np.concatenate([[c[0] - d], c + d])


def _bin(sst, valid, lat_s, lon_s, lat_t, lon_t, min_px=20):
    """把高分辨率场块平均到 MW_OI 的 0.25° 网格；只用 valid 像素。"""
    ye, xe = _edges(lat_t), _edges(lon_t)
    iy = np.searchsorted(ye, lat_s) - 1
    ix = np.searchsorted(xe, lon_s) - 1
    IY, IX = np.meshgrid(iy, ix, indexing="ij")
    ok = (IY >= 0) & (IY < len(lat_t)) & (IX >= 0) & (IX < len(lon_t)) & valid
    num = np.zeros((len(lat_t), len(lon_t)))
    den = np.zeros_like(num)
    np.add.at(num, (IY[ok], IX[ok]), sst[ok])
    np.add.at(den, (IY[ok], IX[ok]), 1.0)
    out = np.where(den >= min_px, num / np.maximum(den, 1e-9), np.nan)
    return out


def _llc_ref(day, hour=12):
    import json
    idx = json.load(open(os.path.join(ROOT, "cache/llc/index.json")))
    want = f"{day[:4]}-{day[4:6]}-{day[6:]}T{hour:02d}:00:00"
    k = [i for i, e in enumerate(idx) if e["time"] == want]
    if not k:
        raise KeyError(f"LLC 缓存里没有 {want}")
    sst = np.array(np.memmap(os.path.join(ROOT, "cache/llc/sst.dat"), "f4", "r",
                             shape=(len(idx), *grids.SHAPE))[k[0]])
    lat = grids.LAT[::-1]
    return sst[::-1], np.isfinite(sst[::-1]), lat, grids.LON


def _jaxa_ref(day, hour=12):
    import json
    idx = json.load(open(os.path.join(ROOT, "cache/jaxa/index.json")))
    want = f"{day[:4]}-{day[4:6]}-{day[6:]}T{hour:02d}:00:00"
    k = [i for i, e in enumerate(idx) if e["time"] == want]
    if not k:
        raise KeyError(f"JAXA 缓存里没有 {want}")
    n, H, W = len(idx), *grids.SHAPE
    sst = np.array(np.memmap(os.path.join(ROOT, "cache/jaxa/sst.dat"), "f4", "r", shape=(n, H, W))[k[0]])
    ql = np.array(np.memmap(os.path.join(ROOT, "cache/jaxa/ql.dat"), "u1", "r", shape=(n, H, W))[k[0]])
    ocean = np.load(os.path.join(ROOT, "cache/target_mask.npz"))["ocean"]
    valid = np.isfinite(sst) & (ql >= 4) & ocean
    lat = grids.LAT[::-1]
    return sst[::-1], valid[::-1], lat, grids.LON


def compare(cases):
    """cases: ['llc:20120630', 'jaxa:20200630'] → 参考场 / MW_OI / 差值 三联图 + 统计。"""
    apply_paper_style()
    rows = []
    for case in cases:
        kind, day = case.split(":")
        import json
        f = glob.glob(os.path.join(SRC, day[:6], day[6:], "*.nc"))[0]
        ds = xr.open_dataset(f).isel(time=0)
        sub = ds.sel(lon=slice(EXTENT[0], EXTENT[1]), lat=slice(EXTENT[2], EXTENT[3]))
        mw = sub["analysed_sst"].values.astype("f8") - 273.15
        water = (sub["mask"].values.astype("int16") & BIT_WATER).astype(bool)
        lat_t, lon_t = sub["lat"].values, sub["lon"].values
        if lat_t[0] > lat_t[-1]:
            mw, water, lat_t = mw[::-1], water[::-1], lat_t[::-1]
        ref_sst, ref_valid, lat_s, lon_s = (_llc_ref if kind == "llc" else _jaxa_ref)(day)
        ref = _bin(ref_sst, ref_valid, lat_s, lon_s, lat_t, lon_t)
        # _bin 在“南→北”网格上做块平均，出图前统一翻成“北→南”（draw 用 origin='upper'）
        rows.append((case, mw[::-1], ref[::-1], lat_t[::-1], lon_t, water[::-1]))

    fig, axes = plt.subplots(len(rows), 3, figsize=(11.5, 3.5 * len(rows)))
    axes = np.atleast_2d(axes)
    lon_ticks = np.arange(106, 124, 3)
    lat_ticks = np.arange(16, 30, 2)
    for r, (case, mw, ref, lat_t, lon_t, water) in enumerate(rows):
        d = mw - ref
        both = np.isfinite(d)
        bias, rmse = float(d[both].mean()), float(np.sqrt((d[both] ** 2).mean()))
        corr = float(np.corrcoef(mw[both], ref[both])[0, 1])
        vmin, vmax = np.nanpercentile(np.concatenate([ref[both], mw[both]]), [2, 98])
        emax = max(0.3, float(np.nanpercentile(np.abs(d[both]), 99)))
        kind, day = case.split(":")
        heads = [f"{kind.upper()} reference @0.25°", f"MW_OI {day}",
                 f"MW_OI − ref  bias {bias:+.2f}  RMSE {rmse:.2f}"]
        ext25 = (float(lon_t[0]), float(lon_t[-1]), float(lat_t[-1]), float(lat_t[0]))
        for c, (field, cmap, v0, v1, head) in enumerate([
                (ref, sst_cmap(), vmin, vmax, heads[0]),
                (mw, sst_cmap(), vmin, vmax, heads[1]),
                (d, plt.get_cmap("RdBu_r"), -emax, emax, heads[2])]):
            ax = axes[r, c]
            land = ~water                                   # 灰=海域缺测，黄褐=陆地，与其它图一致
            gray_base(ax, land, ext25)
            draw(ax, np.where(water, field, np.nan), land, cmap, v0, v1, ext25)
            ax.set_xlim(ext25[0], ext25[1]); ax.set_ylim(ext25[2], ext25[3])
            ax.set_xticks(lon_ticks); ax.set_yticks(lat_ticks)
            ax.tick_params(direction="out", labelsize=7,
                           labelbottom=True, labelleft=(c == 0))
            ax.set_title(f"({chr(97+c)}) {head}", fontsize=8.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{case[:3]}", fontsize=9, fontweight="bold")
        annotate_metric(axes[r, 0], [f"corr {corr:.3f}", f"cells {int(both.sum())}"],
                        loc="lower right", fontsize=7)
    fig.suptitle("RSS MW_OI v5.1 vs LLC truth / JAXA observations (model domain, 0.25° blocks)",
                 y=0.995, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    stems = "_".join(c.replace(":", "") for c in cases)
    out = fig_path(RUN, "compare", f"mwoi_compare_{stems}")
    save_fig(fig, out, also_pdf=True)
    print("写出", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=["20111129", "20120630", "20120831", "20200630"])
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--compare", nargs="*", default=[])
    a = ap.parse_args()
    if a.fields:
        plot_fields(a.fields)
    if a.coverage:
        coverage_series()
    if a.compare:
        compare(a.compare)
