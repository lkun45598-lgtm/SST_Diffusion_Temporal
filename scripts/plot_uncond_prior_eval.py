"""单帧无条件先验的评估可视化：真值 vs 采样 场图对照 + 谱/梯度诊断。

读 scripts/evaluate_uncond_prior.py 产出的 sequence_*.npz 与 metrics.json，
不重新采样（AGENTS.md §4.9：重出图只读落盘结果）。

用法:
    python scripts/plot_uncond_prior_eval.py --dir outputs/reports/<评估目录> \
        --run <实验目录名> [--stem 前缀]

图输出走 plotstyle.fig_path，落到 outputs/reports/figures/<run>/prior_eval/。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from training import grids
from training.plotstyle import (apply_paper_style, sst_cmap, compose, draw, gray_base,
                                style_axes, title, annotate_panel, annotate_metric,
                                shared_colorbar, save_fig, fig_path, LAND, _multiples)


def _patch_extent(yx, P):
    y, x = int(yx[0]), int(yx[1])
    lon0, lon1 = float(grids.LON[x]), float(grids.LON[min(x + P - 1, grids.NLON - 1)])
    lat0, lat1 = float(grids.LAT[y]), float(grids.LAT[min(y + P - 1, grids.NLAT - 1)])
    return (lon0, lon1, lat1, lat0)          # lon0, lon1, lat_s, lat_n


def _radial_psd(field, mask):
    """方位平均功率谱。field 为 °C，mask 为有效像素；只用 mask 内的数据（先减去均值）。"""
    f = np.where(mask, field, 0.0)
    f = f - (f[mask].mean() if mask.any() else 0.0)
    f = np.where(mask, f, 0.0)
    P = f.shape[-1]
    win = np.outer(np.hanning(P), np.hanning(P))
    F = np.fft.fftshift(np.fft.rfft2(f * win))
    ps = np.abs(F) ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(P))
    kx = np.fft.rfftfreq(P)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    kr = np.sqrt(KY ** 2 + KX ** 2)
    bins = np.linspace(1.0 / P, 0.5, 24)
    idx = np.digitize(kr.ravel(), bins)
    ps = ps.ravel()
    out = np.array([ps[idx == i].mean() if np.any(idx == i) else np.nan
                    for i in range(1, len(bins))])
    centers = np.sqrt(bins[:-1] * bins[1:])
    return centers, out


def _plot_fields(records, run, stem, step_no="?"):
    n = len(records)
    # 色标同时覆盖真值与采样：采样整体偏冷 2–4 °C，只按真值定标会把采样压到底色
    vals = np.concatenate([r[k][r["E"].astype(bool)] for r in records for k in ("real", "generated")])
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    cstep = 0.5 if vmax - vmin < 4 else 1.0
    vmin, vmax = np.floor(vmin / cstep) * cstep, np.ceil(vmax / cstep) * cstep

    fig, axes = plt.subplots(n, 2, figsize=(7.2, 2.9 * n), squeeze=False)
    im = None
    for i, r in enumerate(records):
        E = r["E"].astype(bool)
        land = ~E
        ext = _patch_extent(r["patch_yx"], E.shape[-1])
        lon_t = _multiples(ext[0], ext[1], 2)
        lat_t = _multiples(ext[2], ext[3], 2)
        for j, (key, lbl) in enumerate((("real", "LLC truth"), ("generated", "Prior sample"))):
            ax = axes[i, j]
            gray_base(ax, land, ext)
            im = draw(ax, compose(r[key], E), land, sst_cmap(), vmin, vmax, ext)
            # 刻度按 patch 范围给，否则 set_xticks 会把视图撑回全域（实测踩过）
            style_axes(ax, bottom=(i == n - 1), left=(j == 0), extent=ext,
                       lon_ticks=lon_t, lat_ticks=lat_t)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            if i == 0:
                title(ax, lbl, size=11)
            if j == 0:
                annotate_panel(ax, f"({chr(97 + i)})", loc="upper left")
                diff = float(np.nanmean(r["generated"][E] - r["real"][E]))
                annotate_metric(ax, [f"bias {diff:+.2f} °C"])
        t = str(r["time_start"])
        axes[i, 1].set_title(t[:10], fontsize=9, fontweight="normal")
    fig.suptitle("Single-frame unconditional LLC prior — step %s" % step_no,
                 fontsize=12, fontweight="bold")
    shared_colorbar(fig, axes[:, :], im, "SST (°C)", step=cstep, shrink=0.6)
    out = fig_path(run, "prior_eval", stem + "_fields")
    save_fig(fig, out)
    plt.close(fig)
    return out


def _plot_diagnostics(records, metrics, run, stem):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    colors = plt.get_cmap("tab10").colors

    # (a) 方位平均功率谱
    ax = axes[0]
    for i, r in enumerate(records):
        E = r["E"].astype(bool)
        k, ps_r = _radial_psd(r["real"], E)
        _, ps_g = _radial_psd(r["generated"], E)
        good = np.isfinite(ps_r) & np.isfinite(ps_g) & (ps_r > 0) & (ps_g > 0)
        ax.loglog(k[good], ps_r[good], color=colors[i % 10], lw=1.6, alpha=0.85)
        ax.loglog(k[good], ps_g[good], color=colors[i % 10], lw=1.2, ls="--", alpha=0.85)
    ax.loglog([], [], color="k", lw=1.6, label="LLC truth")
    ax.loglog([], [], color="k", lw=1.2, ls="--", label="Prior sample")
    ax.set_xlabel("wavenumber (cycles/pixel)")
    ax.set_ylabel("azimuthal PSD (°C²)")
    ax.set_title("(a) Power spectrum", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, frameon=False)

    # (b) 分频段能量比 生成/真值
    ax = axes[1]
    bands = ["low", "mid", "high"]
    width = 0.8 / max(len(records), 1)
    for i, m in enumerate(metrics):
        pr = np.array(m["real"]["psd_energy_cycles_per_pixel"], float)
        pg = np.array(m["generated"]["psd_energy_cycles_per_pixel"], float)
        ax.bar(np.arange(3) + i * width, pg / pr, width=width,
               color=colors[i % 10], label=f"#{m['sample']}")
    ax.axhline(1.0, color="k", lw=1)
    ax.set_xticks(np.arange(3) + width * (len(records) - 1) / 2)
    ax.set_xticklabels(bands)
    ax.set_ylabel("generated / truth energy")
    ax.set_title("(b) Band energy ratio", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # (c) 固定 σ 去噪 RMSE vs 完全不去噪
    ax = axes[2]
    sig = list(metrics[0]["denoise"].keys())
    xs = np.arange(len(sig))
    ident = [metrics[0]["denoise"][s]["identity_degC"] for s in sig]
    ax.bar(xs, ident, color="#cccccc", label="no denoising (σ·scale)")
    for i, m in enumerate(metrics):
        rm = [m["denoise"][s]["rmse_degC"] for s in sig]
        ax.plot(xs, rm, "o-", color=colors[i % 10], ms=4, label=f"#{m['sample']}")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("sigma_", "σ=") for s in sig])
    ax.set_ylabel("denoise RMSE (°C)")
    ax.set_title("(c) Denoising ability", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout()
    out = fig_path(run, "prior_eval", stem + "_diagnostics")
    save_fig(fig, out)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="评估输出目录（含 sequence_*.npz）")
    ap.add_argument("--run", required=True, help="实验目录名，决定 figures/ 下的子目录")
    ap.add_argument("--stem", default="prior_eval")
    ap.add_argument("--step", default="?", help="checkpoint 步数，仅用于标题")
    a = ap.parse_args()

    apply_paper_style(small=True)
    records = []
    for f in sorted(os.listdir(a.dir)):
        if f.startswith("sequence_") and f.endswith(".npz"):
            z = np.load(os.path.join(a.dir, f), allow_pickle=False)
            records.append(dict(real=np.squeeze(z["real"]), generated=np.squeeze(z["generated"]),
                                E=np.squeeze(z["E"]),
                                time_start=str(z["time_start"]), patch_yx=z["patch_yx"]))
    metrics = json.load(open(os.path.join(a.dir, "metrics.json")))
    print("样本数", len(records))
    print("fields ->", _plot_fields(records, a.run, a.stem, a.step))
    print("diagnostics ->", _plot_diagnostics(records, metrics, a.run, a.stem))


if __name__ == "__main__":
    main()
