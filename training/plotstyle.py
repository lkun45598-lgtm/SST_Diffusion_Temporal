"""SST 场图样式，按 SST_Data_Imputation/CLAUDE.md 的 "SST 场图绘制规范"（用户参考图）。

源: 旧仓库 SST_Diffusion/code/plotstyle.py，2026-12-04 复制；2026-12-05 按用户要求对齐
SST_Data_Imputation/Data_Imputation/visualization/paper_figs/style.py 的工程写法，并修掉
从旧仓库带过来的过期常数——原 EXTENT 写的是 JAXA 提取区 111–118°E/15–24°N，而本项目目标网格
已是 104–123°E/15–29°N（training/grids.py）。现在 EXTENT 与刻度一律从 grids 派生，
网格再变也不会静默画错。

Land tan, missing/cloud gray, RdYlBu_r, north-up, nearest, 真实经纬度 extent。
"""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator

from training import grids

LAND, MISSING = '#D6C6A2', '#B8B8B8'
EXTENT = (grids.LON0, grids.LON1, grids.LAT_S, grids.LAT_N)   # lon0, lon1, lat0, lat1 (north-up)


def _multiples(lo, hi, step):
    """[lo, hi] 内 step 的整数倍（向上取整到第一个倍数）。"""
    start = int(np.ceil(lo / step) * step)
    return [int(v) for v in np.arange(start, hi + 1e-9, step)]


LON_T = _multiples(EXTENT[0], EXTENT[1], 4)      # 104,108,112,116,120
LAT_T = _multiples(EXTENT[2], EXTENT[3], 4)      # 16,20,24,28

# 字号收口：apply_paper_style() 会把 FS 改成论文版；不调用时保持旧仓库的观感
FS = {'title': 13, 'label': 12, 'tick': 11, 'cbar_label': 14, 'cbar_tick': 12, 'annot': 10}


def apply_paper_style(small=True):
    """论文版全局 rcParams（对齐参考项目 style.py 的 apply_paper_style）。

    刻度朝**外**：参考项目 style.py 写的是 "in"，但其 CLAUDE.md 的绘图规范明确要求"刻度朝外"，
    本模块按规范文字执行。字号同时下调，多面板图并排时更好看。
    """
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#222222",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "figure.dpi": 110,
        "pdf.fonttype": 42,          # 论文要求可编辑字体
        "ps.fonttype": 42,
    })
    if small:
        FS.update(title=11, label=10, tick=9, cbar_label=10, cbar_tick=9, annot=9)


FIG_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "outputs", "reports", "figures")


def fig_path(run, kind, stem):
    """统一出图路径：figures/<实验目录名>/<图类型>/<stem>.png。

    run  = checkpoint 所在实验目录名（图跟着模型走，换模型自然分目录）
    kind = timeline / patches / full
    数组数据不进 figures/，留在对应的 full_llc* / eval 结果目录。
    """
    d = os.path.join(FIG_ROOT, run, kind)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, stem + ".png")


def save_fig(fig, out_path, also_pdf=False):
    """统一出口：dpi≥200（AGENTS.md §5），bbox tight 防止标题/colorbar 被裁。"""
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if also_pdf and not str(out_path).endswith(".pdf"):
        fig.savefig(str(out_path).rsplit(".", 1)[0] + ".pdf", bbox_inches="tight", pad_inches=0.05)
    return out_path


def sst_cmap():
    c = plt.get_cmap('RdYlBu_r').copy(); c.set_bad((0, 0, 0, 0)); return c   # transparent: gray_base + tan land stay visible


def err_cmap():
    c = plt.get_cmap('Reds').copy(); c.set_bad((0, 0, 0, 0)); return c


def compose(field_c, ocean, valid=None):
    """field in degC; NaN where ocean pixel has no value to show (gray). Land -> sentinel handled by draw()."""
    f = np.where(ocean, field_c, np.nan).astype('float32')
    if valid is not None: f = np.where(valid, f, np.nan)
    return f


def draw(ax, field_c, land, cmap, vmin, vmax, extent=None):
    """Call gray_base(ax, land) first. Layers: gray (missing ocean) < tan (land) < field (NaN transparent)."""
    extent = EXTENT if extent is None else extent
    ax.imshow(np.where(land, 1.0, np.nan), extent=extent, origin='upper', interpolation='nearest',
              cmap=ListedColormap([LAND]), vmin=0, vmax=1)
    im = ax.imshow(np.where(land, np.nan, field_c), extent=extent, origin='upper',
                   interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
    return im


def gray_base(ax, land, extent=None):
    extent = EXTENT if extent is None else extent
    ax.imshow(np.where(land, np.nan, 1.0), extent=extent, origin='upper', interpolation='nearest',
              cmap=ListedColormap([MISSING]), vmin=0, vmax=1)


def style_axes(ax, bottom, left, extent=None, lon_ticks=None, lat_ticks=None):
    extent = EXTENT if extent is None else extent
    lon_ticks = LON_T if lon_ticks is None else lon_ticks
    lat_ticks = LAT_T if lat_ticks is None else lat_ticks
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_xticks(lon_ticks); ax.set_yticks(lat_ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}°N'))
    ax.tick_params(direction='out', labelbottom=bottom, labelleft=left, labelsize=FS['tick'])
    for sp in ax.spines.values(): sp.set_linewidth(0.8); sp.set_color('black')
    ax.set_aspect('equal')
    if bottom: ax.set_xlabel('Longitude', fontsize=FS['label'])
    if left: ax.set_ylabel('Latitude', fontsize=FS['label'])


def title(ax, line1, line2=None, size=None):
    ax.set_title(line1 + ('\n' + line2 if line2 else ''),
                 fontsize=FS['title'] if size is None else size,
                 fontweight='bold', family='DejaVu Sans')


def annotate_panel(ax, text, loc="upper left", fontsize=None, color="white",
                   bg="#222222", alpha=0.78, pad=0.04):
    """面板角标，例如 '(a)'。"""
    pad_x, pad_y = pad, pad
    x, y, ha, va = {
        "upper left": (pad_x, 1 - pad_y, "left", "top"),
        "upper right": (1 - pad_x, 1 - pad_y, "right", "top"),
        "lower left": (pad_x, pad_y, "left", "bottom"),
        "lower right": (1 - pad_x, pad_y, "right", "bottom"),
    }.get(loc, (pad_x, 1 - pad_y, "left", "top"))
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=FS['annot'] if fontsize is None else fontsize,
            color=color, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor="none", alpha=alpha))


def annotate_metric(ax, lines, loc="lower right", fontsize=None):
    """面板内指标框，例如 ['RMSE: 0.18 °C', 'MAE: 0.12 °C']。"""
    text = "\n".join(lines) if isinstance(lines, (list, tuple)) else lines
    x, y, ha, va = {
        "lower right": (0.97, 0.04, "right", "bottom"),
        "upper right": (0.97, 0.96, "right", "top"),
        "lower left": (0.03, 0.04, "left", "bottom"),
    }.get(loc, (0.03, 0.04, "left", "bottom"))
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=FS['annot'] if fontsize is None else fontsize,
            color="#111111", ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#999999", alpha=0.9, linewidth=0.5))


def shared_colorbar(fig, axes, im, label, step=0.5, shrink=0.5):
    cb = fig.colorbar(im, ax=list(np.ravel(axes)), location='right', shrink=shrink, pad=0.03, aspect=22)
    cb.set_label(label, fontsize=FS['cbar_label'])
    cb.ax.yaxis.set_major_locator(MultipleLocator(step))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'))
    cb.ax.tick_params(labelsize=FS['cbar_tick'])
    return cb


def cbar_slot(fig, slot, im, label, step=0.5, box=(0.3, 0.25, 0.4, 0.5)):
    """Colorbar in its own gridspec slot (vertically centred inset), for hand-built layouts. box = x0,y0,w,h in slot fraction."""
    holder = fig.add_subplot(slot); holder.axis('off')
    cax = holder.inset_axes(list(box))
    cb = fig.colorbar(im, cax=cax); cb.set_label(label, fontsize=FS['cbar_label'] - 1)
    cb.ax.yaxis.set_major_locator(MultipleLocator(step))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'))
    cb.ax.tick_params(labelsize=FS['cbar_tick'] - 1)
    return cb
