"""目标网格与三源映射。

目标网格：0.02°，104.00–123.00°E，15.00–29.00°N，951×701，第 0 行在北（北向上），
第 0 列在西。单位 °C，缺失用 NaN，海陆用独立的布尔掩码，绝不以数值 0 表示缺失。

选择这个网格的理由（2026-12-04 实测）：
  * JAXA L3C 原生网格 lat = 60 − 0.02n、lon = 80 + 0.02m，与目标网格逐点重合（最大偏差 3e-6°），
    因此 JAXA 只需裁剪，不做任何插值。
  * MUR 原生 0.01° 网格的偶数点与目标网格重合（lat 11899 → 10499 步长 −2，
    lon 28400 → 30300 步长 2），因此 MUR 只做 2× 抽点，不插值、不平均。
  * LLC4320 face 5 的本地格距中位数 0.0193°（与 0.02° 之比 1.03），是唯一需要双线性重采样的源，
    重采样近似 1:1，对高频影响最小。
"""
import os

import numpy as np

LON0, LON1 = 104.0, 123.0
LAT_S, LAT_N = 15.0, 29.0
STEP = 0.02
NLON = 951
NLAT = 701
SHAPE = (NLAT, NLON)

# 北向上：第 0 行 = 29.00°N，第 700 行 = 15.00°N
LON = np.round(np.arange(LON0, LON1 + 1e-9, STEP), 2).astype("float32")
LAT = np.round(np.arange(LAT_N, LAT_S - 1e-9, -STEP), 2).astype("float32")
assert LON.size == NLON and LAT.size == NLAT, (LON.size, LAT.size)

# JAXA L3C：切片边界（不含上界）。lat 29.00 -> n=1550, 15.00 -> n=2250；
# lon 104.00 -> m=1200, 123.00 -> m=2150。
JAXA_LAT = (1550, 2251)   # 29.00 .. 15.00
JAXA_LON = (1200, 2151)   # 104.00 .. 123.00

# MUR：起点 + 步长（负号表示行号递减）。lat 11899 -> 10499，lon 28400 -> 30300。
MUR_LAT = (11899, -2)
MUR_LON = (28400, 2)

# LLC4320 全球表层：NSCS 框完全落在 face 5。范围取自框内格点并各留 10 格余量。
LLC_FACE = 5
LLC_J = (58, 869)         # 811 行
LLC_I = (2486, 3418)      # 932 列

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
LLC_W_FILE = os.path.join(CACHE, "llc_face5_regrid.npz")

# 源数据根目录：默认本地路径；远端（如 10.16.46.215）用 SST_DATA_ROOT 覆盖。
SST_ROOT = os.environ.get("SST_DATA_ROOT", "/data/sst_data/sst_missing_value_imputation")
LLC_GRID_NC = os.path.join(SST_ROOT, "Jaxa_Vaild/mitgcm_llc4320_sst/global_top/geo/LLC4320_surface_grid.nc")
LLC_MASK_NC = os.path.join(SST_ROOT, "Jaxa_Vaild/mitgcm_llc4320_sst/global_top/geo/LLC4320_surface_wet_mask.nc")


def latlon():
    """(LAT, LON)，北向上，供绘图 extent 使用。"""
    return LAT, LON


# --------------------------------------------------------------------------- JAXA
def jaxa_crop(da, lat_name="lat", lon_name="lon"):
    """把 JAXA L3C 的 (lat, lon) 子区裁到目标网格，返回 (636, 896)。

    JAXA 原生 lat 降序（24→15 的方向），与目标网格同向，直接切片即可。
    """
    a, b = JAXA_LAT
    c, d = JAXA_LON
    return da.isel({lat_name: slice(a, b), lon_name: slice(c, d)})


# --------------------------------------------------------------------------- MUR
def mur_crop(da, lat_name="lat", lon_name="lon"):
    """把 MUR 全球场抽取到目标网格（0.01° 的偶数点），返回 (701, 951)。

    **直接抽点，不做抗混叠低通**——这是实测决定，不是疏忽：
    `scripts/check_mur_subsample.py` 用局部掩码感知滤波测得，抽点折叠进带内的能量只有
    0.0033 °C（8 帧跨四季均值），相当于 MUR 在 12.5–25 c/deg 频段自身幅值 0.0093 °C 的
    36%，但绝对量是 SOTA RMSE（0.43 °C）的 0.8%，可以忽略。2×2 块平均同样无效。
    详见 outputs/reports/mur_subsample.md。

    更重要的结论来自同一份报告：MUR 在 12.5–25 c/deg 的幅值仅 0.0093 °C，
    说明其标称 0.01° 显著高估有效分辨率，**不能作为细尺度真值**，只用于 Stage 1 预训练。
    """
    la, ls = MUR_LAT
    lo, os_ = MUR_LON
    return da.isel({lat_name: slice(la, la + ls * NLAT, ls),
                    lon_name: slice(lo, lo + os_ * NLON, os_)})


# --------------------------------------------------------------------------- LLC
def build_llc_weights(path=LLC_W_FILE, verbose=True):
    """计算 LLC face 5 → 目标网格的双线性权重（一次，缓存到 npz）。

    返回 dict：idx (N,4) int32（展平到 LLC_J×LLC_I 子区的索引）、w (N,4) float32、
    ok (N,) bool（目标点是否落在 LLC 子区内）。
    """
    import xarray as xr
    from scipy.interpolate import LinearNDInterpolator

    j0, j1 = LLC_J
    i0, i1 = LLC_I
    nj, ni = j1 - j0, i1 - i0
    with xr.open_dataset(LLC_GRID_NC, decode_times=False) as g:
        xc = g.XC.isel(face=LLC_FACE, j=slice(j0, j1), i=slice(i0, i1)).values
        yc = g.YC.isel(face=LLC_FACE, j=slice(j0, j1), i=slice(i0, i1)).values

    # (j, i) 作为 (lon, lat) 的函数：曲线网格的逆映射，用线性三角插值
    jj, ii = np.meshgrid(np.arange(nj, dtype="f8"), np.arange(ni, dtype="f8"), indexing="ij")
    pts = np.column_stack([xc.ravel(), yc.ravel()])
    fj = LinearNDInterpolator(pts, jj.ravel())
    fi = LinearNDInterpolator(pts, ii.ravel())

    glon, glat = np.meshgrid(LON.astype("f8"), LAT.astype("f8"))
    fjv = fj(glon, glat).ravel()
    fiv = fi(glon, glat).ravel()
    ok = np.isfinite(fjv) & np.isfinite(fiv)

    # 双线性：把小数索引夹到 [0, n-2] 内（边缘点取最近的合法单元）
    fjv = np.clip(fjv, 0, nj - 1 - 1e-6)
    fiv = np.clip(fiv, 0, ni - 1 - 1e-6)
    j0f = np.floor(fjv).astype("i4")
    i0f = np.floor(fiv).astype("i4")
    wy = (fjv - j0f).astype("f4")
    wx = (fiv - i0f).astype("f4")

    idx = np.stack([
        j0f * ni + i0f,
        j0f * ni + i0f + 1,
        (j0f + 1) * ni + i0f,
        (j0f + 1) * ni + i0f + 1,
    ], 1).astype("i4")
    w = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], 1).astype("f4")
    idx[~ok] = 0
    w[~ok] = 0

    out = dict(idx=idx, w=w, ok=ok, nj=nj, ni=ni)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, idx=idx, w=w, ok=ok, nj=nj, ni=ni)
    if verbose:
        print(f"[llc] weights built: {ok.sum()} / {ok.size} target points covered, cache -> {path}")
    return out


def load_llc_weights(path=LLC_W_FILE):
    if not os.path.exists(path):
        return build_llc_weights(path)
    z = np.load(path)
    return {k: z[k] for k in z.files}


def llc_regrid(field, wet, weights):
    """把 LLC face5 子区场 (nj, ni) 双线性重采样到目标网格 (636, 896)。

    field: °C，wet: 0/1 掩码。陆地（wet=0）不参与加权，避免跨陆插值。
    返回 (sst (636,896) float32, ocean_fraction (636,896) float32)。
    """
    n = NLAT * NLON
    f = np.asarray(field, dtype="f4").ravel()
    m = np.asarray(wet, dtype="f4").ravel()
    idx, w, ok = weights["idx"], weights["w"], weights["ok"]

    wf = w * m[idx]
    den = wf.sum(1)
    num = (wf * f[idx]).sum(1)
    sst = np.full(n, np.nan, dtype="f4")
    good = ok & (den > 1e-6)
    sst[good] = num[good] / den[good]
    ocean_frac = np.zeros(n, dtype="f4")
    ocean_frac[ok] = den[ok]           # 双线性权重和为 1，den 即海洋覆盖率
    return sst.reshape(SHAPE), ocean_frac.reshape(SHAPE)
