"""构建静态地理通道（水深 / 离岸距离 / 坡度），落到 cache/static/geo.npz。

为什么需要：云洞里没有任何观测，唯一还能提供信息的是**不随天气变化的地理结构**。
南海的表层锋面、上升流、近岸梯度都与水深强相关，而模型现在完全没有这层信息。

数据源：
  水深  CMEMS GLO-MFC 001_030 全球 1/12° 水深（覆盖整个模型域）
  海陆  cache/target_mask.npz 的 ocean 掩码（与训练同一口径）
输出（全部在网格 grids.LAT/LON 上，**行 0 = 北**，与 plotstyle.draw 的 origin='upper' 一致）：
  depth   水深 (m)，海域为正，陆地填 0
  dist    到最近陆地的距离 (km)
  slope   水深梯度模 |∇h| (m/格)，归一化前
用法:
  python scripts/build_static_geo.py
"""
import os, sys
import numpy as np
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids

BATHY = ("/data/CMEMS_GLOBAL_MULTIYEAR_PHY_001_030_daily_full/static/"
         "GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_static_202311/"
         "GLO-MFC_001_030_mask_bathy.nc")
OUT = os.path.join(ROOT, "cache", "static")
PX_KM = 0.02 * 111.0


def main():
    os.makedirs(OUT, exist_ok=True)
    d = xr.open_dataset(BATHY)
    var = "deptho" if "deptho" in d else ("depth" if "depth" in d else list(d.data_vars)[0])
    lon, lat = d["longitude"].values, d["latitude"].values
    z = d[var].values.astype("f8")
    print(f"源 {var}: {z.shape}, lon {lon.min():.3f}–{lon.max():.3f}, "
          f"lat {lat.min():.3f}–{lat.max():.3f}")

    # 目标网格：LAT 由 29 递减到 15（北向上），LON 递增
    iy = np.searchsorted(lat, grids.LAT)                    # 源纬度递增
    ix = np.searchsorted(lon, grids.LON)
    IY, IX = np.meshgrid(np.clip(iy, 0, len(lat) - 1), np.clip(ix, 0, len(lon) - 1), indexing="ij")
    depth = z[IY, IX]
    print(f"插值后 {depth.shape}，有效格 {int(np.isfinite(depth).sum())}，"
          f"范围 {np.nanmin(depth):.0f}–{np.nanmax(depth):.0f} m")

    ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"]
    depth = np.where(ocean & np.isfinite(depth), np.maximum(depth, 0.0), 0.0).astype("f4")

    # 离岸距离：到最近非海域格的距离（km）。在 0.02° 网格上按格数×2.22 km 近似。
    from scipy.ndimage import distance_transform_edt
    dist = (distance_transform_edt(ocean) * PX_KM).astype("f4")

    # 坡度（每格）：只在海域内计算，避免陆地边界的人为跳变
    gy, gx = np.gradient(np.where(ocean, depth, np.nan))
    slope = np.hypot(np.nan_to_num(gy), np.nan_to_num(gx)).astype("f4")

    np.savez_compressed(os.path.join(OUT, "geo.npz"), depth=depth, dist=dist,
                        slope=slope, ocean=ocean)
    print("写出", os.path.join(OUT, "geo.npz"))
    for k, a in (("depth", depth), ("dist", dist), ("slope", slope)):
        v = a[ocean]
        print(f"  {k:>6}: 中位 {np.median(v):.2f}  5% {np.percentile(v,5):.2f}  "
              f"95% {np.percentile(v,95):.2f}")


if __name__ == "__main__":
    main()
