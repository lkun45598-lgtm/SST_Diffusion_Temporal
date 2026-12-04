# 数据协议（Data Protocol）

所有结论基于 2026-12-04 对原始文件的实测，原始数据只读不改。任何字段、路径变化先重跑
`scripts/check_data.py` 再更新本文件。

## 1. NSCS（ROMS/COAWST 模式，Stage 1 预训练）

路径：`/data/NSCS_ocean_data`

- `NSCS_expandgrdV3.nc`：ROMS 静态网格，`eta_rho=400, xi_rho=800`，曲线正交 Arakawa C 网格。
  - `lon_rho/lat_rho`：104.84–122.74°E，15.31–28.02°N；`mask_rho`：0 陆 / 1 水，海占 **55.08%**。
  - 网格间距 1.17–4.65 km（非均匀），不是等经纬度网格。
- `dyn/coawst_avg_NNNNN.nc`：10592 个逐日平均文件，`temp(ocean_time, s_rho, eta_rho, xi_rho)`。
  - 单位 **°C**（`units=Celsius`），60 层 sigma，`s_rho` 从 −0.9917 到 −0.00833，
    **`s_rho` 末位（index −1）是表层**（最接近 0）。
  - 时间：`ocean_time` = seconds since 1994-01-01，首值 43200 s（中午），
    末值 9.151056e8 s；覆盖 1994-01-01 至 2022-12-31，逐日、无缺。
  - 单文件 713 MB，全目录 ~7.4 TB。**必须按需只读表层切片**（`decode_times=False` +
    `isel` 索引），不要整读。
- 单文件表层温度实测 13.18–25.76 °C，均值 20.50 °C。
- 性质：模式输出，**无云、无缺测**；海陆由 `mask_rho` 给出。可整场作标签。

## 2. LLC4320（MITgcm，Stage 2 时空训练）

根：`/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mitgcm_llc4320_sst/south_china_sea_north`

- 90 个层目录 `layer_01 … layer_90`。**只用 `layer_01`**：`depth=0.5 m`，即表层
  （`model_vertical_index: 0`；`layer_90` 深度 6760 m 且全 NaN）。
  用户明确要求"llc 只要表层"。
- `layer_01/raw/YYYYMM/DD/MITgcm_LLC4320_THETA_YYYYMMDDTHHMMSSZ.nc`
  - `theta(time, face, j, i)`，face 固定 5，`i=2832..3167`（336），`j=68..566`（499）。
  - 单位 **°C**（实测 23.2–30.4，均值 29.1；若是 K 不会是这个量级）。
  - 区域 111–118°E、15–24°N，曲线网格；坐标在 `geo/LLC4320_regional_grid.nc` 的 `XC/YC`，
    海陆掩码 `geo/LLC4320_wet_mask.nc` 的 `maskC`。
- 时间：`lists/expected_hourly_snapshots.jsonl` 10312 条，2011-09-13T00:00Z 至
  2012-11-15T15:00Z，逐小时。其中末条 `20121115T150000Z` 文件缺失，实际可用 10311 帧，相邻严格 60 分钟，可作 11 帧连续窗口（T=11）。
- 性质：模式输出，无云；可整场作标签。空间分辨率约 2 km，与 NSCS 不同，需统一到目标网格。

## 3. JAXA L3（真实卫星，Stage 3 适配）

路径：`/data/sst_data/sst_missing_value_imputation/jaxa_data/jaxa_extract_L3`

- 目录 `YYYYMM/DD/HH/YYYYMMDDHH0000.nc`，逐小时，每天 24 个文件。
- 覆盖 2015-07 至 2025-03（117 个月），另有 `missing_date.txt` 记录缺日。
- 变量 `sea_surface_temperature(time, lat, lon)`，float32，单位 **K**。
- 网格：`lat 24.0→15.0`（**降序**）、`lon 111.0→118.0`，451×351，0.02°。
- 值是真实卫星观测；**云下/无效像素是未知量**，不是 0。
- 训练/评估时先算 `M_real = isfinite(sst)`（必要时叠加 QC），云下永远不进损失。

## 4. MUR（0.01° L4 融合产品，参考/对照）

根：`/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mur_sst`

- `raw/YYYYMM/DD/YYYYMMDD090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1.nc`，逐日 09:00 UTC。
- 覆盖 2002-06 至 2026-11（294 个月）。
- 变量：`analysed_sst`（**K**）、`analysis_error`、`mask`、`sea_ice_fraction`；
  全球 `lat 17999 × lon 36000`，磁盘约 348 MB/文件（解压后 ~18 GB）。
- 坐标：`lat=−89.99..89.99`、`lon=−180..180`（0.01°）。
- 使用方式：**必须按区域切片后再读**（`isel` 经纬索引），否则一次就是十几 GB。
- `geo/mur_grid.nc` 是同一网格的 `latitude/longitude` 2D 场（不需要，规则网格可直接算索引）。
- `cut/` 为空目录（尚未做区域裁剪）；`lists/` 是逐月下载清单（含 md5），可用于完整性校验。

## 5. 统一约定

| 项目 | 约定 |
|---|---|
| 单位 | 全部转为 °C；K 源减 273.15 |
| 缺测 | 用 mask 表达，不用数值 0 当缺测；陆地与缺失分开编码 |
| 域外 | NSCS 域外标"域外/未知"，**不得标成陆地** |
| 归一化 | `x_norm = (x_°C − mu) / scale`，mu/scale 存 `configs/data/*.yaml`，三阶段一致 |
| 时间 | UTC；LLC/JAXA 逐小时，NSCS/MUR 逐日 |
| 目标网格 | 0.02° 规则经纬网格（待用户确认边界后写死），重采样记录方法 |

## 6. 已知待确认

1. "NSCS 区域"边界：ROMS 全域还是 111–118°E/15–24°N 子区（与 JAXA/LLC 对齐）。
2. 是否用 MUR 参与训练，还是只作 0.01° 高分参考与统计对照。
3. JAXA 的 QC 规则（原文件只有 SST 变量，缺失是否为 NaN 足够）。

## 7. 实测补充（check_data.py，2026-12-04）

- NSCS：抽样 6 个文件，海洋像素内 NaN = 0；逐日间隔严格 1.0000 d（10592 文件跨 10591 d）。
  表层 °C 范围随季节 8.9–31.4。
- LLC：湿点 82.1%，湿点内无 NaN；表层 23.2–30.4 °C。
- JAXA：抽样两帧有效率 0.8%（2015-07-07 00 时）与 54.4%（2020-05-16 12 时），
  说明有效率随帧变化极大，训练帧需按有效率筛选；JAXA 的 K 值 295.7–305.1。
- MUR：111–118°E/15–24°N 切片 901×701，有效 84.4%（其余为陆地），单位 kelvin。
- **磁盘**：`/data1` 仅剩约 104 GB（99% 已满）。缓存规模必须先估算；NSCS 表层
  400×800×10592 float32 ≈ 13.6 GB，可接受，但不要缓存多层或全球 MUR。
