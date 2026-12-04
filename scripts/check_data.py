"""Step 1 数据检查：NSCS / LLC(layer_01) / JAXA / MUR 的结构、单位、时间连续性、缺测比例。
只读原始数据；报告写到 --out 目录（默认 outputs/reports）。
用法: /home/lz/miniconda3/envs/pytorch/bin/python scripts/check_data.py [--out DIR] [--nscs-sample N]
设计：只读极小切片（单个表层、单个小时），不整文件加载。"""
import argparse, glob, json, os, re
import numpy as np
import xarray as xr

NSCS = "/data/NSCS_ocean_data"
SST = "/data/sst_data/sst_missing_value_imputation"
JAXA = f"{SST}/jaxa_data/jaxa_extract_L3"
MUR = f"{SST}/Jaxa_Vaild/mur_sst"
LLC = f"{SST}/Jaxa_Vaild/mitgcm_llc4320_sst/south_china_sea_north/layer_01"


def rep(lines, s=""):
    print(s); lines.append(s)


def check_nscs(L, n_sample):
    rep(L, "## NSCS (ROMS/COAWST)")
    g = xr.open_dataset(f"{NSCS}/NSCS_expandgrdV3.nc", decode_times=False)
    lon, lat, mk = g.lon_rho.values, g.lat_rho.values, g.mask_rho.values
    rep(L, f"- 网格 {lon.shape}, lon {lon.min():.3f}-{lon.max():.3f}, lat {lat.min():.3f}-{lat.max():.3f}, 海占 {mk.mean()*100:.2f}%")
    files = sorted(glob.glob(f"{NSCS}/dyn/coawst_avg_*.nc"))
    rep(L, f"- 动力场文件数 {len(files)}（metadata 声明 10592）")
    idx = np.unique(np.linspace(0, len(files) - 1, n_sample).astype(int))
    times, tmin, tmax = [], [], []
    for i in idx:
        d = xr.open_dataset(files[i], decode_times=False)
        sst = d.temp.isel(ocean_time=0, s_rho=-1).values          # 表层 = s_rho 末位
        t = float(d.ocean_time.values[0]); times.append(t)
        ocean = mk > 0
        nan_in_ocean = int(np.isnan(sst[ocean]).sum())
        tmin.append(float(np.nanmin(sst[ocean]))); tmax.append(float(np.nanmax(sst[ocean])))
        rep(L, f"  - #{i+1:05d} day={t/86400:.1f} 海内NaN={nan_in_ocean} 表层 {tmin[-1]:.2f}~{tmax[-1]:.2f} °C  units={d.temp.attrs.get('units')}")
        d.close()
    # 时间连续性：抽首尾 + 全部 ocean_time 太慢，这里检查相邻文件间隔
    t0 = xr.open_dataset(files[0], decode_times=False).ocean_time.values[0]
    t1 = xr.open_dataset(files[1], decode_times=False).ocean_time.values[0]
    tn = xr.open_dataset(files[-1], decode_times=False).ocean_time.values[0]
    rep(L, f"- 首两文件间隔 {(t1-t0)/86400:.2f} d；首末跨度 {(tn-t0)/86400:.1f} d / {len(files)-1} 间隔 = {(tn-t0)/86400/(len(files)-1):.4f} d/文件")
    g.close()


def check_llc(L):
    rep(L, "## LLC4320 layer_01 (表层)")
    rows = [json.loads(l) for l in open(f"{LLC}/lists/expected_hourly_snapshots.jsonl")]
    rep(L, f"- 清单 {len(rows)} 条: {rows[0]['time_utc']} -> {rows[-1]['time_utc']}")
    t = np.array([np.datetime64(r["time_utc"][:19]) for r in rows])
    dt = np.diff(t).astype("timedelta64[m]").astype(int)
    u, c = np.unique(dt, return_counts=True)
    rep(L, f"- 相邻间隔(分钟)分布: {dict(zip(u.tolist(), c.tolist()))}")
    gaps = np.where(dt != 60)[0]
    rep(L, f"- 非 60 分钟间隔处 {len(gaps)} 个" + (f"，前 5 个位置 {gaps[:5].tolist()}" if len(gaps) else ""))
    missing = [r["file"] for r in rows if not os.path.exists(f"{LLC}/{r['file']}")]
    rep(L, f"- 清单中文件缺失 {len(missing)} / {len(rows)}" + (f"，例 {missing[:3]}" if missing else ""))
    ok = next(r for r in rows if os.path.exists(f"{LLC}/{r['file']}"))
    d = xr.open_dataset(f"{LLC}/{ok['file']}", decode_times=False)
    th = d.theta.values.squeeze()
    m = xr.open_dataset(f"{LLC}/geo/LLC4320_wet_mask.nc").maskC.values.squeeze()
    rep(L, f"- 形状 {th.shape} depth={float(d.depth.values)} m; 湿点 {m.mean()*100:.1f}%; 湿点NaN={int(np.isnan(th[m>0]).sum())}; 范围 {np.nanmin(th):.2f}~{np.nanmax(th):.2f} °C")


def check_jaxa(L):
    rep(L, "## JAXA L3")
    months = sorted(d for d in os.listdir(JAXA) if re.fullmatch(r"\d{6}", d))
    rep(L, f"- 月目录 {len(months)}: {months[0]} -> {months[-1]}")
    probe = ["201507/07/20150707000000.nc"]
    f = sorted(glob.glob(f"{JAXA}/{months[len(months)//2]}/*/*.nc"))
    probe += [os.path.relpath(f[len(f)//2], JAXA)] if f else []
    for p in probe:
        d = xr.open_dataset(f"{JAXA}/{p}", decode_times=False)
        v = d.sea_surface_temperature.values.squeeze()
        rep(L, f"  - {p}: {v.shape} lat {float(d.lat[0]):.2f}->{float(d.lat[-1]):.2f} lon {float(d.lon[0]):.2f}->{float(d.lon[-1]):.2f} 有效 {np.isfinite(v).mean()*100:.1f}% 范围 {np.nanmin(v):.2f}~{np.nanmax(v):.2f} K")
        d.close()
    rep(L, f"- missing_date.txt 存在: {os.path.exists(f'{JAXA}/missing_date.txt')}")


def check_mur(L):
    rep(L, "## MUR")
    months = sorted(os.listdir(f"{MUR}/raw"))
    rep(L, f"- 月目录 {len(months)}: {months[0]} -> {months[-1]}")
    f = sorted(glob.glob(f"{MUR}/raw/201801/15/*.nc"))
    if not f:
        rep(L, "- 抽样日 2018-01-15 不存在"); return
    d = xr.open_dataset(f[0], decode_times=False)
    # NSCS 目标子区 111-118E / 15-24N，0.01° 规则网格按坐标切片，不整读
    sub = d.analysed_sst.sel(lat=slice(15, 24), lon=slice(111, 118)).isel(time=0)
    v = sub.values
    rep(L, f"- 切片 {v.shape}, 有效 {np.isfinite(v).mean()*100:.1f}%, 范围 {np.nanmin(v):.2f}~{np.nanmax(v):.2f} (units={d.analysed_sst.attrs.get('units')})")
    d.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "reports"))
    ap.add_argument("--nscs-sample", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = ["# 数据清单（check_data.py 自动生成）", ""]
    for fn in (lambda: check_nscs(L, a.nscs_sample), lambda: check_llc(L), lambda: check_jaxa(L), lambda: check_mur(L)):
        try:
            fn()
        except Exception as e:
            rep(L, f"- !! 检查失败: {type(e).__name__}: {e}")
        rep(L)
    open(os.path.join(a.out, "data_inventory.md"), "w").write("\n".join(L))
    print("报告已写入", os.path.join(a.out, "data_inventory.md"))
