"""MW_OI 云下信息天花板诊断（零训练、零采样）。

问题：把当日 MW_OI 当作「云下观测」直接填进去，能比现有模型好多少？
若它连模型都不如，就不值得为它重训一轮；若明显更好，再谈进粗场分支。

做法：拿已落盘的整场结果（full_case*.npz：LLC 真值 + 真实 JAXA 目标帧掩码 +
已有模型预测），把**真值/预测/粗场/线性插值全部块平均到 MW_OI 原生的 0.25°**，
两边在同一网格上比。**不对 MW_OI 做 12.5 倍上采样**——否则测到的增益里会混进
插值核的贡献，说不清是谁的功劳。

判据（事先写定，避免事后解释）：云下 RMSE 需优于模型（E1 全空档 0.607 °C）至少
15%，即 ≲0.52 °C，才值得把微波放进训练侧。

用法:
  python scripts/diag_mwoi_ceiling.py                       # 全部已存 case
  python scripts/diag_mwoi_ceiling.py --cases 160 400
输出:
  outputs/reports/mwoi_ceiling/ceiling.npz + 表 + 图
"""
import argparse, glob, importlib.util, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from training import grids
import plot_mwoi as P

SHOW = os.path.join(ROOT, "outputs/reports/full_llc_show")
OUT = os.path.join(ROOT, "outputs/reports/mwoi_ceiling")
PX_KM = 0.02 * 111.0          # 0.02° 格距约 2.22 km（纬度方向；经度略小，量级足够分档）
BINS = [(0, 50), (50, 150), (150, 1e9)]


def _acc(field, valid, lat_s, lon_s, lat_t, lon_t):
    """把高分辨率场按 0.25° 块累加，返回 (sum, count)，形状同 MW 子域。"""
    ye, xe = P._edges(lat_t), P._edges(lon_t)
    iy = np.searchsorted(ye, lat_s) - 1
    ix = np.searchsorted(xe, lon_s) - 1
    IY, IX = np.meshgrid(iy, ix, indexing="ij")
    ok = (IY >= 0) & (IY < len(lat_t)) & (IX >= 0) & (IX < len(lon_t)) & valid
    num = np.zeros((len(lat_t), len(lon_t)))
    den = np.zeros_like(num)
    np.add.at(num, (IY[ok], IX[ok]), field[ok].astype("f8"))
    np.add.at(den, (IY[ok], IX[ok]), 1.0)
    return num, den


def _bm(field, valid, lat_s, lon_s, lat_t, lon_t):
    num, den = _acc(field, valid, lat_s, lon_s, lat_t, lon_t)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan), den


def _linear(truth, visible, sea):
    spec = importlib.util.spec_from_file_location("bl", os.path.join(ROOT, "scripts/baseline_interp.py"))
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    return bl.fill("linear", truth, visible, sea, fallback=float(np.nanmean(truth[sea])))


def run_case(cid):
    npz = os.path.join(SHOW, f"full_case{cid}.npz")
    meta = json.load(open(os.path.join(SHOW, f"full_case{cid}.json")))
    z = np.load(npz)
    truth = z["truth"].astype("f8")
    sea, visible = z["sea"].astype(bool), z["visible"].astype(bool)
    pred = z["pred"].astype("f8")
    coarse = z["coarse"].astype("f8")
    linear = z["linear"].astype("f8") if "linear" in z.files else _linear(truth, visible, sea)
    hole = sea & ~visible
    if hole.sum() < 1000:
        print(f"case {cid}: 云洞太小，跳过"); return None

    day = meta["target"][:10].replace("-", "")
    mw_sst, mw_err, water, mw_ok, lat_t, lon_t = P._load_inc(day)

    # grids.LAT 北→南，_acc 的 searchsorted 需要递增坐标 → 翻成南→北
    lat_s = grids.LAT[::-1]
    lon_s = grids.LON
    sl = slice(None, None, -1)
    T = truth[sl]
    S, H, V = sea[sl], hole[sl], visible[sl]

    m_truth, n_truth = _bm(T, S, lat_s, lon_s, lat_t, lon_t)
    m_pred, _ = _bm(z["pred"].astype("f8")[sl], S, lat_s, lon_s, lat_t, lon_t)
    m_coarse, _ = _bm(z["coarse"].astype("f8")[sl], S, lat_s, lon_s, lat_t, lon_t)
    m_lin, _ = _bm(linear[sl], S, lat_s, lon_s, lat_t, lon_t)
    m_hole, _ = _bm(H.astype("f8"), S, lat_s, lon_s, lat_t, lon_t)
    m_sea, n_sea = _bm(np.ones_like(T), S, lat_s, lon_s, lat_t, lon_t)

    # 每块到最近可见像素的距离（km）
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~(V & S)) * PX_KM
    m_dist, _ = _bm(dist, H, lat_s, lon_s, lat_t, lon_t)

    # 只用「整块基本是海、基本是云洞」的块，避免海岸混格和半云半清格
    blk = (m_sea > 0.9) & (m_hole > 0.5) & mw_ok & np.isfinite(m_truth)
    rec = dict(case=int(cid), date=meta["target"][:10], k=meta.get("k"),
               n=int(blk.sum()), hole_frac=float(meta.get("missing_fraction", np.nan)))
    for name, arr in (("mw", mw_sst), ("pred", m_pred), ("coarse", m_coarse), ("linear", m_lin)):
        d = arr[blk] - m_truth[blk]
        rec[f"{name}_rmse"] = float(np.sqrt((d ** 2).mean()))
        rec[f"{name}_bias"] = float(d.mean())
        rec[f"{name}_mae"] = float(np.abs(d).mean())
    # 大尺度曲线：看 MW 的随机噪声与模型的结构误差谁先压下去
    for k, tag in ((1, "s0.25"), (2, "s0.5"), (4, "s1.0"), (8, "s2.0")):
        for name, arr in (("mw", mw_sst), ("pred", m_pred), ("coarse", m_coarse)):
            a = _coarsen(arr, blk, k)
            b = _coarsen(m_truth, blk, k)
            ok = np.isfinite(a) & np.isfinite(b)
            rec[f"{name}_{tag}"] = (float(np.sqrt(((a[ok] - b[ok]) ** 2).mean()))
                                    if ok.any() else np.nan)
            rec[f"ncoarse_{tag}"] = int(ok.sum())
            if name == "mw":
                rec[f"truth_{tag}"] = b
                rec[f"mwc_{tag}"], rec[f"predc_{tag}"] = a, _coarsen(m_pred, blk, k)
    for lo, hi in BINS:
        sel = blk & (m_dist >= lo) & (m_dist < hi)
        hi_tag = "inf" if hi > 1e8 else f"{hi:.0f}"
        tag = f"d{lo:.0f}_{hi_tag}"
        rec[f"n_{tag}"] = int(sel.sum())
        for name, arr in (("mw", mw_sst), ("pred", m_pred)):
            rec[f"{name}_{tag}"] = (float(np.sqrt(((arr[sel] - m_truth[sel]) ** 2).mean()))
                                    if sel.any() else np.nan)
    return rec


def _coarsen(field, mask, k):
    """0.25° 场按 k×k 块合并，只保留全部子格有效的块（避免边缘混样）。"""
    H, W = field.shape
    nh, nw = H // k * k, W // k * k
    f = np.where(mask, field, 0.0)[:nh, :nw].reshape(nh // k, k, nw // k, k)
    c = mask[:nh, :nw].reshape(nh // k, k, nw // k, k).sum(axis=(1, 3))
    s = f.sum(axis=(1, 3))
    out = np.where(c == k * k, s / np.maximum(c, 1), np.nan)
    return out


def _scale_curve(recs):
    """各平均尺度下 MW_OI 与模型的误差：MW 的噪声按 1/sqrt(N) 下降，结构化误差不会。"""
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="*",
                    default=[int(os.path.basename(f)[9:12]) if False else int(
                        os.path.basename(f).replace("full_case", "").replace(".npz", ""))
                        for f in sorted(glob.glob(os.path.join(SHOW, "*.npz")))])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    recs = [r for r in (run_case(c) for c in a.cases) if r]

    print(f"\n{'case':>5} {'date':>11} {'n':>5} {'MW_OI':>7} {'coarse':>7} {'linear':>7} {'model':>7}"
          f"  |  {'MW<50':>6} {'MD<50':>6} {'MW>150':>7} {'MD>150':>7}")
    for r in recs:
        print(f"{r['case']:>5} {r['date']:>11} {r['n']:>5} "
              f"{r['mw_rmse']:>7.3f} {r['coarse_rmse']:>7.3f} {r['linear_rmse']:>7.3f} "
              f"{r['pred_rmse']:>7.3f}  |  {r['mw_d0_50']:>6.3f} {r['pred_d0_50']:>6.3f} "
              f"{r['mw_d150_inf']:>7.3f} {r['pred_d150_inf']:>7.3f}")
    if recs:
        for name in ("mw", "coarse", "linear", "pred"):
            v = np.array([r[f"{name}_rmse"] for r in recs])
            b = np.array([r[f"{name}_bias"] for r in recs])
            print(f"{name:>7}: RMSE 均值 {v.mean():.3f} 中位 {np.median(v):.3f}  bias {b.mean():+.3f}")
        np.savez_compressed(os.path.join(OUT, "ceiling.npz"),
                            **{k: np.array([r[k] for r in recs]) for k in recs[0]})
        print("写出", os.path.join(OUT, "ceiling.npz"))


if __name__ == "__main__":
    main()
