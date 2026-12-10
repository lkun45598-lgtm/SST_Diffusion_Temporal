"""流场信息天花板诊断（零训练、零采样）。

回答两个问题，它们决定「流场/运动补偿」这条路值不值得做：

  Q1 保真度：从 12 帧**可见观测**估出来的运动场，离真运动场有多远？
  Q2 增益上限：用**真**运动场做反向平流，能把历史观测对齐到目标时刻到什么程度？
     真实管线里只能用 Q1 那个估计场，所以两个数必须一起看。

做法：LLC 逐小时真值 + 真实 JAXA 12 帧云掩码（与训练同一构造）。
  - 真运动：两帧完整 LLC 场分块相位相关。
  - 估计运动：同样的场先盖云，只用可见像素分块估计。
  - 平流重建：洞内格点按运动反向追踪，采历史观测，按时龄指数加权。
  - 对照：静止时间平均、线性插值（已有 baseline_interp）。

判据：真运动平流若不能明显优于「无运动时间平均」，则平流假设在本数据上不成立，
不必再建 encoder；估计运动若明显差于真运动，则必须先解决估流质量。

用法:
  python scripts/diag_flow_ceiling.py --n 8
输出:
  outputs/reports/flow_ceiling/{per_case.json, summary.json}
"""
import argparse, importlib.util, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids

CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "outputs/reports/flow_ceiling")
T = 12
BS = 64
STRIDE = 32
MIN_FRAC = 0.5


def _load(name):
    idx = json.load(open(os.path.join(CACHE, name, "index.json")))
    arr = np.memmap(os.path.join(CACHE, name, "sst.dat"), "f4", "r",
                    shape=(len(idx), *grids.SHAPE))
    return arr, [e["time"] for e in idx]


def _windows(times, n=T):
    t = np.array(times, dtype="datetime64[s]")
    d = np.diff(t)
    ok = d == np.timedelta64(1, "h")
    return [i for i in range(len(t) - n + 1) if ok[i:i + n - 1].all()]


def _blocks(H, W):
    ys = list(range(0, max(H - BS, 0) + 1, STRIDE)) or [0]
    xs = list(range(0, max(W - BS, 0) + 1, STRIDE)) or [0]
    return ys, xs


def flow_block(A, mA, B, mB, upsample=10):
    """A 晚、B 早两帧，返回块中心处 B→A 的位移 (u 列向, v 行向)，px/帧；无效块 NaN。"""
    from skimage.registration import phase_cross_correlation
    H, W = A.shape
    u = np.full((H, W), np.nan, "f4")
    v = np.full((H, W), np.nan, "f4")
    for y0 in _blocks(H, W)[0]:
        for x0 in _blocks(H, W)[1]:
            sa = (slice(y0, y0 + BS), slice(x0, x0 + BS))
            if mA[sa].mean() < MIN_FRAC or mB[sa].mean() < MIN_FRAC:
                continue
            a = np.where(mA[sa], A[sa], np.nanmean(A[sa][mA[sa]]))
            b = np.where(mB[sa], B[sa], np.nanmean(B[sa][mB[sa]]))
            a = a - a.mean()
            b = b - b.mean()
            if a.std() < 1e-6 or b.std() < 1e-6:       # 平坦块相位相关无意义
                continue
            sh, _, _ = phase_cross_correlation(b, a, upsample_factor=upsample,
                                               normalization=None)
            # phase_cross_correlation(b, a) 给的是「把 a 平移 sh 对齐 b」，即 A→B；
            # 我们要的是 B→A，取负号（已用已知位移的合成图验证）。
            v[y0 + BS // 2, x0 + BS // 2] = -float(sh[0])
            u[y0 + BS // 2, x0 + BS // 2] = -float(sh[1])
    return u, v


def _dense(uv, clip=2.5, default=0.0):
    """稀疏块位移 → 稠密场：先截断离群，再最近邻填充，最后轻度平滑。uv (n,H,W)。"""
    from scipy.ndimage import distance_transform_edt, median_filter, gaussian_filter
    out = np.empty_like(uv)
    for k in range(uv.shape[0]):
        a = np.clip(uv[k], -clip, clip)
        a = median_filter(np.nan_to_num(a, nan=0.0), size=3)      # 去孤立坏块
        a = np.where(np.isfinite(uv[k]), a, np.nan)
        m = np.isfinite(a)
        if not m.any():
            out[k] = default
            continue
        idx = distance_transform_edt(~m, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
        out[k] = gaussian_filter(a, 16)                            # 块状拼接的台阶
    return out


def back_advect(fields, valid, u, v, sigma_age=3.0):
    """洞内格点按时龄加权采历史观测。u/v (T-1,H,W) 为 k-1→k 的位移（px）。"""
    from scipy.ndimage import map_coordinates
    Tn, H, W = fields.shape
    est = np.zeros((H, W))
    wsum = np.zeros((H, W))
    yy, xx = np.mgrid[0:H, 0:W].astype("f8")
    uu, vv = yy.copy(), xx.copy()                      # 追踪坐标，从目标帧自身出发
    wv = np.ones((H, W))
    for age in range(Tn):
        k = Tn - 1 - age
        val = map_coordinates(np.where(valid[k], fields[k], 0.0), [uu, vv], order=1, mode="nearest")
        ok = map_coordinates(valid[k].astype("f8"), [uu, vv], order=0, mode="nearest") > 0.5
        w = wv * ok
        est += w * val
        wsum += w
        if k == 0:
            break
        uu = uu - v[k - 1]                              # v 是行向位移 → 更新行坐标
        vv = vv - u[k - 1]                              # u 是列向位移 → 更新列坐标
        wv = wv * np.exp(-1.0 / sigma_age)
    return np.where(wsum > 0, est / np.maximum(wsum, 1e-9), np.nan), wsum


def _linear(truth, visible, sea):
    spec = importlib.util.spec_from_file_location("bl", os.path.join(ROOT, "scripts/baseline_interp.py"))
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    return bl.fill("linear", truth, visible, sea, fallback=float(np.nanmean(truth[sea])))


def run_case(li, mi):
    L, lt = _load("llc")
    J, jt = _load("jaxa")
    ql = np.memmap(os.path.join(CACHE, "jaxa/ql.dat"), "u1", "r", shape=(len(jt), *grids.SHAPE))
    ocean = np.load(os.path.join(CACHE, "target_mask.npz"))["ocean"]

    fields = np.stack([np.asarray(L[li + j]) for j in range(T)]).astype("f8")
    jf = np.stack([np.asarray(J[mi + j]) for j in range(T)])
    jq = np.stack([np.asarray(ql[mi + j]) for j in range(T)])
    cloud = ~(np.isfinite(jf) & (jq >= 4) & ocean[None])
    sea = np.isfinite(fields[0]) & ocean
    valid = sea & ~cloud
    gt = fields[T - 1]
    hole = sea & ~valid[T - 1] & np.isfinite(gt)
    if hole.sum() < 2000:
        return None

    ut = np.full((T - 1,) + grids.SHAPE, np.nan, "f4")
    vt = np.full((T - 1,) + grids.SHAPE, np.nan, "f4")
    ue = np.full((T - 1,) + grids.SHAPE, np.nan, "f4")
    ve = np.full((T - 1,) + grids.SHAPE, np.nan, "f4")
    for k in range(1, T):
        ut[k - 1], vt[k - 1] = flow_block(fields[k], sea, fields[k - 1], sea)
        ue[k - 1], ve[k - 1] = flow_block(np.where(valid[k], fields[k], 0.0), valid[k],
                                          np.where(valid[k - 1], fields[k - 1], 0.0), valid[k - 1])

    # Q1：真运动 vs 估计运动（只在两者都给值的块上比）
    spd_t, spd_e, ang = [], [], []
    for k in range(T - 1):
        m = np.isfinite(ut[k]) & np.isfinite(ue[k])
        if m.sum() < 10:
            continue
        a_t, a_e = np.hypot(ut[k][m], vt[k][m]), np.hypot(ue[k][m], ve[k][m])
        spd_t.append(float(np.median(a_t))); spd_e.append(float(np.median(a_e)))
        ok = (a_t > 0.2) & (a_e > 0.2)                  # 静止块角度无意义
        if ok.sum() >= 5:
            d = (ut[k][m] + 1j * vt[k][m])[ok] * np.conj((ue[k][m] + 1j * ve[k][m])[ok])
            ang.append(float(np.median(np.degrees(np.abs(np.angle(d))))))

    # Q2：平流重建（真运动 / 估计运动）+ 两个无运动对照
    est_true, _ = back_advect(fields, valid, _dense(ut), _dense(vt))
    est_est, _ = back_advect(fields, valid, _dense(ue), _dense(ve))
    w = valid.astype("f8")
    est_static = np.where(w.sum(0) > 0, (np.where(valid, fields, 0.0) * w).sum(0)
                          / np.maximum(w.sum(0), 1e-9), np.nan)
    lin = _linear(gt, valid[T - 1], sea)

    def _rmse(p):
        d = (p[hole] - gt[hole]); d = d[np.isfinite(d)]
        return float(np.sqrt((d ** 2).mean())) if d.size else np.nan

    return dict(llc_time=str(lt[li + T - 1]), mask_time=str(jt[mi + T - 1]),
                hole_px=int(hole.sum()), hole_frac=float(hole.sum() / max(sea.sum(), 1)),
                rmse_static=_rmse(est_static), rmse_linear=_rmse(lin),
                rmse_adv_true=_rmse(est_true), rmse_adv_est=_rmse(est_est),
                spd_true=float(np.mean(spd_t)) if spd_t else np.nan,
                spd_est=float(np.mean(spd_e)) if spd_e else np.nan,
                ang_err=float(np.mean(ang)) if ang else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--step", type=int, default=97)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    _, lt = _load("llc"); _, jt = _load("jaxa")
    lw, jw = _windows(lt), _windows(jt)
    print(f"可用窗口：LLC {len(lw)}，JAXA 掩码 {len(jw)}", flush=True)
    recs = []
    for i, li in enumerate(lw[::a.step][:a.n]):
        mi = jw[(i * 137) % len(jw)]
        r = run_case(li, mi)
        if not r:
            continue
        recs.append(r)
        print(f"  {r['llc_time'][:13]} 洞 {r['hole_px']:>6}px({r['hole_frac']*100:.0f}%)  "
              f"静止 {r['rmse_static']:.3f} linear {r['rmse_linear']:.3f} "
              f"平流真 {r['rmse_adv_true']:.3f} 平流估 {r['rmse_adv_est']:.3f}  "
              f"速度 真{r['spd_true']:.2f}/估{r['spd_est']:.2f}px 角度差 {r['ang_err']:.0f}°",
              flush=True)
    json.dump(recs, open(os.path.join(OUT, "per_case.json"), "w"), indent=1)
    if recs:
        keys = ("rmse_static", "rmse_linear", "rmse_adv_true", "rmse_adv_est",
                "spd_true", "spd_est", "ang_err")
        summ = {k: dict(median=float(np.nanmedian([r[k] for r in recs])),
                        mean=float(np.nanmean([r[k] for r in recs]))) for k in keys}
        json.dump(dict(n=len(recs), **summ), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
        for k in keys:
            print(f"{k:>15}: 中位 {summ[k]['median']:.3f}  均值 {summ[k]['mean']:.3f}")


if __name__ == "__main__":
    main()
