"""整场（951×701）重建可视化：观测 / 真值 / 重建 / |误差|。

为什么分块：训练时 `attn_resolutions=[32]`，attention 只在 256 输入对应的特征图分辨率上生效；
直接喂 951×701 会让那一层完全不触发，与训练时的网络行为不一致。所以按 256 分块、
stride 128 重叠推理，用余弦权重拼接。

中心化与训练一致：每块用**本块可见观测均值**中心化（center=visible），scale 用 checkpoint
里记录的 norm_scale。逐块还原成 °C 后再拼，因此块间不存在整体偏移。

云洞形状取自真实 JAXA 缺失掩码（整帧搬过来，不做形状修改），与训练时 cloudmask.py 的做法一致。
真值取 MUR（Stage 1 的整场标签），所以误差只在云洞区统计。

用法:
  python scripts/recon_full.py --ckpt <ckpt> --date 2020-08-15 --nsamples 8 --reinject
输出:
  outputs/reports/figures/full_<tag>.png
"""
import argparse, json, os, sys
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training import grids
from training.cloudmask import get_bank
from training.cond_edm import build_model, heun_sample
from training.plotstyle import (apply_paper_style, sst_cmap, err_cmap, compose, draw,
                                gray_base, style_axes, title, annotate_metric, save_fig)


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    norm = yaml.safe_load(open(os.path.join(ROOT, "configs/data/norm.yaml")))
    mu0 = float(norm["mu"])
    scale = float(cfg.get("norm_scale") or norm["scale"])
    return ck, cfg, mu0, scale


def pick_mur_frame(date):
    """按日期取 MUR 帧号；date=None 时取最后一帧有效场。"""
    d = os.path.join(ROOT, "cache", "mur")
    idx = json.load(open(os.path.join(d, "index.json")))
    t = np.array([np.datetime64(e["time"]) for e in idx])
    done = np.load(os.path.join(d, "done.npy"))
    if date:
        want = np.datetime64(date)
        cand = np.where((t.astype("datetime64[D]") == want) & done)[0]
        if len(cand) == 0:
            raise SystemExit(f"缓存里没有 {date} 的有效 MUR 帧")
        return int(cand[0]), d
    ok = np.where(done)[0]
    return int(ok[-1]), d


def full_cloud_mask(region, target, seed=0):
    """整帧搬一张真实 JAXA 缺失掩码，选覆盖率落在 target 区间的帧。"""
    bank = get_bank()
    rng = np.random.default_rng(seed)
    n_reg = max(int(region.sum()), 1)
    best, best_gap = None, 9.0
    for i in rng.permutation(len(bank.pool))[:400]:
        m = bank.missing(int(i), (slice(None), slice(None))) & region
        f = float(m.sum()) / n_reg
        if target[0] <= f <= target[1]:
            return m, int(i), f
        gap = min(abs(f - target[0]), abs(f - target[1]))
        if gap < best_gap:
            best, best_gap, bi, bf = m, gap, int(i), f
    return best, bi, bf


def ramp(n, r, low, high):
    """一维拼接权重：只在存在相邻块的一侧做余弦过渡。"""
    x = np.arange(n, dtype="f4")
    w = np.ones(n, dtype="f4")
    if low:
        s = np.clip(x / r, 0, 1)
        w = np.minimum(w, 0.5 - 0.5 * np.cos(np.pi * s))
    if high:
        s = np.clip((n - 1 - x) / r, 0, 1)
        w = np.minimum(w, 0.5 - 0.5 * np.cos(np.pi * s))
    return w


def tile_positions(n, size, stride):
    pos = list(range(0, max(n - size, 0) + 1, stride))
    if not pos or pos[-1] + size < n:
        pos.append(max(n - size, 0))
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--date", default="", help="MUR 日期 YYYY-MM-DD；空=取缓存最后一帧")
    ap.add_argument("--nsamples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4, help="一次并行多少块（×nsamples）")
    ap.add_argument("--cloud-frac", type=float, nargs=2, default=(0.3, 0.6))
    ap.add_argument("--center", choices=["visible", "smooth"], default="visible",
                    help="块中心值来源。visible=本块可见观测均值（训练时的做法）；"
                         "smooth=整场可见观测的归一化高斯卷积在块上的均值，能用到块外信息")
    ap.add_argument("--smooth-sigma", type=float, default=64.0, help="smooth 模式的卷积尺度（像素）")
    ap.add_argument("--reinject", action="store_true", default=True)
    ap.add_argument("--sigma-max", type=float, default=0.0)
    ap.add_argument("--weights", choices=["model", "ema"], default="model")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()

    dev = torch.device(a.device)
    ck, cfg, mu0, scale = load_ckpt(a.ckpt)
    net, _ = build_model(img_resolution=int(ck.get("patch", a.tile)))
    net.load_state_dict({**net.state_dict(), **(ck[a.weights] if a.weights in ck else ck["model"])},
                        strict=False)
    net = net.to(dev).eval()
    smax = net.sigma_max if a.sigma_max <= 0 else a.sigma_max

    # ---- 整场观测 ----
    i, d = pick_mur_frame(a.date or None)
    n_frames = len(json.load(open(os.path.join(d, "index.json"))))
    sst_mm = np.memmap(os.path.join(d, "sst.dat"), "f4", "r", shape=(n_frames, *grids.SHAPE))
    x_full = np.array(sst_mm[i], dtype="f4")
    ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"]
    E = np.isfinite(x_full) & ocean
    C, jf, cf = full_cloud_mask(E, tuple(a.cloud_frac))
    V = E & ~C
    L = E & C
    print(f"MUR 帧 {i} {json.dumps(json.load(open(os.path.join(d,'index.json')))[i]['time'])}"
          f"；JAXA 云掩码帧 {jf}，覆盖海域 {cf:.0%}")

    H, W = grids.SHAPE
    # 大尺度估计：归一化卷积把可见观测平滑外推到云下，只用于 smooth 模式的块中心值
    if a.center == "smooth":
        from scipy.ndimage import gaussian_filter
        num = gaussian_filter(np.where(V, x_full, 0.0), a.smooth_sigma, mode="nearest")
        den = gaussian_filter(V.astype("f4"), a.smooth_sigma, mode="nearest")
        smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), mu0)
        print(f"中心模式 smooth（σ={a.smooth_sigma} px），块均值偏离可见均值的 RMS "
              f"{np.sqrt(np.mean((smooth[E] - np.where(V, x_full, np.nan)[E]) ** 2)):.3f} °C")
    else:
        smooth = None
    ys, xs = tile_positions(H, a.tile, a.stride), tile_positions(W, a.tile, a.stride)
    print(f"整场 {H}×{W}，分块 {len(ys)}×{len(xs)}={len(ys)*len(xs)}，每块 {a.tile}，stride {a.stride}")

    acc = np.zeros((H, W), "f8")          # 加权和
    wacc = np.zeros((H, W), "f8")         # 权重和
    rec_count = np.zeros((H, W), "f4")    # 每像素参与块数（诊断用）

    tiles = [(y0, x0) for y0 in ys for x0 in xs]
    K = max(1, a.nsamples)
    r = max(4, a.tile // 8)
    done = 0
    for b0 in range(0, len(tiles), a.batch):
        chunk = tiles[b0:b0 + a.batch]
        feats, metas, valid = [], [], []
        for (y0, x0) in chunk:
            sl = (slice(y0, y0 + a.tile), slice(x0, x0 + a.tile))
            xs_t = x_full[sl]
            Vt, Et = V[sl], E[sl]
            if Vt.sum() < 0.05 * Et.sum() or Et.sum() == 0:
                continue
            mu = float(xs_t[Vt].mean()) if a.center == "visible" else float(smooth[sl][Et].mean())
            xn = np.where(E[sl], (xs_t - mu) / scale, 0.0).astype("f4")
            Vf = Vt.astype("f4")[None]
            Ef = Et.astype("f4")[None]
            feats.append(np.concatenate([xn[None] * Vf, Vf, Ef]))
            metas.append((y0, x0, mu))
        if not feats:
            continue
        n = len(feats)
        cond = torch.from_numpy(np.stack(feats)).to(dev)
        data_shape = (1, a.tile, a.tile)          # 扩散状态是单通道 SST，不是条件通道
        init = torch.cat([torch.randn((1,) + data_shape, device=dev,
                                      generator=torch.Generator(device=dev).manual_seed(7000 + 97 * (done + k))) * smax
                          for k in range(K) for _ in range(n)])
        with torch.no_grad():
            rec = heun_sample(net, cond.repeat(K, 1, 1, 1), (n * K,) + data_shape,
                              steps=a.steps, init=init, sigma_max=smax, reinject=a.reinject)
        rec = rec.view(K, n, 1, a.tile, a.tile).mean(0)[:, 0].cpu().numpy()   # (n,H,W) 后验均值
        for j, (y0, x0, mu) in enumerate(metas):
            sl = (slice(y0, y0 + a.tile), slice(x0, x0 + a.tile))
            wy = ramp(a.tile, r, y0 > 0, y0 + a.tile < H)
            wx = ramp(a.tile, r, x0 > 0, x0 + a.tile < W)
            w = np.outer(wy, wx)
            acc[sl] += (rec[j] * scale + mu) * w
            wacc[sl] += w
            rec_count[sl] += 1
        done += n
        print(f"  完成 {done}/{len(tiles)} 块", flush=True)

    recon = np.where(wacc > 0, acc / np.maximum(wacc, 1e-9), np.nan)
    err = np.where(L, np.abs(recon - x_full), np.nan)
    rmse = float(np.sqrt(np.nanmean((recon[L] - x_full[L]) ** 2)))
    bias = float(np.nanmean(recon[L] - x_full[L]))
    print(f"整场云洞区 RMSE {rmse:.3f} °C，平均偏差 {bias:+.3f} °C，"
          f"云洞占海域 {L.sum()/E.sum():.0%}")

    # ---- 出图 ----
    apply_paper_style()
    ext = (float(grids.LON[0]), float(grids.LON[-1]), float(grids.LAT[-1]), float(grids.LAT[0]))
    vmin, vmax = np.percentile(x_full[E], [1, 99])
    emax = max(0.05, float(np.nanpercentile(err, 99)))
    land = ~E
    obs = np.where(V, x_full, np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.2))
    heads = ["(a) Observation", "(b) Truth (MUR)", f"(c) Reconstruction", f"(d) |Error| (gap)"]
    im_sst = None
    for c, (f, cm, v0, v1) in enumerate([
            (compose(obs, E), sst_cmap(), vmin, vmax),
            (compose(x_full, E), sst_cmap(), vmin, vmax),
            (compose(recon, E), sst_cmap(), vmin, vmax),
            (compose(err, E), err_cmap(), 0.0, emax)]):
        ax = axes[c]
        gray_base(ax, land, ext)
        im = draw(ax, f, land, cm, v0, v1, ext)
        style_axes(ax, True, c == 0, ext, np.arange(106, 124, 3), np.arange(16, 30, 2))
        title(ax, heads[c])
        if c == 2:
            im_sst = im
        if c == 3:
            annotate_metric(ax, [f"RMSE {rmse:.2f} °C", f"bias {bias:+.2f} °C"], fontsize=8)
    tname = json.load(open(os.path.join(d, "index.json")))[i]["time"][:10]
    fig.suptitle(f"NSCS full-domain reconstruction — {tname}   (K={K}, tile {a.tile}/stride {a.stride})",
                 y=0.98, fontsize=12, fontweight="bold")
    fig.subplots_adjust(right=0.90, wspace=0.12, left=0.05, top=0.90, bottom=0.08)
    cax = fig.add_axes([0.915, 0.25, 0.010, 0.55])
    fig.colorbar(im_sst, cax=cax, label="SST (°C)")
    outdir = os.path.join(ROOT, "outputs", "reports", "figures")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"full_{a.tag}.png")
    save_fig(fig, out, also_pdf=True)
    np.save(os.path.join(outdir, f"full_{a.tag}_recon.npy"), recon.astype("f4"))
    print("写出", out)


if __name__ == "__main__":
    main()
