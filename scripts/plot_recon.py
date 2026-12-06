"""重建可视化：观测 / 真值 / 单样本 / 后验均值 / |误差|。

单样本图会把云洞里的后验不确定性画成空间不相关的斑点，不能代表模型精度；
--nsamples>1 时同时给出后验均值（多次采样的平均），才是可比较的估计。

采样按 batch 一起跑，比 evaluate.py 的逐样本串行快得多。

用法:
  python scripts/plot_recon.py --ckpt <ckpt_last.pt> --n 3 --nsamples 8 --reinject
输出:
  outputs/reports/figures/recon_<tag>.png（及 .pdf）
"""
import argparse, importlib.util, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from training import grids
from training.plotstyle import (apply_paper_style, sst_cmap, err_cmap, compose, draw,
                                gray_base, style_axes, title, annotate_panel,
                                annotate_metric, save_fig)
from training.cond_edm import build_model, heun_sample
from training.dataset import SSTDataset

VAL_SEED = 20261205


def _load_make_cond():
    spec = importlib.util.spec_from_file_location("tr", os.path.join(ROOT, "train.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.make_cond


def _load_fill():
    """复用 baseline_interp.fill（linear = Delaunay 线性插值），避免第二份实现。"""
    spec = importlib.util.spec_from_file_location(
        "bl", os.path.join(ROOT, "scripts", "baseline_interp.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.fill


def patch_extent(yx, P):
    y0, x0 = int(yx[0]), int(yx[1])
    lon0, lon1 = float(grids.LON[x0]), float(grids.LON[min(x0 + P - 1, len(grids.LON) - 1)])
    lat1, lat0 = float(grids.LAT[y0]), float(grids.LAT[min(y0 + P - 1, len(grids.LAT) - 1)])
    return (lon0, lon1, lat0, lat1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=3, help="可视化样本数")
    ap.add_argument("--nsamples", type=int, default=8, help="每个样本采样次数，>1 时给后验均值")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--reinject", action="store_true", help="G1 观测钉住")
    ap.add_argument("--resample", type=int, default=1, help="G2 每级遍历次数")
    ap.add_argument("--sigma-max", type=float, default=0.0, help="0 = 用 checkpoint 内的值")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", choices=["model", "ema"], default="model",
                    help="评估哪套权重；EMA 半衰期 500 kimg 在等效 batch 16 下 2 万步仍残留 64% 初始化，默认用 model")
    ap.add_argument("--tag", default="recon")
    ap.add_argument("--split", choices=["val", "test", "train", "all"], default="val",
                    help="验证样本取哪一段（按时间 8:1:1）；all = 与历史图可比但训练时见过")
    a = ap.parse_args()

    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    patch = int(ck.get("patch", 256))
    net, _ = build_model(img_resolution=patch, **({"cond_channels": 4} if ck.get("config", {}).get("global_ctx") else {}))
    net.load_state_dict({**net.state_dict(), **(ck[a.weights] if a.weights in ck else ck["model"])}, strict=False)
    net = net.to(dev).eval()
    norm = yaml.safe_load(open(os.path.join(ROOT, "configs/data/norm.yaml")))
    cfg = ck.get("config", {})
    mu, scale = float(norm["mu"]), float(cfg.get("norm_scale") or norm["scale"])
    make_cond = _load_make_cond()

    ds = SSTDataset(cfg.get("stage", ck.get("stage", "mur")), patch=patch, frames=1, length=10 ** 6,
                    seed=VAL_SEED, center=cfg.get("center", "global"), scale=scale, split=a.split,
                    global_ctx=bool(cfg.get("global_ctx", False)),
                    gctx_gy=int((cfg.get("gctx") or [96, 72])[0]),
                    gctx_gx=int((cfg.get("gctx") or [96, 72])[1]))
    items = [{k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[i].items()}
             for i in range(a.n)]

    x = torch.cat([make_cond(b)[0] for b in items]).to(dev)
    cond = torch.cat([make_cond(b)[1] for b in items]).to(dev)
    L = torch.cat([make_cond(b)[2] for b in items]).to(dev)
    E = torch.cat([b["E"].flatten(0, 1).to(dev) for b in items])
    V = torch.cat([b["V"].flatten(0, 1).to(dev) for b in items])

    K = max(1, a.nsamples)
    smax = net.sigma_max if a.sigma_max <= 0 else a.sigma_max
    # 顺序 (k, i)：外循环 k，内循环 i，与 cond.repeat(K,1,1,1) 逐样本对齐
    init = torch.cat([torch.randn((1,) + tuple(x.shape[1:]), device=dev,
                                  generator=torch.Generator(device=dev).manual_seed(1000 + 1000 * k + i)) * smax
                      for k in range(K) for i in range(a.n)])
    if K > 1:
        cond_k = cond.repeat(K, 1, 1, 1)
    else:
        cond_k = cond
    import infer_cache
    key = infer_cache.make_key(ckpt=a.ckpt, step=ck.get("step"), weights=a.weights,
                               split=a.split, stage=cfg.get("stage"), n=a.n, K=K,
                               steps=a.steps, reinject=bool(a.reinject),
                               resample=a.resample, smax=float(smax), patch=patch)
    raw = infer_cache.load("recon", key)
    if raw is not None:
        print(f"命中推理缓存 {key}", flush=True)
    else:
        with torch.no_grad():
            rec = heun_sample(net, cond_k, (a.n * K,) + tuple(x.shape[1:]), steps=a.steps,
                              init=init, sigma_max=smax, reinject=a.reinject,
                              resample=a.resample)
        raw = rec.view(K, a.n, 1, *rec.shape[2:]).cpu().numpy()
        print(f"写出推理缓存 {infer_cache.save('recon', key, raw)}", flush=True)
    mu = np.array([float(b["mu"]) for b in items])[:, None, None]   # 逐样本中心 (n,1,1)
    recs = raw[:, :, 0] * scale + mu   # (K,n,H,W)

    gt = x[:, 0].cpu().numpy() * scale + mu
    rec_one, rec_mean = recs[0], recs.mean(0)
    Ln = L[:, 0].cpu().numpy() > 0.5
    vmin, vmax = np.percentile(gt, [1, 99])

    def _rmse(pred, r):
        m = Ln[r]
        return float(np.sqrt(((pred[r] - gt[r])[m] ** 2).mean())) if m.any() else np.nan

    def _rmse2(pred2d, r):                    # 已经是 2D 的场（插值基线），不要再按样本索引
        m = Ln[r]
        return float(np.sqrt(((pred2d - gt[r])[m] ** 2).mean())) if m.any() else np.nan

    apply_paper_style()
    fill = _load_fill()
    ncol = 6
    fig, axes = plt.subplots(a.n, ncol, figsize=(3.25 * ncol + 1.0, 3.0 * a.n + 0.4))
    axes = np.atleast_2d(axes)
    heads = ["(a) Observation", "(b) Truth", f"(c) Posterior mean (K={K})",
             "(d) Linear interp", "(e) |Error| model", "(f) |Error| interp"]
    lins, errs = [], []                     # 先算全部插值/误差，误差色标全图统一才能共用 colorbar
    for r in range(a.n):
        eo = E[r, 0].cpu().numpy() > 0.5
        vv = V[r, 0].cpu().numpy() > 0.5
        lins.append(fill("linear", gt[r], vv, eo))          # 同一 patch / 同一掩码的非学习基线
        errs.append((np.where(Ln[r], np.abs(rec_mean[r] - gt[r]), np.nan),
                     np.where(Ln[r], np.abs(lins[r] - gt[r]), np.nan)))
    allerr = np.concatenate([e[np.isfinite(e)] for pair in errs for e in pair] or [np.zeros(1)])
    emax = max(0.05, float(np.percentile(allerr, 99)))
    im_sst = im_err = None
    for r in range(a.n):
        ext = patch_extent(items[r]["yx"], patch)
        eo = E[r, 0].cpu().numpy() > 0.5
        vv = V[r, 0].cpu().numpy() > 0.5
        land = ~eo
        lin, (err_m, err_l) = lins[r], errs[r]
        fields = [(compose(gt[r], eo, vv), sst_cmap(), vmin, vmax),
                  (compose(gt[r], eo), sst_cmap(), vmin, vmax),
                  (compose(rec_mean[r], eo), sst_cmap(), vmin, vmax),
                  (compose(lin, eo), sst_cmap(), vmin, vmax),
                  (compose(err_m, eo), err_cmap(), 0.0, emax),
                  (compose(err_l, eo), err_cmap(), 0.0, emax)]

        lon_t = np.linspace(ext[0], ext[1], 4)
        lat_t = np.linspace(ext[2], ext[3], 4)
        for c, (field, cmap, v0, v1) in enumerate(fields):
            ax = axes[r, c]
            gray_base(ax, land, ext)
            im = draw(ax, field, land, cmap, v0, v1, ext)
            style_axes(ax, r == a.n - 1, c == 0, ext, lon_t, lat_t)
            if c == 1:                          # 按列取句柄（sst_cmap() 每次返回新副本，不能用 is 判断）
                im_sst = im
            elif c == 4:
                im_err = im
            if r == 0:
                title(ax, heads[c])
            if c == 2:
                annotate_metric(ax, [f"RMSE {_rmse(rec_mean, r):.2f} °C"],
                                loc="lower right", fontsize=8)
            elif c == 3:
                annotate_metric(ax, [f"RMSE {_rmse2(lin, r):.2f} °C"],
                                loc="lower right", fontsize=8)
        annotate_panel(axes[r, 0], f"{items[r]['t'][:10]}", loc="upper left", fontsize=9)

    fig.subplots_adjust(right=0.90, wspace=0.18, hspace=0.22, left=0.06, top=0.92, bottom=0.06)
    cax = fig.add_axes([0.915, 0.52, 0.014, 0.38])
    fig.colorbar(im_sst, cax=cax).set_label("SST (°C)", fontweight="bold")
    cax2 = fig.add_axes([0.915, 0.08, 0.014, 0.38])
    fig.colorbar(im_err, cax=cax2, extend="max").set_label("|Error| (°C)", fontweight="bold")
    outdir = os.path.join(ROOT, "outputs", "reports", "figures")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"recon_{a.tag}.png")
    save_fig(fig, out, also_pdf=True)
    print("写出", out)


if __name__ == "__main__":
    main()
