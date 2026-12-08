"""评估与频率诊断（Step 4）。固定验证样本 + 指标 + 低/中/高频分解。

指标口径照 `/data1/user/lz/SST_Data_Imputation/Data_Imputation/inference/evaluate.py::calculate_metrics`：
只在 L（被遮挡、有真值）区计算，统一转 °C，输出 mae / rmse / vrmse / max_error / gt_std / num_pixels。
频率诊断按 AGENTS.md Step 4 的要求：按 σ 分层，统计径向 PSD、小波 LH/HL/HH 子带能量、
梯度幅值与方向误差。**没有这个脚本的数字就不能下任何关于频率的结论。**

用法:
  python scripts/evaluate.py --ckpt outputs/experiments/XXX/ckpt_last.pt --mode denoise --n 8
  python scripts/evaluate.py --ckpt outputs/experiments/XXX/ckpt_last.pt --mode sample  --n 8 --steps 32
  python scripts/evaluate.py --ckpt ... --mode denoise --n 8 --device cpu   # 不占 GPU

两个 mode：
  denoise  固定 σ 网格，量化 D(x+σn) 在不同噪声等级下的恢复能力（分层诊断的核心）
  sample   Heun 端到端采样，给出真实重建质量（无 σ 分层，附 PSD/子带）

注意：验证样本由 (VAL_SEED, 下标) 完全确定，跨次运行、跨 checkpoint 可比。
"""
import argparse, importlib.util, json, os, sys

import numpy as np
import pywt
import torch
import yaml
import scipy.ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.cond_edm import build_model, heun_sample
from training.dataset import SSTDataset, load_norm

# vendor/edm 被 cond_edm 插进 sys.path 后，`import train` 会命中 vendor/edm/train.py，
# 所以按路径加载本项目入口，只借它的 make_cond。
def _load_make_cond():
    sp = importlib.util.spec_from_file_location("proj_train", os.path.join(ROOT, "train.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.make_cond


VAL_SEED = 20261205          # 固定验证集种子，改了所有历史数字就不可比
SIGMAS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def _load_baselines():
    """复用 scripts/baseline_interp.py 的 fill / fill_temporal，避免维护第二份基线实现。"""
    sp = importlib.util.spec_from_file_location(
        "proj_baseline", os.path.join(ROOT, "scripts", "baseline_interp.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.fill, m.fill_temporal


# --------------------------------------------------------------------------- 指标
def calculate_metrics(pred_c, gt_c, mask):
    """口径照参考项目：只在 mask 内、输入已是 °C。mask 为布尔。"""
    valid = mask & np.isfinite(pred_c) & np.isfinite(gt_c)
    if not valid.any():
        return dict(mae=np.nan, rmse=np.nan, vrmse=np.nan, max_error=np.nan,
                    gt_std=np.nan, num_pixels=0)
    p, g = pred_c[valid], gt_c[valid]
    mae = float(np.abs(p - g).mean())
    rmse = float(np.sqrt(((p - g) ** 2).mean()))
    gt_std = float(np.std(g))
    return dict(mae=mae, rmse=rmse,
                vrmse=(rmse / gt_std) if gt_std > 0 else np.nan,
                max_error=float(np.abs(p - g).max()),
                gt_std=gt_std, num_pixels=int(valid.sum()))


def radial_psd(field, mask, nbins=24):
    """二维功率谱按径向波数分箱（只取 mask 内均值去直流），返回 (k, psd) 归一化到总方差。"""
    f = np.where(mask, field - field[mask].mean(), 0.0) if mask.any() else field
    P = np.abs(np.fft.fft2(f)) ** 2 / f.size
    P = np.fft.fftshift(P)
    h, w = f.shape
    ky = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2)
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.clip(np.digitize(k.ravel(), edges) - 1, 0, nbins - 1)
    pk, pk_sum = P.ravel(), np.bincount(idx, weights=P.ravel(), minlength=nbins)
    cnt = np.bincount(idx, minlength=nbins)
    psd = np.where(cnt > 0, pk_sum / np.maximum(cnt, 1), 0.0)
    return 0.5 * (edges[:-1] + edges[1:]), psd


def wavelet_bands(field, mask, wavelet="db2"):
    """一层 2D 小波分解，返回 LH/HL/HH 子带能量。

    pywt 返回 (cA, (cH, cV, cD))；跨行/跨列高通对应图像处理记号的 LH/HL，对角为 HH。
    子带能量对命名不敏感（三种排列只是两两交换），结论只看相对大小。
    field 已按 mask 外置零，预测与真值用同一掩码，边界伪影在一阶上相互抵消。
    """
    cA, (cH, cV, cD) = pywt.dwt2(np.where(mask, field, 0.0), wavelet)
    return {name: float((c ** 2).mean()) for name, c in (("LH", cH), ("HL", cV), ("HH", cD))}


def gradient_stats(pred, gt, mask):
    """梯度幅值误差与方向误差（度）。

    方向误差取 [0°,180°) 的有向差：梯度方向相差 180° 视为同一条锋面，不该算错。
    """
    def grad(f):
        gy, gx = np.gradient(np.where(mask, f, 0.0))
        return np.hypot(gx, gy), np.arctan2(gy, gx)

    mag_p, ang_p = grad(pred)
    mag_g, ang_g = grad(gt)
    sel = mask
    if not sel.any():
        return dict(mag_abs_err=np.nan, mag_rel_err=np.nan, ang_err_deg=np.nan)
    d_ang = np.abs(ang_p - ang_g)
    d_ang = np.minimum(d_ang, np.pi - d_ang)              # 折叠到 [0, π/2]
    gmag = mag_g[sel]
    return dict(mag_abs_err=float(np.abs(mag_p - mag_g)[sel].mean()),
                mag_rel_err=float((np.abs(mag_p - mag_g)[sel].mean()
                                   / max(float(gmag.mean()), 1e-12))),
                ang_err_deg=float(np.degrees(d_ang[sel]).mean()))


def band_energy(field, mask):
    """低/中/高频能量占比（径向波数三段），只在 mask 内。"""
    k, psd = radial_psd(field, mask)
    tot = psd.sum()
    if tot <= 0:
        return dict(lo=np.nan, mid=np.nan, hi=np.nan)
    lo, mid = k < 0.08, (k >= 0.08) & (k < 0.2)
    return dict(lo=float(psd[lo].sum() / tot), mid=float(psd[mid].sum() / tot),
                hi=float(psd[~(lo | mid)].sum() / tot))


# --------------------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["denoise", "sample"], default="denoise")
    ap.add_argument("--n", type=int, default=8, help="固定验证样本数")
    ap.add_argument("--steps", type=int, default=32, help="sample 模式的 Heun 步数")
    ap.add_argument("--sigma-max", type=float, default=0.0, help="0 = 用 checkpoint 内的值")
    ap.add_argument("--sigma-min", type=float, default=0.0, help="0 = 用 checkpoint 内的值")
    ap.add_argument("--reinject", action="store_true", help="G1：每步把观测区钉回 y+σε")
    ap.add_argument("--resample", type=int, default=1, help="G2：每个噪声级遍历次数（需 --reinject）")
    ap.add_argument("--patch", type=int, default=0, help="0 = 用 checkpoint 里的 patch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", choices=["model", "ema"], default="model",
                    help="评估哪套权重；EMA 半衰期 500 kimg 在等效 batch 16 下 2 万步仍残留 64%% 初始化，默认用 model")
    ap.add_argument("--tag", default="")
    ap.add_argument("--split", choices=["val", "test", "train", "all"], default="val",
                    help="验证集取哪一段（按时间 8:1:1）。默认 val；all = 不切分，"
                         "与 2026-12-06 之前的历史数字可比，但那些日期训练时见过")
    ap.add_argument("--frames", type=int, default=1,
                    help="多帧窗口评估（Stage 2）；指标只算中间帧 t=T//2")
    ap.add_argument("--stage", default="",
                    help="覆盖 checkpoint 里的数据源（跨域评估，如 MUR 模型在 LLC 上）")
    ap.add_argument("--baseline", nargs="+", choices=["none", "temporal", "linear"], default=["none"],
                    help="在同一批 patch/掩码上附带算非学习基线，可多选（temporal 需 T>1），做配对比较")
    ap.add_argument("--ratio", type=float, nargs=2, default=None,
                    help="云洞缺失率区间；默认取 ckpt config 的 ratio（旧 ckpt 无此字段则 0.1 0.8）")
    ap.add_argument("--min-hole", type=int, default=0,
                    help="只统计面积 >= N 像素的云洞连通域（大面积缺失）；0 = 全部")
    ap.add_argument("--k", type=int, default=1,
                    help="每个样本采 K 次取后验均值；K>1 才是确定性插值的公平对手")
    ap.add_argument("--kbatch", type=int, default=0,
                    help="K 次采样一次并行几路（0 = 全部 K 路）；显存不够时调小，结果不变")
    a = ap.parse_args()

    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    patch = a.patch or int(cfg.get("patch", 256))
    stage = a.stage or cfg.get("stage", "mur")

    fusion = bool(cfg.get("fusion", False))
    residual = bool(cfg.get("residual", False))
    over = {"cond_channels": 4} if cfg.get("global_ctx") else {}
    if fusion:
        over = {"cond_channels": 2 * int(cfg["frames"]) + 2}
    if (cfg.get("model") or {}).get("sigma_data") is not None:
        over["sigma_data"] = float(cfg["model"]["sigma_data"])
    net, _ = build_model(img_resolution=patch, **over)
    if fusion:
        from training.cond_edm import attach_coarse
        attach_coarse(net, frames=int(cfg["frames"]), share_features=cfg.get("share_features",False))
    # 按 config 挂上训练时的附加模块；之前评估多帧 ckpt 时没挂 adapter，strict=False 会把
    # adapter 权重静默丢掉、只评空间骨干。现在挂完后严格核对键集合。
    if cfg.get("temporal"):
        from training.temporal import attach_temporal
        attach_temporal(net, levels=tuple(cfg.get("temporal_levels") or ["32x32"]),
                        causal=bool(cfg.get("temporal_causal", False)), verbose=False)
    if cfg.get("global_branch"):
        from training.global_attn import attach_global
        attach_global(net, blocks=tuple(cfg.get("gattn_blocks") or ["dec.32x32_in0"]), verbose=False)
    sd = ck[a.weights] if a.weights in ck else ck["model"]
    miss = net.load_state_dict(sd, strict=False)
    if miss.unexpected_keys or miss.missing_keys:
        raise SystemExit(f"权重与网络结构不符：missing {miss.missing_keys[:5]}… "
                         f"unexpected {miss.unexpected_keys[:5]}…")
    net = net.to(dev).eval()
    scale = cfg.get("norm_scale") or load_norm()[1]   # B1 起逐样本中心化需配套的 patch 内 std
    print(f"载入 {a.ckpt} @ step {ck.get('step')}，stage {stage}，patch {patch}，"
          f"{sum(p.numel() for p in net.parameters())/1e6:.1f}M", flush=True)

    center = cfg.get("center", "global")             # 旧 ckpt 无此字段 = 全局中心
    target = cfg.get("target", "all")
    gbr = bool(cfg.get("global_branch", False))
    ratio = tuple(a.ratio) if a.ratio else tuple(cfg.get("ratio") or (0.1, 0.8))
    ds = SSTDataset(stage, patch=patch, frames=a.frames, length=10 ** 6, seed=VAL_SEED,
                    center=center, scale=scale, split=a.split, ratio=ratio,
                    global_ctx=bool(cfg.get("global_ctx", False)),
                    gctx_gy=int((cfg.get("gctx") or [96, 72])[0]),
                    gctx_gx=int((cfg.get("gctx") or [96, 72])[1]),
                    target=target, min_vis=bool(cfg.get("min_vis", True)),
                    global_in=gbr or fusion, fusion=fusion)
    print(f"target {target}；缺失率 {ratio}；全局分支 {gbr}", flush=True)
    print(f"归一化中心 {center}；数据划分 {a.split}；T={a.frames}"
          + (f"（{ds.split_range[0][:10]} → {ds.split_range[1][:10]}，{len(ds.starts)} 个起点）"
             if a.split != "all" else "（不切分，历史可比但训练时见过）"), flush=True)
    make_cond = _load_make_cond()
    fill, fill_temporal = _load_baselines()
    t0 = a.frames - 1 if target == "last" else a.frames // 2   # last：只评被重建的最后一帧
    rows = []

    ids_path = os.environ.get("SST_EVAL_IDS")
    sample_ids = json.load(open(ids_path)) if ids_path else list(range(a.n))
    a.n = len(sample_ids)
    for i in sample_ids:
        batch = {k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        x, cond, L = (t.to(dev) for t in make_cond(batch))
        gkw = {} if not (gbr or fusion) else dict(Gx=batch["Gx"].to(dev), pos=batch["pos"].to(dev))
        tn = 0 if fusion else t0                  # 网络张量里目标帧的下标（融合时只有 1 帧）
        fr = 1 if fusion else a.frames            # 网络的 frames 参数
        mask_np = L[tn, 0].cpu().numpy() > 0.5
        if a.min_hole > 0:                            # 只留大面积缺失（结构最难、插值最吃亏）
            lab, nl = ndi.label(mask_np)
            if nl:
                sizes = np.bincount(lab.ravel())
                keep = np.isin(lab, np.where(sizes >= a.min_hole)[0][1:])
                mask_np = mask_np & keep
        Vt, Et = batch["V"][0, t0, 0].numpy() > 0.5, batch["E"][0, t0, 0].numpy() > 0.5
        vis_frac = float(Vt.sum() / max(Et.sum(), 1))  # 目标帧 patch 内可见率（用于分档）
        mu = float(batch["mu"])                       # 逐样本中心（global 时即全局常数）
        gt_c = x[tn, 0].cpu().numpy() * scale + mu

        preds = {}
        base = None
        if residual:                       # 残差参数化：网络状态是 r = x - c，重建值 x = c + r
            from training.cond_edm import residual_base
            with torch.no_grad():
                base = residual_base(net, gkw["Gx"], gkw["pos"], patch)
        if a.mode == "denoise":
            g = torch.Generator(device=dev).manual_seed(1000 + i)
            noise = torch.randn(x.shape, generator=g, device=dev)
            for s in SIGMAS:                       # 同一个噪声方向，只改幅度 → 可分层对比
                sig = torch.full((x.shape[0],), s, device=dev)
                with torch.no_grad():
                    preds[s] = net(x + s * noise, sig, cond, frames=fr, **gkw)
        else:
            with torch.no_grad():
                kw = {}
                if a.sigma_max: kw["sigma_max"] = a.sigma_max
                if a.sigma_min: kw["sigma_min"] = a.sigma_min
                K = max(1, a.k)
                acc = 0
                kb = max(1, min(a.kbatch or K, K))       # K 路并行：每路独立种子，与串行逐位等价
                for k0 in range(0, K, kb):
                    ks = list(range(k0, min(K, k0 + kb)))
                    gk = {} if not (gbr or fusion) else dict(Gx=gkw["Gx"].repeat(len(ks), 1, 1, 1, 1),
                                                 pos=gkw["pos"].repeat(len(ks), 1))
                    o = heun_sample(net, cond.repeat(len(ks), 1, 1, 1),
                                    (len(ks) * x.shape[0], *x.shape[1:]), steps=a.steps,
                                    seed=[1000 + i * 97 + kk for kk in ks],
                                    reinject=a.reinject, resample=a.resample,
                                    frames=fr, **gk, **kw,
                                    **({"obs_ch": (a.frames - 1, 2 * a.frames - 1)} if fusion else {}),
                                    **({"reinject_base": base.repeat(len(ks), 1, 1, 1)}
                                       if residual else {}))
                    acc = acc + o.view(len(ks), *x.shape).sum(0)
                preds["sample"] = acc / K

        if residual:                       # 残差参数化：网络输出 r，重建值 x = c + r
            preds = {k: v + base for k, v in preds.items()}

        if fusion:
            from training.global_branch import sample_to_patch
            with torch.no_grad():
                preds['coarse_only'] = sample_to_patch(net.coarse_net(gkw['Gx']), gkw['pos'].float(), patch)
        for bname in a.baseline:
            if bname == "none" or (bname == "temporal" and a.frames == 1):
                continue
            # 配对基线：完全相同的 patch / 掩码 / 中心值，只是不用网络
            # 一律从数据集原始的逐帧张量取（融合模式下 cond 的通道排布不同）
            yT = batch["x"][0, :, 0].numpy() * scale + mu
            VT = batch["V"][0, :, 0].numpy() > 0.5
            ET = batch["E"][0, :, 0].numpy() > 0.5
            yT = np.where(VT, yT, 0.0)                  # 显式屏蔽，杜绝真值泄漏
            if bname == "temporal":
                # target=last 时 t0 是最后一帧，窗口里只有过去帧——天然因果
                pb = fill_temporal(yT, VT, t0, ET[t0], base="linear", fallback=mu)
            else:
                pb = fill("linear", yT[t0], VT[t0], ET[t0], fallback=mu)
            preds[f"baseline_{bname}"] = np.repeat(
                ((pb - mu) / scale)[None, None], fr, axis=0)   # 存归一化单位，与网络输出一致

        for key, p in preds.items():
            pv = p[tn, 0]
            pc = (pv.cpu().numpy() if torch.is_tensor(pv) else np.asarray(pv)) * scale + mu
            m = calculate_metrics(pc, gt_c, mask_np)
            fq = dict(band_energy(pc, mask_np))
            fq.update(wavelet_bands(pc, mask_np))
            fq.update({f"gt_{k}": v for k, v in {**band_energy(gt_c, mask_np),
                                                 **wavelet_bands(gt_c, mask_np)}.items()})
            fq.update(gradient_stats(pc, gt_c, mask_np))
            rows.append(dict(sample=i, key=key, vis=vis_frac, empty12=bool(batch["V"].sum()==0), **m, **fq))

    outdir = os.path.join(ROOT, "outputs", "reports", "eval")
    os.makedirs(outdir, exist_ok=True)
    tag = a.tag or f"{stage}_{a.mode}"
    json.dump(rows, open(os.path.join(outdir, f"{tag}.json"), "w"), ensure_ascii=False, indent=1)
    md = [f"# 评估 / {stage} / {a.mode}", "",
          f"- checkpoint：`{os.path.basename(a.ckpt)}` @ step {ck.get('step')}",
          f"- 固定验证样本 {a.n} 个（seed {VAL_SEED}，与历史结果可比）",
          f"- 指标只在 L（被遮挡且有真值）区、单位 °C", ""]
    if a.mode == "denoise":
        md += ["## 按 σ 分层", "", "| σ | RMSE | MAE | VRMSE | 梯度相对误差 | 方向误差(°) | 高频占比 | HH 子带 |",
               "|---|---|---|---|---|---|---|---|"]
        for j, s in enumerate(SIGMAS):
            sel = [r for r in rows if r["key"] == s]
            if not sel: continue
            f = lambda k: float(np.nanmean([r[k] for r in sel]))
            md.append(f"| {s:g} | {f('rmse'):.3f} | {f('mae'):.3f} | {f('vrmse'):.3f} | "
                      f"{f('mag_rel_err'):.3f} | {f('ang_err_deg'):.2f} | "
                      f"{f('hi'):.3f} | {f('HH'):.4f} |")
    else:
        md += ["## 端到端采样", "",
               "| 方法 | 像素数 | RMSE | MAE | VRMSE | 梯度相对误差 | 方向误差(°) | 高频占比 | 真值高频 | HH 子带 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        keys = sorted({r["key"] for r in rows}, key=lambda k: (str(k) != "sample", str(k)))
        for k in keys:
            sel = [r for r in rows if r["key"] == k]
            f = lambda n: float(np.nanmean([r[n] for r in sel]))
            name = "模型" if k == "sample" else f"基线 {k}"
            md.append(f"| {name} | {f('num_pixels'):.0f} | {f('rmse'):.3f} | {f('mae'):.3f} | "
                      f"{f('vrmse'):.3f} | {f('mag_rel_err'):.3f} | {f('ang_err_deg'):.2f} | "
                      f"{f('hi'):.3f} | {f('gt_hi'):.3f} | {f('HH'):.4f} |")
    if a.mode == "sample":
        bins = [(0.0, 0.0, "=0"), (0.0, 0.1, "(0,10%]"), (0.1, 0.5, "(10,50%]"), (0.5, 1.01, ">50%")]
        keys = sorted({r["key"] for r in rows}, key=lambda k: (str(k) != "sample", str(k)))
        md += ["", "## 按目标帧 patch 可见率分档（RMSE °C，括号内为样本数）", "",
               "| 方法 | " + " | ".join(b[2] for b in bins) + " |",
               "|---|" + "---|" * len(bins)]
        for k in keys:
            cells = []
            for lo, hi, _ in bins:
                sel = [r for r in rows if r["key"] == k and
                       ((r["vis"] == 0) if hi == 0 else (lo < r["vis"] <= hi))]
                v = [r["rmse"] for r in sel if r["rmse"] == r["rmse"]]
                cells.append(f"{np.mean(v):.3f} ({len(v)})" if v else "–")
            md.append(f"| {'模型' if k == 'sample' else k} | " + " | ".join(cells) + " |")
    path = os.path.join(outdir, f"{tag}.md")
    open(path, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n写出 {path}")


if __name__ == "__main__":
    main()
    if sys.argv[-1] == "feature_pm12":
        import runpy
        runpy.run_path(os.path.join(os.environ["R"], "summarize.py"))
