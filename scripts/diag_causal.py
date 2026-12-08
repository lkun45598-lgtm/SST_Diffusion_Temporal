"""E1 因果诊断：12 帧时序到底提供了什么信息？

同一 checkpoint、同一批 case、同一组采样种子，只改**输入帧的组织方式**，做配对比较：

  full     原样喂 12 帧（基准）
  last     只喂第 12 帧：前 11 帧的观测通道与全局低分辨率通道全部置零
  reverse  前 11 帧倒序（保留全部覆盖信息，只破坏时间方向）
  shuffled 前 11 帧随机置换（固定种子，同一置换用于所有 case）

判读：
  full ≈ last           → 12 帧只贡献"额外覆盖"，时序演变没被用上
  full > last           → 用到了过去帧的信息
  full > reverse ≈ full → 时间方向被用到（因果性有内容）
  shuffled 掉得比 reverse 多 → 帧间物理连续性是关键，而非单纯多几张图

用法:
  python scripts/diag_causal.py --ckpt <ckpt_last.pt> --n 16 --k 4 --steps 32 --reinject
输出:
  outputs/reports/<YYYYMMDD>_e1_causal/{per_case.json,summary.json}
"""
import argparse, importlib.util, json, os, sys
from datetime import datetime

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.cond_edm import attach_coarse, build_model, heun_sample, residual_base
from training.dataset import SSTDataset

VARIANTS = ["full", "last", "reverse", "shuffled"]


def _load_make_cond():
    sp = importlib.util.spec_from_file_location("proj_train", os.path.join(ROOT, "train.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.make_cond


def _load_metrics():
    """复用 evaluate.py 的指标实现，避免第二份口径。"""
    sp = importlib.util.spec_from_file_location("ev", os.path.join(ROOT, "scripts", "evaluate.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.calculate_metrics


def ablate(batch, variant, T, perm):
    """原样修改 batch 的融合输入 C (1,1,2T+1,P,P) 与 Gx (1,T,3,gy,gx)。

    只动条件，不动标签与 L/E：真值、计损区、可见掩码在所有变体里逐位相同。
    """
    if variant == "full":
        return batch
    C = batch["C"][0, 0]                           # (2T+1,P,P)：dataset 自带一维 + 外层包的 batch 维
    Gx = batch["Gx"][0]                            # (T,3,gy,gx)
    keep = T - 1                                   # 目标帧在最后一帧，始终保留
    if variant == "last":
        C[:keep] = 0                               # 过去帧观测
        C[T:T + keep] = 0                          # 过去帧可见掩码
        Gx[:keep] = 0                              # 全局分支的过去帧输入
    else:
        idx = np.arange(keep - 1, -1, -1) if variant == "reverse" else perm
        C[:keep] = C[:keep][idx]
        C[T:T + keep] = C[T:T + keep][idx]
        Gx[:keep] = Gx[:keep][idx]
    return batch


def main(a):
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    patch = int(ck.get("patch", 256))
    frames = int(cfg.get("frames", 12))
    assert cfg.get("fusion") and frames > 1, "本诊断只适用于多帧融合 checkpoint"
    net, _ = build_model(img_resolution=patch, cond_channels=2 * frames + 2,
                         sigma_data=cfg["model"]["sigma_data"])
    attach_coarse(net, frames=frames, share_features=cfg.get("share_features", False))
    net.load_state_dict(ck["model"], strict=True)
    net = net.to(dev).eval()
    residual = bool(cfg.get("residual", False))
    norm = yaml.safe_load(open(os.path.join(ROOT, "configs/data/norm.yaml")))
    scale = float(cfg.get("norm_scale") or norm["scale"])   # ckpt 里可能是 None，必须回落到 norm.yaml
    make_cond, calculate_metrics = _load_make_cond(), _load_metrics()

    ds = SSTDataset("llc", patch=patch, frames=frames, length=10 ** 6, seed=20261205,
                    center=cfg.get("center", "global"), scale=scale, split=a.split,
                    target=cfg.get("target", "last"), min_vis=bool(cfg.get("min_vis", True)),
                    ratio=tuple(cfg.get("ratio") or (0.1, 0.8)),
                    global_in=True, fusion=True)
    ids = list(range(a.n))
    if a.ids:
        ids = json.load(open(a.ids))[:a.n]
    perm = np.random.default_rng(0).permutation(frames - 1)      # 固定置换，全部 case 一致

    rows = []
    for i in ids:
        raw = {k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        res = {}
        for variant in VARIANTS:
            batch = ablate({k: (v.clone() if torch.is_tensor(v) else v) for k, v in raw.items()},
                           variant, frames, perm)
            x = make_cond(batch)[0]
            cond = make_cond(batch)[1].to(dev)
            L = make_cond(batch)[2]
            mask = L[0, 0].cpu().numpy() > 0.5
            mu = float(batch["mu"])
            gt = x[0, 0].cpu().numpy() * scale + mu
            gkw = dict(Gx=batch["Gx"].to(dev), pos=batch["pos"].to(dev))
            base = None
            if residual:
                with torch.no_grad():
                    base = residual_base(net, gkw["Gx"], gkw["pos"], patch)
            with torch.no_grad():
                acc = 0
                for k0 in range(0, a.k, a.kbatch):            # K 路分批并行
                    ks = list(range(k0, min(a.k, k0 + a.kbatch)))
                    o = heun_sample(net, cond.repeat(len(ks), 1, 1, 1),
                                    (len(ks), 1, patch, patch), steps=a.steps,
                                    seed=[1000 + i * 97 + kk for kk in ks],
                                    reinject=a.reinject, frames=1,
                                    Gx=gkw["Gx"].repeat(len(ks), 1, 1, 1, 1),
                                    pos=gkw["pos"].repeat(len(ks), 1),
                                    obs_ch=(frames - 1, 2 * frames - 1),
                                    **({"reinject_base": base.repeat(len(ks), 1, 1, 1)}
                                       if residual else {}))
                    acc = acc + o.sum(0)
                pred = (acc / a.k)[0].cpu().numpy() * scale + mu
                if residual:
                    pred = pred + base[0, 0].cpu().numpy() * scale
            m = calculate_metrics(pred, gt, mask)
            res[variant] = dict(rmse=m["rmse"], mae=m["mae"])
        Vt, Et = raw["V"][0, -1, 0].numpy() > 0.5, raw["E"][0, -1, 0].numpy() > 0.5
        rows.append(dict(sample=int(i), t=str(raw["t"])[:10],
                         vis=float((Vt & Et).sum() / max(int(Et.sum()), 1)),
                         npx=int(mask.sum()), **{f"{v}_{kk}": r[kk] for v, r in res.items()
                                                 for kk in ("rmse", "mae")}))
        print(f"[{i}] vis {rows[-1]['vis']:.0%}  " +
              "  ".join(f"{v} {res[v]['rmse']:.3f}" for v in VARIANTS), flush=True)

    out = os.path.join(ROOT, "outputs", "reports",
                       datetime.now().strftime("%Y%m%d") + "_e1_causal")
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(os.path.join(out, "per_case.json"), "w"), indent=2)
    summary = {v: dict(rmse_mean=float(np.mean([r[f"{v}_rmse"] for r in rows])),
                       mae_mean=float(np.mean([r[f"{v}_mae"] for r in rows])),
                       rmse_median=float(np.median([r[f"{v}_rmse"] for r in rows])))
               for v in VARIANTS}
    json.dump(dict(ckpt=a.ckpt, step=ck.get("step"), n=len(ids), k=a.k, steps=a.steps,
                   reinject=bool(a.reinject), split=a.split, perm=perm.tolist(),
                   summary=summary),
              open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("\n== 均值 RMSE ==")
    for v in VARIANTS:
        print(f"{v:9s} {summary[v]['rmse_mean']:.4f}  (中位数 {summary[v]['rmse_median']:.4f})")
    print("报告目录", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default=os.path.join(ROOT, "outputs/reports/20261207_b1_joint/ids16.json"))
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--kbatch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--reinject", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args())
