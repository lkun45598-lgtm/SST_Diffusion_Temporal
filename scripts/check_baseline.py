"""Step 3 Check：条件 EDM Baseline 的形状、预条件语义、梯度、损失、采样、小样本过拟合。

用法:
  python scripts/check_baseline.py                 # CPU 小模型，快
  python scripts/check_baseline.py --device cuda --overfit 400   # 需要 GPU（先 nvidia-smi）
输出 outputs/reports/baseline_check.md
"""
import argparse, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.cond_edm import build_model, edm_loss, heun_sample
from training.dataset import SSTDataset

OUT = os.path.join(ROOT, "outputs", "reports", "baseline_check.md")
lines, fails = ["# 条件 EDM Baseline Check（check_baseline.py）", ""], []


def ck(name, cond, info=""):
    lines.append(f"- [{'OK' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        fails.append(name)


def batch(src="mur", n=4, patch=64, device="cpu"):
    ds = SSTDataset(src, patch=patch, frames=1, length=n, seed=3)
    rows = [ds[k] for k in range(n)]
    cat = lambda k: torch.stack([r[k] for r in rows]).to(device)   # (B,T,1,H,W)
    x, V, E, L = cat("x")[:, 0], cat("V")[:, 0], cat("E")[:, 0], cat("L")[:, 0]
    cond = torch.cat([x * V, V, E], dim=1)
    return x, cond, L


def overfit(net, x, cond, L, steps, lr, device):
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    for i in range(steps):
        loss, _ = edm_loss(net, x, cond, L)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i == 0 or (i + 1) % max(steps // 10, 1) == 0:
            hist.append((i + 1, float(loss)))
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--patch", type=int, default=64)
    ap.add_argument("--overfit", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--src", default="mur")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)

    tiny = dict(model_channels=32, channel_mult=[1, 2], num_blocks=1,
                attn_resolutions=[], dropout=0.0)
    net, cfg = build_model(img_resolution=a.patch, **tiny)
    net = net.to(dev).eval()
    n_par = sum(p.numel() for p in net.parameters())
    lines.append(f"小模型（Check 用）: model_channels=32, channel_mult=[1,2]，参数量 {n_par/1e6:.2f} M，设备 {a.device}")
    lines.append("")

    # 1. 形状
    x, cond, L = batch(a.src, n=4, patch=a.patch, device=a.device)
    with torch.no_grad():
        d = net(x, torch.full((x.shape[0],), 1.0, device=dev), cond)
    ck("前向形状", d.shape == x.shape, f"{tuple(d.shape)}，条件 {tuple(cond.shape)}")
    ck("输出有限", bool(torch.isfinite(d).all()))

    # 2. 预条件语义：σ→0 时 D≈x（c_skip→1），且与条件无关
    with torch.no_grad():
        s0 = net(x, torch.full((x.shape[0],), 1e-4, device=dev), cond)
        s0b = net(x, torch.full((x.shape[0],), 1e-4, device=dev), torch.zeros_like(cond))
    e0 = float((s0 - x).abs().max())
    e0b = float((s0 - s0b).abs().max())
    ck("σ→0 时 D→x（c_skip→1）", e0 < 1e-2, f"max|x−D|={e0:.2e}")
    ck("σ→0 时条件影响≈0（条件不进 c_skip）", e0b < 1e-2, f"max|D_cond−D_0|={e0b:.2e}")

    # 3. σ→∞ 时 c_skip→0、c_out→σd/σ，输出不含 x 的加法项
    with torch.no_grad():
        sB = net(x, torch.full((x.shape[0],), 500.0, device=dev), cond)
        sB2 = net(x + 3.0, torch.full((x.shape[0],), 500.0, device=dev), cond)
    ratio = float((sB2 - sB).abs().max() / 3.0)
    ck("σ≫σd 时对 x 的线性响应≈0", ratio < 0.05, f"ΔD/Δx={ratio:.3f}（应 <0.05）")

    # 4. 梯度
    net.train()
    loss, sig = edm_loss(net, x, cond, L)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    gfin = all(bool(torch.isfinite(g).all()) for g in grads)
    gnorm = float(torch.sqrt(sum((g ** 2).sum() for g in grads)))
    ck("损失有限且梯度有限", bool(torch.isfinite(loss)) and gfin,
       f"loss={float(loss):.4f}，σ 均值={float(sig.mean()):.2f}，梯度范数={gnorm:.3e}")

    # 5. 计损只在 region 内：全 0 region 时损失为 0
    net.eval()
    with torch.no_grad():
        l0, _ = edm_loss(net, x, cond, torch.zeros_like(L))
    ck("region 全 0 时损失为 0（计损受掩码控制）", float(l0) == 0.0, f"loss={float(l0):.3e}")

    # 6. Heun 采样
    t0 = time.time()
    with torch.no_grad():
        fake = net.sigma_max * torch.randn_like(x)
        samp = heun_sample(net, cond, x.shape, steps=8, sigma_min=net.sigma_min,
                           sigma_max=net.sigma_max, seed=1, init=fake)
    ck("Heun 采样形状/有限", samp.shape == x.shape and bool(torch.isfinite(samp).all()),
       f"8 步 {time.time()-t0:.1f}s，范围 [{float(samp.min()):.2f}, {float(samp.max()):.2f}]")

    # 7. 小样本过拟合
    lines.append("")
    lines.append(f"### 小样本过拟合（{a.overfit} 步，lr={a.lr}，batch={x.shape[0]}）")
    hist = overfit(net, x, cond, L, a.overfit, a.lr, dev)
    for i, v in hist:
        lines.append(f"- step {i}: loss {v:.5f}")
    # 每步随机抽 σ，单点 loss 方差大；末端取最后 3 个记录点的均值，避免短跑假报 FAIL
    tail = float(np.mean([v for _, v in hist[-3:]]))
    drop = hist[0][1] / max(tail, 1e-12)
    ck("过拟合损失显著下降", tail < 0.2 * hist[0][1],
       f"{hist[0][1]:.4f} → {tail:.4f}（末 3 点均值，降 {drop:.1f}×）")

    lines.append("")
    lines.append(f"**结论：{'通过' if not fails else '失败 ' + str(fails)}**")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt)
    sys.exit(1 if fails else 0)
