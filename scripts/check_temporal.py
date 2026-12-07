"""Step 6 Check：Temporal Adapter。

  1. 初始化恒等：加 adapter 前后，同一权重、同一输入、T>1 的输出逐位一致（零初始化）；
  2. T=1 恒等：单帧样本不受 adapter 影响；
  3. ON 维度正确：T=11 输出形状 (B·T,1,H,W)，有限；
  4. 时间维真的起作用：扰动一帧输入，adapter 输出的其它帧在输出投影非零后会变；
     而空间骨干本身逐帧独立，不加 adapter 时其它帧不变；
  5. 梯度：新增参数有梯度，零初始化的输出层第一步就有非零梯度；
  6. 一步训练后初始 Stage 1 权重 + adapter 的损失有限，参数在更新。
  7. 因果版（causal=True）：初始化同样恒等；扰动第 k 帧只影响 ≥k 的帧，<k 的帧逐位不变；
     双向版（对照）扰动第 k 帧会影响 k-1 帧；
  8. 网络里不存在的层级直接报错（不再静默忽略）。
CPU 小模型即可，不占 GPU。输出 outputs/reports/temporal_check.md
"""
import copy, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.cond_edm import build_model, edm_loss
from training.temporal import attach_temporal, TemporalAdapter

OUT = os.path.join(ROOT, "outputs", "reports", "temporal_check.md")
lines, fails = ["# Temporal Adapter Check（check_temporal.py）", ""], []


def ck(name, cond, info=""):
    lines.append(f"- [{'OK' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        fails.append(name)


if __name__ == "__main__":
    torch.manual_seed(0)
    P, B, T = 32, 2, 5
    tiny = dict(model_channels=32, channel_mult=[1, 2], num_blocks=1, attn_resolutions=[], dropout=0.0)
    base, _ = build_model(img_resolution=P, **tiny)
    base.eval()
    net = copy.deepcopy(base)
    n_before = sum(p.numel() for p in net.parameters())
    attach_temporal(net, levels=("16x16",), verbose=False)       # 只给 16×16 层加
    net.eval()
    n_new = sum(p.numel() for p in net.parameters()) - n_before
    lines.append(f"小模型：基础 {n_before/1e6:.2f} M，adapter 新增 {n_new/1e6:.3f} M（16×16 层）")
    lines.append("")

    x = torch.randn(B * T, 1, P, P)
    cond = torch.randn(B * T, 3, P, P)
    sig = torch.full((B * T,), 1.0)

    with torch.no_grad():
        y0 = base(x, sig, cond)
        y1 = net(x, sig, cond, frames=T)
    ck("初始化恒等（T>1，零初始化）", torch.equal(y0, y1) or float((y0 - y1).abs().max()) < 1e-6,
       f"max|Δ|={float((y0-y1).abs().max()):.2e}")

    with torch.no_grad():
        y2 = net(x, sig, cond, frames=1)
    ck("T=1 恒等", float((y0 - y2).abs().max()) < 1e-6, f"max|Δ|={float((y0-y2).abs().max()):.2e}")
    ck("ON 形状/有限", y1.shape == (B * T, 1, P, P) and bool(torch.isfinite(y1).all()), f"{tuple(y1.shape)}")

    # 4. 时间维起作用：把输出层权重设为非零，再扰动第 0 帧
    # 注意：EDM 的 SongUNet 末端 aux_conv 是 init_zero（权重≈1e-5），未训练网络的输出本来就≈0，
    # 会把 adapter 的差异压掉。所以对照/实验两个网络都要把输出层调成非零，才能测传播。
    base_nz = copy.deepcopy(base)
    n2 = copy.deepcopy(net)
    for m in list(base_nz.modules()) + list(n2.modules()):
        if hasattr(m, "weight") and m.weight is not None and m.weight.dim() == 4 and m.weight.abs().max() < 1e-4:
            torch.nn.init.normal_(m.weight, std=0.1)
    # 让 n2 与 base_nz 的空间部分一致，只差 adapter
    n2.model.load_state_dict({k: v for k, v in base_nz.model.state_dict().items()}, strict=False)
    for m in n2.modules():
        if isinstance(m, TemporalAdapter):
            torch.nn.init.normal_(m.conv2.weight, std=0.1)
    base_nz.eval(); n2.eval()
    xp = x.clone()
    xp[0] += torch.randn_like(xp[0])                          # 只扰动第 0 个样本的第 0 帧；用随机噪声，常数偏移会被 GroupNorm 抵消
    with torch.no_grad():
        a = n2(x, sig, cond, frames=T)
        b = n2(xp, sig, cond, frames=T)
        ba = base_nz(x, sig, cond)
        bb = base_nz(xp, sig, cond)
    other = slice(1, T)                                       # 同一视频的其它帧
    d_t = float((a[other] - b[other]).abs().max())
    d_sp = float((ba[other] - bb[other]).abs().max())
    ck("adapter 打开后，扰动一帧会影响同视频其它帧", d_t > 1e-4, f"max|Δ|={d_t:.2e}")
    ck("无 adapter 时空间骨干逐帧独立（对照）", d_sp < 1e-6, f"max|Δ|={d_sp:.2e}")
    # 跨视频不串
    d_x = float((a[T:] - b[T:]).abs().max())
    ck("不同视频之间互不影响", d_x < 1e-6, f"max|Δ|={d_x:.2e}")

    # 5. 梯度
    net.train()
    L = torch.ones_like(x)
    loss, _ = edm_loss(net, x, cond, L, frames=T)
    loss.backward()
    ad_params = [p for n, p in net.named_parameters() if ".temporal." in n]
    got = [p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in ad_params]
    ck("adapter 参数梯度存在且有限", all(got), f"{sum(got)}/{len(got)} 个张量")
    w2 = [p for n, p in net.named_parameters() if ".temporal.conv2" in n]
    gnz = any(float(p.grad.abs().max()) > 0 for p in w2 if "weight" in str(p.shape) or True)
    ck("零初始化输出层有非零梯度（能学起来）", gnz)
    ck("损失有限", bool(torch.isfinite(loss)), f"loss={float(loss):.4f}")

    # 6. 一步更新后 adapter 不再恒等
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    opt.step()
    net.eval()
    with torch.no_grad():
        y3 = net(x, sig, cond, frames=T)
    ck("更新一步后输出变化（adapter 已离开恒等）", float((y3 - y1).abs().max()) > 1e-6,
       f"max|Δ|={float((y3-y1).abs().max()):.2e}")

    # 7. 因果版
    def nonzero_adapters(m):
        for mm in m.modules():
            if isinstance(mm, TemporalAdapter):
                torch.nn.init.normal_(mm.conv2.weight, std=0.1)

    def build_nz(causal):
        n = copy.deepcopy(base_nz.__class__.__new__(base_nz.__class__)) if False else copy.deepcopy(base)
        n.model.load_state_dict(base_nz.model.state_dict(), strict=False)   # 非零输出层，才能测传播
        attach_temporal(n, levels=("16x16", "32x32"), verbose=False, causal=causal)
        return n

    nc = build_nz(True); nc.eval()
    with torch.no_grad():
        yc0 = nc(x, sig, cond, frames=T)
        yb0 = base_nz(x, sig, cond)
    ck("因果版初始化恒等（零初始化）", float((yc0 - yb0).abs().max()) < 1e-6,
       f"max|Δ|={float((yc0-yb0).abs().max()):.2e}")
    torch.manual_seed(1)
    nonzero_adapters(nc); nc.eval()
    nb = build_nz(False)
    torch.manual_seed(1)
    nonzero_adapters(nb); nb.eval()
    k = 2                                                     # 扰动第 0 个视频的第 k 帧
    xk = x.clone(); xk[k] += torch.randn_like(xk[k])
    with torch.no_grad():
        ca, cb = nc(x, sig, cond, frames=T), nc(xk, sig, cond, frames=T)
        ba2, bb2 = nb(x, sig, cond, frames=T), nb(xk, sig, cond, frames=T)
    past_c = float((ca[:k] - cb[:k]).abs().max())
    fut_c = float((ca[k + 1:T] - cb[k + 1:T]).abs().max())
    past_b = float((ba2[:k] - bb2[:k]).abs().max())
    ck(f"因果版：扰动第 {k} 帧，之前的帧逐位不变", past_c == 0.0, f"max|Δ|={past_c:.2e}")
    ck(f"因果版：扰动第 {k} 帧，之后的帧会变", fut_c > 1e-4, f"max|Δ|={fut_c:.2e}")
    ck(f"双向版（对照）：扰动第 {k} 帧会影响之前的帧", past_b > 1e-4, f"max|Δ|={past_b:.2e}")
    ck("因果版：不同视频之间互不影响", float((ca[T:] - cb[T:]).abs().max()) == 0.0)
    # 因果版梯度
    nc.train()
    lc, _ = edm_loss(nc, x, cond, L, frames=T)
    lc.backward()
    gc_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                for n_, p in nc.named_parameters() if ".temporal." in n_)
    ck("因果版：adapter 梯度存在且有限，损失有限", gc_ok and bool(torch.isfinite(lc)), f"loss={float(lc):.4f}")

    # 8. 不存在的层级报错
    try:
        attach_temporal(copy.deepcopy(base), levels=("8x8",), verbose=False)
        ck("不存在的层级报错", False, "没有报错")
    except ValueError as e:
        ck("不存在的层级报错", True, f"({str(e)[:60]})")

    lines.append("")
    lines.append(f"**结论：{'通过' if not fails else '失败 ' + str(fails)}**")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt)
    sys.exit(1 if fails else 0)
