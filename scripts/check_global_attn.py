"""T4 Check：全局分支 + Cross-Attention 接入 CondEDMPrecond。

  1. 未挂全局分支时，新代码与改动前逐位一致（由 --ref 提供改动前输出；--dump 生成）；
  2. 挂上（零初始化）后、训练前：输出与原网络逐位一致（恒等起步）；
  3. cross-attn 输出层非零后：
     a) 只改第 T 帧，前 T-1 帧输出逐位不变；
     b) 改变 Gx 会改变第 T 帧输出（全局信息真的进去了）；
     c) 改变 pos 会改变第 T 帧输出（位置编码起作用）；
     d) 跨样本不串；
     e) 观测感知：把某 token 覆盖率置 0，其 attention 权重下降；
  4. 与因果 Temporal Adapter 同时挂：扰动第 k 帧输入（k<T-1），第 <k 帧输出逐位不变；
  5. 梯度：global_branch / global_attn 参数都有非零梯度，loss 有限；
  6. heun_sample 透传 Gx/pos 能跑通、输出有限；
  7. 漏传 Gx 报错；未挂却传 Gx 报错；不存在的块名报错；
  8. 前向结束后 GlobalContext 被清空（不跨调用残留）。
CPU 小模型。输出 outputs/reports/global_attn_check.md
"""
import argparse, copy, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.cond_edm import build_model, edm_loss, heun_sample

OUT = os.path.join(ROOT, "outputs", "reports", "global_attn_check.md")
lines, fails = ["# Global Cross-Attn Check（check_global_attn.py）", ""], []
P, B, T = 32, 2, 4
TINY = dict(model_channels=32, channel_mult=[1, 2], num_blocks=1, attn_resolutions=[], dropout=0.0)


def ck(name, cond, info=""):
    lines.append(f"- [{'OK' if cond else 'FAIL'}] {name} {info}")
    print(lines[-1], flush=True)
    if not cond:
        fails.append(name)


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B * T, 1, P, P, generator=g)
    cond = torch.randn(B * T, 3, P, P, generator=g)
    sig = torch.full((B * T,), 1.0)
    Gx = torch.rand(B, T, 3, 88, 120, generator=g)
    pos = torch.tensor([[0.1, 0.2, 0.36, 0.27], [0.5, 0.6, 0.36, 0.27]])
    return x, cond, sig, Gx, pos


def base_net():
    torch.manual_seed(0)
    net, _ = build_model(img_resolution=P, **TINY)
    # 输出层非零（EDM aux 层 init_zero，未训练网络输出≈0 会掩盖差异）
    for m in net.modules():
        if hasattr(m, "weight") and m.weight is not None and m.weight.dim() == 4 \
                and m.weight.abs().max() < 1e-4:
            torch.nn.init.normal_(m.weight, std=0.1)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="")
    ap.add_argument("--ref", default="")
    a = ap.parse_args()
    x, cond, sig, Gx, pos = inputs()
    if a.dump:
        net = base_net()
        with torch.no_grad():
            y1 = net(x, sig, cond)
            yT = net(x, sig, cond, frames=T)
            s = heun_sample(net, cond, x.shape, steps=4, seed=3)
        torch.save(dict(sd=net.state_dict(), y1=y1, yT=yT, s=s), a.dump)
        print("写出", a.dump)
        return

    from training.global_attn import attach_global, GlobalCrossAttn
    from training.temporal import attach_temporal

    # 1
    lines.append("## 1. 未挂全局分支：与改动前逐位一致")
    if a.ref:
        ref = torch.load(a.ref, weights_only=False)
        net, _ = build_model(img_resolution=P, **TINY)
        net.load_state_dict(ref["sd"]); net.eval()
        with torch.no_grad():
            d1 = float((net(x, sig, cond) - ref["y1"]).abs().max())
            dT = float((net(x, sig, cond, frames=T) - ref["yT"]).abs().max())
            ds = float((heun_sample(net, cond, x.shape, steps=4, seed=3) - ref["s"]).abs().max())
        ck("forward(单帧/多帧) 与 heun_sample 逐位一致", d1 == 0 and dT == 0 and ds == 0,
           f"Δ={d1:.1e}/{dT:.1e}/{ds:.1e}")
    else:
        ck("未提供 --ref", False)

    # 2
    lines.append("\n## 2. 零初始化恒等")
    base = base_net()
    net = copy.deepcopy(base)
    n_add = attach_global(net, blocks=("dec.16x16_in0",), verbose=False)
    net.eval()
    with torch.no_grad():
        y0 = base(x, sig, cond, frames=T)
        y1 = net(x, sig, cond, frames=T, Gx=Gx, pos=pos)
    ck("挂上全局分支后（零初始化）输出逐位一致", torch.equal(y0, y1),
       f"max|Δ|={float((y0-y1).abs().max()):.1e}；新增 {n_add/1e6:.2f} M")

    # 3
    lines.append("\n## 3. 输出层非零后的行为")
    torch.manual_seed(5)
    for m in net.modules():
        if isinstance(m, GlobalCrossAttn):
            torch.nn.init.normal_(m.out.weight, std=0.1)
    net.eval()
    with torch.no_grad():
        ya = net(x, sig, cond, frames=T, Gx=Gx, pos=pos)
        d_prev = float((ya.reshape(B, T, 1, P, P)[:, :-1] - y0.reshape(B, T, 1, P, P)[:, :-1]).abs().max())
        d_last = float((ya.reshape(B, T, 1, P, P)[:, -1] - y0.reshape(B, T, 1, P, P)[:, -1]).abs().max())
        Gx2 = Gx.clone(); Gx2[:, :, 0] += 1.0
        yb = net(x, sig, cond, frames=T, Gx=Gx2, pos=pos)
        pos2 = pos.clone(); pos2[:, 0] += 0.3
        yc = net(x, sig, cond, frames=T, Gx=Gx, pos=pos2)
        Gx3 = Gx.clone(); Gx3[0] += torch.randn_like(Gx3[0])
        yd = net(x, sig, cond, frames=T, Gx=Gx3, pos=pos)
    ck("只改第 T 帧：前 T-1 帧输出逐位不变", d_prev == 0.0, f"Δ前={d_prev:.1e}，Δ第T帧={d_last:.2e}")
    ck("改 Gx → 第 T 帧输出改变", float((yb - ya).abs().max()) > 1e-5,
       f"max|Δ|={float((yb-ya).abs().max()):.2e}")
    ck("改 pos → 第 T 帧输出改变", float((yc - ya).abs().max()) > 1e-5,
       f"max|Δ|={float((yc-ya).abs().max()):.2e}")
    ck("改样本 0 的 Gx 不影响样本 1", torch.equal(yd[T:], ya[T:]))

    # 3e 观测感知：手算第一个 cross-attn 的 attention 权重
    ga = [m for m in net.modules() if isinstance(m, GlobalCrossAttn)][0]
    with torch.no_grad():
        g = net.global_branch(Gx)
        kv = ga.norm_kv(g["tokens"])
        cov = g["cov"].clone()
        def wsum(cv, j=7):
            bias = torch.log(cv + ga.cov_eps)[:, None, :]              # (B,1,N)
            k = ga.k(kv)
            q = torch.randn(B, 5, k.shape[-1], generator=torch.Generator().manual_seed(1))
            logit = q @ k.transpose(1, 2) / k.shape[-1] ** 0.5 + bias
            return logit.softmax(-1)[..., j].mean().item()
        w_full = wsum(cov)
        cov0 = cov.clone(); cov0[:, 7] = 0.0
        w_zero = wsum(cov0)
    ck("观测感知：token 覆盖率置 0 → 其注意力权重下降但不为 0",
       w_zero < w_full and w_zero > 0, f"权重 {w_full:.4f} → {w_zero:.4f}")

    # 4 与因果 adapter 同挂
    lines.append("\n## 4. 与因果 Temporal Adapter 同时挂")
    n2 = copy.deepcopy(base)
    attach_temporal(n2, levels=("16x16", "32x32"), causal=True, verbose=False)
    attach_global(n2, blocks=("dec.16x16_in0",), verbose=False)
    torch.manual_seed(6)
    for m in n2.modules():
        if isinstance(m, GlobalCrossAttn):
            torch.nn.init.normal_(m.out.weight, std=0.1)
        if m.__class__.__name__ == "TemporalAdapter":
            torch.nn.init.normal_(m.conv2.weight, std=0.1)
    n2.eval()
    k = 1
    xk = x.clone(); xk[k] += torch.randn_like(xk[k])            # 样本 0 的第 k 帧
    Gk = Gx.clone(); Gk[0, k] += torch.randn_like(Gk[0, k])
    with torch.no_grad():
        p0 = n2(x, sig, cond, frames=T, Gx=Gx, pos=pos)
        p1 = n2(xk, sig, cond, frames=T, Gx=Gk, pos=pos)
    d_before = float((p0[:k] - p1[:k]).abs().max())
    d_after = float((p0[k:T] - p1[k:T]).abs().max())
    ck(f"扰动第 {k} 帧（输入+Gx），第 <{k} 帧输出逐位不变", d_before == 0.0,
       f"Δ之前={d_before:.1e}，Δ之后={d_after:.2e}")

    # 5 梯度
    lines.append("\n## 5. 梯度")
    n2.train()
    L = torch.zeros_like(x); L.reshape(B, T, 1, P, P)[:, -1] = 1.0
    loss, _ = edm_loss(n2, x, cond, L, frames=T, Gx=Gx, pos=pos)
    loss.backward()
    def gstat(key):
        ps = [p for n_, p in n2.named_parameters() if key in n_]
        ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in ps)
        nz = sum(int(p.grad is not None and float(p.grad.abs().max()) > 0) for p in ps)
        return ok, nz, len(ps)
    for key in ("global_branch", "global_attn", ".temporal."):
        ok, nz, n = gstat(key)
        ck(f"{key} 梯度存在、有限、非零", ok and nz > 0, f"非零 {nz}/{n}")
    ck("损失有限", bool(torch.isfinite(loss)), f"loss={float(loss):.4f}")

    # 6 采样
    n2.eval()
    s = heun_sample(n2, cond, x.shape, steps=4, seed=3, frames=T, Gx=Gx, pos=pos, reinject=True)
    ck("heun_sample 透传 Gx/pos 跑通、有限", bool(torch.isfinite(s).all()), f"{tuple(s.shape)}")

    # 7 报错
    def raises(fn, exc=(AssertionError, ValueError)):
        try:
            fn(); return False
        except exc:
            return True
    ck("挂了全局分支却漏传 Gx → 报错", raises(lambda: n2(x, sig, cond, frames=T)))
    ck("未挂却传 Gx → 报错", raises(lambda: base(x, sig, cond, frames=T, Gx=Gx, pos=pos)))
    from training.global_attn import attach_global_attn
    ck("不存在的块名 → 报错", raises(lambda: attach_global_attn(copy.deepcopy(base),
                                                               blocks=("dec.nope",), verbose=False)))
    # 8 上下文清空
    with torch.no_grad():
        n2(x, sig, cond, frames=T, Gx=Gx, pos=pos)
    ck("前向后 GlobalContext 已清空", n2.global_ctx.tokens is None)

    lines.append("")
    lines.append(f"**结论：{'通过' if not fails else '失败 ' + str(fails)}**")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(lines))
    print(lines[-1])
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
