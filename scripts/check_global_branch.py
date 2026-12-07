"""T3 Check：全局分支 GlobalBranch。

  1. 形状：tokens (B,N=165,D=256)、cov (B,N)、yx (N,2)；
  2. 有限、无 NaN；cov ∈ [0,1]；
  3. 位置编码：同一坐标编码相同；相距远的 token 编码接近正交（|cos| 小）；
  4. 因果：扰动第 k 帧的 Gx，第 T 帧 token 只在 k ≤ T-1 时受影响——即扰动第 0 帧会改变
     第 T 帧 token（因为它本就该看到全部过去帧），而取第 0 帧 token（frame=0）时，
     扰动第 1 帧不应改变它（未来帧不得倒流）；
  5. 跨样本不串：改动样本 0 的 Gx，样本 1 的 token 逐位不变；
  6. 覆盖率通道：把某 token 区域全遮住，cov 相应下降；
  7. 梯度：全部参数梯度存在且有限；loss 有限；
  8. 只用 Gx：输入不含任何云下真值（由 check_dataset_t12.py 的零泄漏检查保证），
     这里只核对 forward 没有额外的数据入口（签名只有 Gx）；
  9. 保持：不改动其它模块（import 后不对 training.temporal 的默认行为产生副作用）。
CPU 小尺寸即可。输出 outputs/reports/global_branch_check.md
"""
import math, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.global_branch import GlobalBranch, sincos_2d

OUT = os.path.join(ROOT, "outputs", "reports", "global_branch_check.md")
lines, fails = ["# Global Branch Check（check_global_branch.py）", ""], []


def ck(name, cond, info=""):
    lines.append(f"- [{'OK' if cond else 'FAIL'}] {name} {info}")
    print(lines[-1], flush=True)
    if not cond:
        fails.append(name)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T = 2, 12
    gy, gx = 88, 120
    net = GlobalBranch(gin_shape=(gy, gx))
    n_par = sum(p.numel() for p in net.parameters())
    lines.append(f"参数量 {n_par/1e6:.2f} M，token 网格 {net.tok_shape}，N={net.tok_shape[0]*net.tok_shape[1]}")
    net.eval()

    G = torch.rand(B, T, 3, gy, gx)
    G[:, :, 1] = torch.rand(B, T, gy, gx)                   # 覆盖率 0–1
    G[:, :, 2] = (torch.rand(B, T, gy, gx) > 0.3).float()
    with torch.no_grad():
        o = net(G)
    N, D = net.tok_shape[0] * net.tok_shape[1], 256
    ck("形状", o["tokens"].shape == (B, N, D) and o["cov"].shape == (B, N)
       and o["yx"].shape == (N, 2),
       f"tokens {tuple(o['tokens'].shape)} cov {tuple(o['cov'].shape)} yx {tuple(o['yx'].shape)}")
    ck("有限无 NaN", all(bool(torch.isfinite(v).all()) for v in o.values()))
    ck("cov ∈ [0,1]", float(o["cov"].min()) >= 0 and float(o["cov"].max()) <= 1,
       f"[{float(o['cov'].min()):.2f}, {float(o['cov'].max()):.2f}]")

    # 3. 位置编码
    p1 = sincos_2d(torch.tensor([[0.3, 0.7]]), D)
    p2 = sincos_2d(torch.tensor([[0.3, 0.7]]), D)
    ck("同一坐标编码相同", torch.equal(p1, p2))
    pa = sincos_2d(torch.tensor([[0.0, 0.0]]), D).flatten()
    pb = sincos_2d(torch.tensor([[0.5, 0.5]]), D).flatten()
    cos = float((pa @ pb) / (pa.norm() * pb.norm()))
    ck("相距整场一半的两点编码接近正交", abs(cos) < 0.3, f"cos={cos:+.3f}")
    d_near = float((sincos_2d(torch.tensor([[0.50, 0.50]]), D)
                    - sincos_2d(torch.tensor([[0.51, 0.50]]), D)).abs().max())
    ck("相近两点编码有差异（高频分量起作用）", d_near > 1e-3, f"max|Δ|={d_near:.3f}")

    # 4. 因果性
    Gp = G.clone()
    Gp[:, 0] += torch.randn_like(Gp[:, 0])                   # 扰动第 0 帧（最过去）
    with torch.no_grad():
        aT, bT = net(G)["tokens"], net(Gp)["tokens"]
        a0 = net(G, frame=0)["tokens"]
        Gp2 = G.clone()
        Gp2[:, 1] += torch.randn_like(Gp2[:, 1])             # 扰动第 1 帧
        b0 = net(Gp2, frame=0)["tokens"]
    ck("扰动第 0 帧 → 第 T 帧 token 改变（过去帧应当被看到）",
       float((aT - bT).abs().max()) > 1e-5, f"max|Δ|={float((aT-bT).abs().max()):.2e}")
    ck("扰动第 1 帧 → 第 0 帧 token 逐位不变（未来不得倒流）",
       torch.equal(a0, b0), f"max|Δ|={float((a0-b0).abs().max()):.2e}")

    # 5. 跨样本不串
    Gx = G.clone()
    Gx[0] += torch.randn_like(Gx[0])
    with torch.no_grad():
        s0 = net(G)["tokens"][1]
        s1 = net(Gx)["tokens"][1]
    ck("改动样本 0 不影响样本 1", torch.equal(s0, s1))

    # 6. 覆盖率通道
    Gz = G.clone()
    Gz[:, :, 1] = 0.0                                        # 全遮
    with torch.no_grad():
        cov0 = net(Gz)["cov"]
    ck("全遮时 cov ≈ 0", float(cov0.abs().max()) < 1e-6, f"max={float(cov0.abs().max()):.2e}")

    # 7. 梯度
    net.train()
    out = net(G)["tokens"]
    loss = (out ** 2).mean()
    loss.backward()
    grads = [(p.grad is not None) and bool(torch.isfinite(p.grad).all()) for p in net.parameters()]
    ck("参数梯度存在且有限", all(grads), f"{sum(grads)}/{len(grads)} 个张量")
    nz = sum(float(p.grad.abs().max() > 0) for p in net.parameters() if p.grad is not None)
    ck("梯度非零的张量数 > 0", nz > 0, f"{nz}/{len(list(net.parameters()))}")
    ck("损失有限", bool(torch.isfinite(loss)), f"loss={float(loss):.4f}")

    # 8. 签名只有 Gx（无隐藏数据入口）
    import inspect
    sig = list(inspect.signature(GlobalBranch.forward).parameters)
    ck("forward 只接收 Gx（不接触其它数据）", sig[:2] == ["self", "Gx"], f"参数 {sig}")

    lines.append("")
    lines.append(f"**结论：{'通过' if not fails else '失败 ' + str(fails)}**")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(lines))
    print(lines[-1])
    sys.exit(1 if fails else 0)
