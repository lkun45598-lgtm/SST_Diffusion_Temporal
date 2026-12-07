"""早期融合 Check：数据通道、b1 首层映射后与单帧网络逐位一致、梯度/损失有限。"""
import os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset
from training.cond_edm import build_model, attach_coarse, edm_loss

B1 = os.path.join(ROOT, "outputs/experiments/20261206_0601_mur_b1_pm12_split/ckpt_step020000.pt")
fails = []
def ck(name, ok, info=""):
    print(f"- [{'OK' if ok else 'FAIL'}] {name} {info}", flush=True)
    if not ok: fails.append(name)

T = 12
ds = SSTDataset("llc", patch=256, frames=T, length=10, seed=3, center="global", split="train",
                ratio=(0, 1), target="last", min_vis=False, global_in=True, fusion=True)
s = ds[0]
x, V, E, C = s["x"][:, 0], s["V"][:, 0], s["E"][:, 0], s["C"][0]
ck("C 形状 (2T+1,P,P)", C.shape == (2 * T + 1, 256, 256), str(tuple(C.shape)))
ck("C = [x·V ×T, V ×T, E_T]", torch.equal(C[:T], x * V) and torch.equal(C[T:2 * T], V)
   and torch.equal(C[2 * T], E[-1]))
ck("C 不含云下真值（V=0 处观测通道为 0）", bool((C[:T][V == 0] == 0).all()))
ck("Gt/Gm 形状与有限", s["Gt"].shape == (1, 88, 120) and bool(torch.isfinite(s["Gt"]).all())
   and set(s["Gm"].unique().tolist()) <= {0.0, 1.0})

dev = "cuda"
ck0 = torch.load(B1, map_location="cpu", weights_only=False)
base, _ = build_model(img_resolution=256); base.load_state_dict(ck0["model"]); base = base.to(dev).eval()
net, _ = build_model(img_resolution=256, cond_channels=2 * T + 2)
sd = dict(ck0["model"]); kc = "model.enc.256x256_conv.weight"; w0 = sd[kc]
w = torch.zeros_like(net.state_dict()[kc])
w[:, 0], w[:, T], w[:, 2 * T], w[:, 2 * T + 1] = w0[:, 0], w0[:, 1], w0[:, 2], w0[:, 3]
sd[kc] = w
attach_coarse(net, frames=T)
miss = net.load_state_dict(sd, strict=False)
ck("加载后只缺 coarse_net", all(k.startswith("coarse_net.") for k in miss.missing_keys)
   and not miss.unexpected_keys, f"missing {len(miss.missing_keys)}")
net = net.to(dev).eval()

b = {k: (v[None] if torch.is_tensor(v) else v) for k, v in s.items()}
xt, Ct = b["x"][:, -1].to(dev), b["C"][:, 0].to(dev)
Gx, pos = b["Gx"].to(dev), b["pos"].to(dev)
sig = torch.full((1,), 2.0, device=dev); n = torch.randn_like(xt)
with torch.no_grad():
    yf = net(xt + 2 * n, sig, Ct, Gx=Gx, pos=pos)
    c1 = torch.cat([Ct[:, T - 1:T], Ct[:, 2 * T - 1:2 * T], Ct[:, 2 * T:2 * T + 1]], 1)  # [y_T, V_T, E]
    yb = base(xt + 2 * n, sig, c1)
d = float((yf - yb).abs().max())
ck("b1 映射后（新通道零权重）与单帧 b1 只看第 T 帧逐位一致", d < 1e-5, f"max|Δ|={d:.1e}")

net.train()
L = b["L"][:, -1].to(dev)
loss, _ = edm_loss(net, xt, Ct, L, frames=1, Gx=Gx, pos=pos)
aux = (((net.last_coarse - b["Gt"].to(dev)) ** 2) * b["Gm"].to(dev)).sum() / b["Gm"].sum()
(loss + aux).backward()
gc = [p.grad for nm, p in net.named_parameters() if nm.startswith("coarse_net.")]
ck("loss/aux 有限", bool(torch.isfinite(loss)) and bool(torch.isfinite(aux)), f"{float(loss):.4f}/{float(aux):.4f}")
ck("coarse_net 梯度存在、有限、非零", all(g is not None and bool(torch.isfinite(g).all()) for g in gc)
   and any(float(g.abs().max()) > 0 for g in gc))
g0 = net.model.enc["256x256_conv"].weight.grad
ck("首层新通道（过去帧、背景）有非零梯度", float(g0[:, 1:T].abs().max()) > 0 and float(g0[:, 2 * T + 1].abs().max()) > 0)
print("结论：", "通过" if not fails else f"失败 {fails}")
sys.exit(1 if fails else 0)
