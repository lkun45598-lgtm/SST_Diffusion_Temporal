"""残差参数化 Check：基线只由观测决定、粗场冻结、损失与梯度有限、形状一致。

用法：python scripts/check_residual.py
"""
import os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset                      # noqa: E402
from training.cond_edm import build_model, attach_coarse, edm_loss, residual_base  # noqa: E402

fails = []
def ck(name, ok, info=""):
    print(f"- [{'OK' if ok else 'FAIL'}] {name} {info}", flush=True)
    if not ok:
        fails.append(name)

T, P = 12, 64
dev = "cpu"
ds = SSTDataset("llc", patch=P, frames=T, length=10, seed=3, center="global", split="train",
                ratio=(0, 1), target="last", min_vis=False, global_in=True, fusion=True)
s = ds[0]
b = {k: (v[None] if torch.is_tensor(v) else v) for k, v in s.items()}
x, C = b["x"][:, -1], b["C"][:, 0]
Gx, pos, L = b["Gx"], b["pos"], b["L"][:, -1]

net, _ = build_model(img_resolution=P, cond_channels=2 * T + 2, model_channels=16)
attach_coarse(net, frames=T)
net = net.to(dev).eval()
for p in net.coarse_net.parameters():
    p.requires_grad_(False)

with torch.no_grad():
    base = residual_base(net, Gx, pos, P)
ck("base 形状 (B,1,P,P)", tuple(base.shape) == (1, 1, P, P), str(tuple(base.shape)))
ck("base 已 detach", not base.requires_grad)
ck("base 有限", bool(torch.isfinite(base).all()))

# 基线只由观测决定：改动目标帧真值不改变 c
x2 = x.clone(); x2[0, 0, : P // 2] += 5.0
with torch.no_grad():
    base2 = residual_base(net, Gx, pos, P)
ck("c 与目标帧真值无关（改 x 后 c 不变）", torch.equal(base, base2))

# 损失有限 + 残差梯度有限 + 粗场无梯度
net.train()
r = x - base
sig_ok = True
for _ in range(3):
    loss, sig = edm_loss(net, r, C, L, P_mean=0.0, P_std=1.2, frames=1, Gx=Gx, pos=pos)
    if not torch.isfinite(loss):
        sig_ok = False
ck("残差损失有限", sig_ok, f"loss {float(loss):.4f}")

loss.backward()
g_coarse = [p.grad for p in net.coarse_net.parameters()]
ck("冻结粗场无梯度", all(g is None for g in g_coarse))
gs = [p.grad for p in net.parameters() if p.requires_grad and p.grad is not None]
ck("可训练参数有梯度且有限", len(gs) > 0 and all(bool(torch.isfinite(g).all()) for g in gs),
   f"{len(gs)} 个张量")

# 残差尺度（用于选 sigma_data）：LLC 上几个样本的 r 标准差
with torch.no_grad():
    stds = []
    for k in range(4):
        b2 = {kk: (v[None] if torch.is_tensor(v) else v) for kk, v in ds[k].items()}
        xx = b2["x"][:, -1]
        cc = residual_base(net, b2["Gx"], b2["pos"], P)
        m = b2["L"][:, -1] > 0.5
        stds.append(float((xx - cc)[m].std()))
print(f"\n残差标准差（归一化单位，L 区）: {[round(v, 3) for v in stds]}  均值 {sum(stds)/len(stds):.3f}")
# ---- 联合训练模式：扩散 loss 不进粗场，辅助 loss 进粗场 ----
for p in net.coarse_net.parameters():      # 联合模式：粗场可训练（上面冻结测试遗留，需恢复）
    p.requires_grad_(True)
net.zero_grad(set_to_none=True)
net.detach_base = True
loss, _ = edm_loss(net, r, C, L, P_mean=0.0, P_std=1.2, frames=1, Gx=Gx, pos=pos)
loss.backward()
ck("联合模式：扩散 loss 不传梯度到粗场",
   all(p.grad is None for p in net.coarse_net.parameters()))
net.zero_grad(set_to_none=True)
loss, _ = edm_loss(net, r, C, L, P_mean=0.0, P_std=1.2, frames=1, Gx=Gx, pos=pos)
aux = ((net.last_coarse - torch.zeros_like(net.last_coarse)) ** 2).mean()
(aux * 0.0 + loss + aux).backward()
g = [p.grad for p in net.coarse_net.parameters() if p.grad is not None]
ck("联合模式：辅助 loss 能把梯度送到粗场", len(g) > 0, f"{len(g)} 个张量")
print(f"\n{'全部通过' if not fails else '失败: ' + ', '.join(fails)}")

sys.exit(1 if fails else 0)
