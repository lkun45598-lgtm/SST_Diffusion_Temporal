"""DDP 逻辑自检（CPU/gloo，小模型）：torchrun --nproc_per_node=2 此脚本。
检查：1) 各 rank 样本不同 2) 一步后各 rank 权重逐位相同 3) DDP 梯度 == 单进程在同样两份数据上的平均梯度。"""
import os, sys, copy
import torch, torch.distributed as dist
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.cond_edm import build_model, edm_loss
from training.dataset import SSTDataset
import importlib.util
_sp = importlib.util.spec_from_file_location("proj_train", os.path.join(ROOT, "train.py"))
_m = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_m)   # 按路径加载，避开 vendor/edm/train.py
make_cond = _m.make_cond

dist.init_process_group("gloo")
r, w = dist.get_rank(), dist.get_world_size()
torch.manual_seed(0)
net, _ = build_model(img_resolution=64, model_channels=16, channel_mult=[1, 2], num_blocks=1, attn_resolutions=[])
ref = copy.deepcopy(net)                                       # 单进程对照
ddp = torch.nn.parallel.DistributedDataParallel(net, broadcast_buffers=False)
ds = SSTDataset("mur", patch=64, length=100, seed=r)
b = ds[0]; b = {k: v[None] for k, v in b.items() if torch.is_tensor(v)}
x, cond, L = make_cond(b)

# 1) 各 rank 数据不同
h = torch.tensor([float(x.sum())]); g = [torch.zeros(1) for _ in range(w)]; dist.all_gather(g, h)
if r == 0: print("各 rank x.sum:", [round(float(t), 3) for t in g], "→ 互不相同" if len({round(float(t), 4) for t in g}) == w else "→ ❌ 相同")

# 2) 两次累积：第一次 no_sync，第二次同步；固定噪声种子使对照可复现
def loss_of(m, s):
    torch.manual_seed(1000 + s); return edm_loss(m, x, cond, L)[0]
with ddp.no_sync():
    (loss_of(ddp, 0) / 2).backward()
(loss_of(ddp, 1) / 2).backward()
gd = torch.cat([p.grad.flatten() for p in net.parameters()])

# 对照：同一份数据在单进程里的本地梯度，再手动跨 rank 平均
for p in ref.parameters(): p.grad = None
(loss_of(ref, 0) / 2).backward(); (loss_of(ref, 1) / 2).backward()
gl = torch.cat([p.grad.flatten() for p in ref.parameters()])
dist.all_reduce(gl); gl /= w
if r == 0: print(f"DDP 梯度 vs 手动 all-reduce 平均：最大差 {float((gd-gl).abs().max()):.2e}，范数 {float(gd.norm()):.3e}")

# 3) 优化一步后各 rank 权重相同
opt = torch.optim.Adam(net.parameters(), 1e-3); opt.step()
wv = torch.cat([p.detach().flatten() for p in net.parameters()])
ws = [torch.zeros_like(wv) for _ in range(w)]; dist.all_gather(ws, wv)
if r == 0: print("各 rank 权重最大差:", max(float((ws[0] - t).abs().max()) for t in ws))
dist.destroy_process_group()
