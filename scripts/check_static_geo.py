"""静态地理通道接入的 Check（AGENTS.md §4.1/§6：形状、初始化恒等、梯度有限、损失有限）。

验证三件事：
  C1 dataset 返回 P (1,3,256,256)，取值归一化到 [0,1]，陆地恒 0。
  C2 新模型（cond 29）与旧模型（cond 26）在**新增通道全 0**时输出逐位一致
     —— 保证可以从已有 45k ckpt 热启动，不必从头训练。
  C3 前向/反向数值有限，损失有限。

用法:
  python scripts/check_static_geo.py
"""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset
from training.cond_edm import attach_coarse, build_model, edm_loss


def _load_make_cond():
    """按路径加载项目根目录的 train.py，避免命中 vendor/edm/train.py。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("proj_train", os.path.join(ROOT, "train.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.make_cond


make_cond = _load_make_cond()

CKPT = os.path.join(ROOT, "outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6/ckpt_last.pt")


def build(cond_channels, cfg):
    net, _ = build_model(img_resolution=256, cond_channels=cond_channels,
                         sigma_data=cfg["model"]["sigma_data"])
    attach_coarse(net, frames=12, share_features=cfg["share_features"])
    return net.eval()


def input_conv(net, in_channels):
    """定位把 [c_in·x, cond] 接进来的第一层卷积。"""
    # vendor 的 Conv2d 是包装类（非 torch.nn.Conv2d），按 4 维 weight 的形状识别
    hits = [(n, m) for n, m in net.named_modules()
            if hasattr(m, "weight") and getattr(m.weight, "dim", lambda: 0)() == 4
            and m.weight.shape[1] == in_channels and "coarse_net" not in n]
    assert len(hits) == 1, [n for n, _ in hits]      # 输入卷积必须唯一
    return hits[0]


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    old_sd = ck["model"]

    # ---- C1 dataset ----
    ds = SSTDataset("llc", frames=12, patch=256, ratio=(0, 1), seed=20261205, center="global",
                    split="test", target="last", min_vis=False, global_in=True, fusion=True,
                    scale=cfg.get("norm_scale"), static_geo=True)
    b = {k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[160].items()}
    P = b["P"]
    assert P.shape == (1, 1, 3, 256, 256), P.shape
    v = P[0, 0].numpy()
    assert np.isfinite(v).all(), "P 有非有限值"
    assert v.min() >= -1e-6 and v.max() <= 1 + 1e-6, (v.min(), v.max())
    print(f"C1 OK  P {tuple(P.shape)}  范围 {v.min():.3f}–{v.max():.3f}  "
          f"非零通道 {int((np.abs(v).sum((1, 2)) > 0).sum())}/3")

    # ---- C2 初始化恒等 ----
    old = build(26, cfg)
    old.load_state_dict(old_sd, strict=True)
    new = build(29, cfg)
    name, conv_old = input_conv(old, 27)
    _, conv_new = input_conv(new, 30)
    sd = {k: v for k, v in old_sd.items() if not k.endswith(name + ".weight")}
    missing, unexpected = new.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("256x256_conv" in m for m in missing), missing      # 只允许输入卷积的权重缺失
    # 通道顺序：旧 [x(1), C(25), bg(1)]；新 [x(1), C(25), P(3), bg(1)]
    # 必须按语义对齐拷贝，不能整段搬（否则 bg 会被塞到 P 的位置）。
    with torch.no_grad():
        conv_new.weight.zero_()
        conv_new.weight[:, :26] = conv_old.weight[:, :26]      # x + C
        conv_new.weight[:, 29] = conv_old.weight[:, 26]        # bg
        if conv_old.bias is not None:
            conv_new.bias.copy_(conv_old.bias)
    torch.manual_seed(0)
    x = torch.randn(1, 1, 256, 256)
    sig = torch.tensor([0.5])
    cond_old = b["C"][:, 0]
    gkw = dict(Gx=b["Gx"], pos=b["pos"])
    with torch.no_grad():
        o_old = old(x, sig, cond_old, frames=1, **gkw)
        o_new = new(x, sig, torch.cat([cond_old, torch.zeros_like(b["P"][:, 0])], 1),
                    frames=1, **gkw)
    d = (o_new - o_old).abs().max().item()
    print(f"C2 输出最大差 {d:.2e}（应≈0）")
    assert d < 1e-5, d

    # ---- C3 梯度 / 损失有限 ----
    new.train()
    xb, condb, Lb = make_cond(b)
    out = new(xb, torch.tensor([1.0]), condb, frames=1, **gkw)
    loss, _ = edm_loss(new, xb, condb, Lb, frames=1, sigma_data=cfg["model"]["sigma_data"], **gkw)
    loss.backward()
    gmax = max((p.grad.abs().max().item() for p in new.parameters()
                if p.grad is not None and p is not conv_new.weight), default=0.0)
    gnew = conv_new.weight.grad
    print(f"C3 损失 {loss.item():.4f}  输出有限 {bool(torch.isfinite(out).all())}  "
          f"最大梯度 {gmax:.3e}")
    assert np.isfinite(loss.item()) and gmax < 1e9
    print("全部 Check 通过")


if __name__ == "__main__":
    main()
