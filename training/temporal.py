"""Temporal Adapter：在 Stage 1 的空间骨干内部插入沿时间维的 1D 卷积。

设计要点（参考 STeP 的思路，代码自行实现；STeP 用 diffusers 的 spatio-temporal block
且是 DDPM 参数化，本项目是 EDM + SongUNet，不能整体照搬）：
  - 插在选定分辨率的 UNetBlock 之后，输入 (B·T, C, h, w) 先还原成 (B, T, C, h, w) 再沿 t 卷积；
  - 输出投影**零初始化**，所以初始化时整个分支恒等，OFF/T=1 时与 Stage 1 完全一致；
  - T=1（单帧、或联合微调里的单帧样本）自动退化为恒等，不需要额外的 image-only 开关；
  - 条件通道与 EDM 预条件一概不碰。

用法:
  from training.temporal import attach_temporal
  attach_temporal(net, levels=("32x32", "16x16"))
  net(x, sigma, cond, frames=T)      # x: (B·T, 1, H, W)
"""
import torch
import torch.nn as nn


class TemporalContext:
    """在整次前向里共享的 (B, T)；避免把 T 逐层透传。"""

    def __init__(self):
        self.B = 1
        self.T = 1

    def set(self, B, T):
        self.B, self.T = int(B), int(T)


class TemporalAdapter(nn.Module):
    """沿时间维的瓶颈 1D 卷积，零初始化输出，恒等起步。"""

    def __init__(self, channels, ctx, kernel=3, expand=4, groups=32):
        super().__init__()
        hidden = max(channels // expand, 8)
        self.ctx = ctx
        g = groups if channels % groups == 0 else 1
        self.norm = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv1d(channels, hidden, kernel, padding=kernel // 2)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv1d(hidden, channels, kernel, padding=kernel // 2)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        ctx = self.ctx
        if ctx.T <= 1:
            return x
        B, T = ctx.B, ctx.T
        Bt, C, h, w = x.shape
        assert Bt == B * T, f"batch {Bt} 与 B·T={B}·{T} 不符"
        # (B·T,C,h,w) → (B·h·w, C, T)：时间维放在最后，1D 卷积沿 t
        y = x.reshape(B, T, C, h * w).permute(0, 3, 2, 1).reshape(B * h * w, C, T)
        y = self.conv2(self.act(self.conv1(self.norm(y))))
        y = y.reshape(B, h * w, C, T).permute(0, 3, 2, 1).reshape(Bt, C, h, w)
        return x + y


def attach_temporal(net, levels=("32x32", "16x16"), verbose=True):
    """给 CondEDMPrecond 包装选定分辨率的 enc/dec 块；返回新增参数量。

    levels 用 SongUNet 的模块名前缀，例如 '32x32' 表示 32×32 分辨率那一层。
    """
    ctx = TemporalContext()
    net.temporal_ctx = ctx
    added = 0
    for part in ("enc", "dec"):
        mods = getattr(net.model, part)
        for name in list(mods.keys()):
            if not any(name.startswith(lv + "_") for lv in levels):
                continue
            block = mods[name]
            if not hasattr(block, "out_channels") or not hasattr(block, "affine"):
                continue                                   # 只处理 UNetBlock，跳过卷积/aux
            ad = TemporalAdapter(block.out_channels, ctx)
            # 不换掉原模块：SongUNet 靠 isinstance(UNetBlock) 与 .in_channels 路由，
            # 所以把 adapter 注册为子模块，并用 forward 钩子在块输出后接上。
            block.add_module("temporal", ad)
            block.register_forward_hook(lambda m, inp, out: m.temporal(out))
            added += sum(p.numel() for p in ad.parameters())
            if verbose:
                print(f"  temporal @ {part}.{name}  C={block.out_channels}", flush=True)
    if verbose:
        print(f"temporal adapter 新增参数 {added/1e6:.2f} M", flush=True)
    return added
