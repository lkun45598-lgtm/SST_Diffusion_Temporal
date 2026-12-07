"""全局分支（T3）：整场低分辨率 × T 帧 → 第 T 帧的全局 token。

输入 Gx (B, T, 3, gy, gx)，来自 SSTDataset(global_in=True)，通道 =
[可见像素块均值（全局 mu/scale 归一化，无观测格 0）, 块内可见覆盖率, 块内海域比例]。

结构：stem → 3 级 [ResBlock → 因果 TemporalAdapter → stride-2 下采样] → 1×1 投影。
88×120 → 44×60 → 22×30 → 11×15，取第 T 帧展平为 165 个 token。

输出（dict）：
  tokens (B, N, C)   第 T 帧的全局 token，已加 2D 正弦位置编码
  cov    (B, N)      每个 token 覆盖范围内、整个窗口 T 帧的平均可见覆盖率（∈[0,1]），
                     供 T4 观测感知 attention 使用
  yx     (N, 2)      token 中心在整场中的归一化坐标 (y/H, x/W) ∈ (0,1)

设计约束：
  - 时间混合只用因果 TemporalAdapter（t 帧只看 ≤t），与"前 T-1 帧重建第 T 帧"一致；
  - 不依赖扩散噪声等级 σ：全局分支只编码观测，与去噪状态无关；
  - 只用 Gx（可见像素统计），不接触任何云下真值。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal import TemporalAdapter, TemporalContext


def sincos_2d(yx, dim, f_max=128.0):
    """归一化坐标 → 2D 正弦位置编码。yx: (..., 2)，取值约在 [0,1]（整场坐标系）。

    前 dim/2 通道编码 y，后 dim/2 编码 x。频率（每单位坐标的周期数）从 1 到 f_max 几何递增：
      - 最低 1 周期：sin/cos 合起来在整场 [0,1) 内唯一确定位置；
      - 最高 f_max=128：分辨间距 ≈1/128 的两点。256 patch 的 32×32 瓶颈特征间距 8 px，
        在整场坐标里约 8/701≈0.011 ≈ 1/88，因此 128 足以区分相邻特征点。
    全局 token 与 patch query 必须用同一个函数，保证坐标系一致。
    """
    assert dim % 4 == 0, f"dim={dim} 须为 4 的倍数"
    q = dim // 4
    k = torch.arange(q, device=yx.device, dtype=torch.float32)
    freq = torch.exp(math.log(f_max) * k / max(q - 1, 1))          # 1 … f_max
    ang = yx.to(torch.float32)[..., :, None] * (2 * math.pi) * freq  # (..., 2, q)
    # (..., 2, q) → y: sin/cos, x: sin/cos
    y, x = ang[..., 0, :], ang[..., 1, :]
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], dim=-1)


def _gn(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 1, c)


class _ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class GlobalBranch(nn.Module):
    def __init__(self, in_ch=3, chans=(64, 128, 256), out_dim=256, gin_shape=(88, 120)):
        super().__init__()
        gy, gx = gin_shape
        n_down = len(chans)
        assert gy % (2 ** n_down) == 0 and gx % (2 ** n_down) == 0, \
            f"gin_shape {gin_shape} 须能被 2^{n_down} 整除"
        self.gin_shape = tuple(gin_shape)
        self.tok_shape = (gy // 2 ** n_down, gx // 2 ** n_down)
        self.out_dim = out_dim
        self.ctx = TemporalContext()
        self.stem = nn.Conv2d(in_ch, chans[0], 3, padding=1)
        blocks, temps, downs = [], [], []
        c = chans[0]
        for co in chans:
            blocks.append(_ResBlock(c, co))
            ad = TemporalAdapter(co, self.ctx, causal=True)
            # TemporalAdapter 默认零初始化输出（为了插进已训好的骨干时恒等起步）。全局分支是新建的，
            # 不需要恒等起步；零初始化会让第 T 帧 token 起步时完全看不到过去帧（check 实测），
            # 所以这里改为小随机初始化。整个网络的恒等起步由 T4 Cross-Attention 的零初始化输出保证。
            nn.init.normal_(ad.conv2.weight, std=0.02)
            temps.append(ad)
            downs.append(nn.Conv2d(co, co, 3, stride=2, padding=1))
            c = co
        self.blocks, self.temps, self.downs = (nn.ModuleList(m) for m in (blocks, temps, downs))
        self.out_norm = _gn(c)
        self.proj = nn.Conv2d(c, out_dim, 1)
        ty, tx = self.tok_shape
        yy = (torch.arange(ty, dtype=torch.float32) + 0.5) / ty
        xx = (torch.arange(tx, dtype=torch.float32) + 0.5) / tx
        yx = torch.stack(torch.meshgrid(yy, xx, indexing="ij"), dim=-1).reshape(-1, 2)
        self.register_buffer("yx", yx, persistent=False)
        self.register_buffer("pos", sincos_2d(yx, out_dim), persistent=False)

    def forward(self, Gx, frame=-1):
        """frame：取第几帧的 token（默认 -1 = 第 T 帧，训练/推理只用这个；其它值仅供因果性检查）。"""
        assert Gx.dim() == 5, f"Gx 须为 (B,T,C,gy,gx)，得到 {tuple(Gx.shape)}"
        B, T, C, gy, gx = Gx.shape
        assert (gy, gx) == self.gin_shape, f"Gx 空间尺寸 {(gy, gx)} ≠ {self.gin_shape}"
        self.ctx.set(B, T)
        h = self.stem(Gx.reshape(B * T, C, gy, gx).float())
        for blk, tmp, dn in zip(self.blocks, self.temps, self.downs):
            h = tmp(blk(h))
            h = dn(h)
        h = self.proj(F.silu(self.out_norm(h)))                     # (B·T, D, ty, tx)
        h = h.reshape(B, T, self.out_dim, *self.tok_shape)[:, frame]  # 默认只取第 T 帧
        tokens = h.flatten(2).transpose(1, 2) + self.pos.to(h.dtype)  # (B, N, D)
        # 覆盖率：块内平均（avg-pool 到 token 网格），再对窗口 T 帧取平均
        ty, tx = self.tok_shape
        cov = F.adaptive_avg_pool2d(Gx[:, :, 1].reshape(B * T, 1, gy, gx).float(), (ty, tx))
        cov = cov.reshape(B, T, ty * tx).mean(1)
        return dict(tokens=tokens, cov=cov, yx=self.yx)


class GlobalCoarseNet(nn.Module):
    """早期融合版全局分支（2026-12-06 第一性原理精简版）。

    输入 Gx (B,T,3,gy,gx) → 沿时间拼通道 (B,3T,gy,gx) → 小 U-Net（下采样 3 次到 11×15，
    感受野覆盖整场）→ 第 T 帧低分辨率整场 (B,1,gy,gx)，全局 mu/scale 归一化单位。
    训练时用真值块平均监督（辅助 loss），同时上采样到 patch 当作条件通道（背景场）。
    """

    def __init__(self, frames=12, in_ch=3, chans=(64, 128, 256), gin_shape=(88, 120)):
        super().__init__()
        gy, gx = gin_shape
        assert gy % 8 == 0 and gx % 8 == 0
        self.gin_shape, self.frames = tuple(gin_shape), frames
        c0, c1, c2 = chans
        self.inp = nn.Conv2d(in_ch * frames, c0, 3, padding=1)
        self.e0 = _ResBlock(c0, c0)
        self.d1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1); self.e1 = _ResBlock(c1, c1)
        self.d2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1); self.e2 = _ResBlock(c2, c2)
        self.d3 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)
        self.mid = nn.Sequential(_ResBlock(c2, c2), _ResBlock(c2, c2))
        self.u3 = _ResBlock(c2 * 2, c2)
        self.u2 = _ResBlock(c2 + c1, c1)
        self.u1 = _ResBlock(c1 + c0, c0)
        self.out = nn.Conv2d(c0, 1, 3, padding=1)

    def forward(self, Gx, return_features=False):
        B, T, C, gy, gx = Gx.shape
        assert T == self.frames and (gy, gx) == self.gin_shape, f"Gx {tuple(Gx.shape)}"
        h0 = self.e0(self.inp(Gx.reshape(B, T * C, gy, gx).float()))
        h1 = self.e1(self.d1(h0))
        h2 = self.e2(self.d2(h1))
        h3 = self.mid(self.d3(h2))
        up = lambda a, ref: F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        u = self.u3(torch.cat([up(h3, h2), h2], 1))
        u = self.u2(torch.cat([up(u, h1), h1], 1))
        u = self.u1(torch.cat([up(u, h0), h0], 1))
        features = F.silu(u)
        coarse = self.out(features)
        return (coarse, features) if return_features else coarse                                   # (B,1,gy,gx)


def sample_to_patch(coarse, pos, P):
    """把 (B,1,gy,gx) 粗场双线性采样到各自 patch 的 P×P 像素（可微）。

    pos (B,4) = [y0/H, x0/W, P/H, P/W]；像素 i 的整场坐标 (y0+i+0.5)/H，与粗格中心
    (j+0.5)/gy 在同一 [0,1] 坐标系（align_corners=False）。
    """
    B = coarse.shape[0]
    i = (torch.arange(P, device=coarse.device, dtype=torch.float32) + 0.5) / P
    yy = pos[:, 0, None] + i[None] * pos[:, 2, None]                # (B,P) ∈ [0,1]
    xx = pos[:, 1, None] + i[None] * pos[:, 3, None]
    gy_ = yy[:, :, None].expand(B, P, P)
    gx_ = xx[:, None, :].expand(B, P, P)
    grid = torch.stack([gx_ * 2 - 1, gy_ * 2 - 1], dim=-1)          # grid_sample 要 (x,y)
    return F.grid_sample(coarse.float(), grid, mode="bilinear", padding_mode="border",
                         align_corners=False)
