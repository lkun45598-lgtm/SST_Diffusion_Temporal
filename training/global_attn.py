"""T4：全局 token → SongUNet 中间层的 Cross-Attention 注入。

  Query  ：patch 某分辨率层的特征 (B·T, C, h, w) 中**第 T 帧**的 h·w 个位置，
           加 patch 在整场里的 2D 位置编码（与全局 token 同一坐标系 sincos_2d）；
  Key/Val：GlobalBranch 输出的 N 个全局 token (B, N, D)；
  观测感知：attention logit 加 log(cov + eps) 偏置——观测覆盖低的全局格子权重自动降低，
           但不屏蔽（完全缺失的格子仍可被看到，靠位置编码与全局结构）；
  输出投影**零初始化**：挂上后、训练前网络与原 SongUNet 逐位一致。

只改第 T 帧：前 T-1 帧只作条件、不计损，注入只作用于被重建的那一帧，省算力，也避免
把全局信息（来自第 T 帧及之前）塞进过去帧——过去帧的特征再经因果 adapter 流向第 T 帧
不会引入未来信息，但没有必要。

挂法同 TemporalAdapter：forward hook 接在 UNetBlock 输出之后，不改 vendor/edm 源码。
全局 token 每次前向由 GlobalContext 设置（net.global_ctx.set(...)），hook 从中读取。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .global_branch import sincos_2d


class GlobalContext:
    """一次前向内共享：全局 token、覆盖率、patch 位置、B、T。"""

    def __init__(self):
        self.clear()

    def clear(self):
        self.tokens = self.cov = self.pos = None
        self.B, self.T = 1, 1

    def set(self, tokens, cov, pos, B, T):
        self.tokens, self.cov, self.pos = tokens, cov, pos
        self.B, self.T = int(B), int(T)


def patch_query_yx(pos, h, w):
    """pos (B,4)=[y0/H, x0/W, P/H, P/W] → (B, h·w, 2)：特征图每个位置的中心在整场里的归一化坐标。"""
    B = pos.shape[0]
    iy = (torch.arange(h, device=pos.device, dtype=torch.float32) + 0.5) / h
    ix = (torch.arange(w, device=pos.device, dtype=torch.float32) + 0.5) / w
    gy, gx = torch.meshgrid(iy, ix, indexing="ij")                      # (h,w) ∈ (0,1) patch 内
    y = pos[:, 0, None, None] + gy[None] * pos[:, 2, None, None]
    x = pos[:, 1, None, None] + gx[None] * pos[:, 3, None, None]
    return torch.stack([y, x], dim=-1).reshape(B, h * w, 2)


class GlobalCrossAttn(nn.Module):
    def __init__(self, channels, ctx, token_dim=256, heads=4, cov_eps=0.02):
        super().__init__()
        assert channels % heads == 0 and channels % 4 == 0
        self.ctx, self.heads, self.cov_eps = ctx, heads, cov_eps
        self.norm_q = nn.GroupNorm(32 if channels % 32 == 0 else 1, channels)
        self.norm_kv = nn.LayerNorm(token_dim)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(token_dim, channels)
        self.v = nn.Linear(token_dim, channels)
        self.out = nn.Linear(channels, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        c = self.ctx
        if c.tokens is None:
            return x                                   # 未提供全局 token：恒等（旧模型/单帧）
        B, T = c.B, c.T
        Bt, C, h, w = x.shape
        assert Bt == B * T, f"batch {Bt} 与 B·T={B}·{T} 不符"
        xt = x.reshape(B, T, C, h, w)[:, -1]           # 只取第 T 帧 (B,C,h,w)
        q_in = self.norm_q(xt).flatten(2).transpose(1, 2)                   # (B, hw, C)
        q_in = q_in + sincos_2d(patch_query_yx(c.pos, h, w), C).to(q_in.dtype)
        kv = self.norm_kv(c.tokens.to(q_in.dtype))                          # (B, N, D)
        H, d = self.heads, C // self.heads
        q = self.q(q_in).reshape(B, h * w, H, d).transpose(1, 2)            # (B,H,hw,d)
        k = self.k(kv).reshape(B, -1, H, d).transpose(1, 2)                 # (B,H,N,d)
        v = self.v(kv).reshape(B, -1, H, d).transpose(1, 2)
        bias = torch.log(c.cov.to(q.dtype) + self.cov_eps)[:, None, None, :]  # (B,1,1,N)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)         # (B,H,hw,d)
        o = self.out(o.transpose(1, 2).reshape(B, h * w, C))                # (B,hw,C)
        o = o.transpose(1, 2).reshape(B, C, h, w)
        y = x.reshape(B, T, C, h, w).clone()
        y[:, -1] = y[:, -1] + o.to(y.dtype)
        return y.reshape(Bt, C, h, w)


def attach_global_attn(net, blocks=("dec.32x32_in0",), token_dim=256, heads=4, verbose=True):
    """在指定 UNetBlock 之后挂 GlobalCrossAttn；返回新增参数量。

    blocks 用 "enc.名字" / "dec.名字"。名字不存在直接报错（不静默忽略）。
    若该块已挂 TemporalAdapter（hook 在先），cross-attn 的 hook 在其后执行。
    """
    ctx = GlobalContext()
    net.global_ctx = ctx
    added = 0
    for spec in blocks:
        part, name = spec.split(".", 1)
        mods = getattr(net.model, part)
        if name not in mods:
            raise ValueError(f"{spec} 不存在；{part} 可用 {sorted(mods.keys())}")
        block = mods[name]
        ga = GlobalCrossAttn(block.out_channels, ctx, token_dim=token_dim, heads=heads)
        block.add_module("global_attn", ga)
        block.register_forward_hook(lambda m, inp, out: m.global_attn(out))
        added += sum(p.numel() for p in ga.parameters())
        if verbose:
            print(f"  global cross-attn @ {spec}  C={block.out_channels}", flush=True)
    if verbose:
        print(f"global cross-attn 新增参数 {added/1e6:.2f} M", flush=True)
    return added


def attach_global(net, blocks=("dec.32x32_in0",), gin_shape=(88, 120), token_dim=256, heads=4,
                  verbose=True):
    """一次挂上全局分支 + cross-attn；返回新增参数量。"""
    from .global_branch import GlobalBranch
    net.global_branch = GlobalBranch(out_dim=token_dim, gin_shape=gin_shape)
    added = sum(p.numel() for p in net.global_branch.parameters())
    if verbose:
        print(f"global branch 参数 {added/1e6:.2f} M，token {net.global_branch.tok_shape}", flush=True)
    return added + attach_global_attn(net, blocks=blocks, token_dim=token_dim, heads=heads,
                                      verbose=verbose)
