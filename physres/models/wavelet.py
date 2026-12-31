"""Haar wavelet packets and factorized spatial / causal temporal attention."""

import torch
from torch import nn
from torch.nn import functional as F


def pad8(z):
    h, w = z.shape[-2:]
    # Native SCS requires the specified even token lattice (88,120).
    if (h, w) == (701, 951):
        return F.pad(z, (0, 9, 0, 3), mode="reflect")
    return F.pad(z, (0, -w % 8, 0, -h % 8), mode="reflect")


def haar(z):
    a, b, c, d = z.unbind(2)
    return (
        torch.stack([(a + b) + (c + d), (a - b) + (c - d), (a + b) - (c + d), (a - b) - (c - d)], 2)
        * 0.5
    )


def wpt2(x):
    leading = x.shape[:-3]
    x = x.flatten(0, -4) if leading else x[None]
    for _ in range(2):
        x = haar(F.pixel_unshuffle(x, 2).unflatten(1, (-1, 4))).flatten(1, 2)
    return x.reshape(*leading, *x.shape[-3:])


def iwpt2(x):
    leading = x.shape[:-3]
    x = x.flatten(0, -4) if leading else x[None]
    for _ in range(2):
        x = F.pixel_shuffle(haar(x.unflatten(1, (-1, 4))).flatten(1, 2), 2)
    return x.reshape(*leading, *x.shape[-3:])


def rope_grid(h, w, d, dev):
    if d % 4:
        raise ValueError("Head dimension must be divisible by 4")
    iy, ix = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    freq = 10000 ** (-torch.arange(d // 4, device=dev).float() / (d // 4))
    angle = torch.cat([ix.reshape(-1, 1) * freq, iy.reshape(-1, 1) * freq], -1)
    return angle.cos(), angle.sin()


def rotate(z, grid):
    c, s = (r.to(z.dtype) for r in grid)
    a, b = z.chunk(2, -1)
    return torch.cat([a * c - b * s, a * s + b * c], -1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, rope=None, causal=False, mask=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4).unbind()
        if rope is not None:
            q, k = rotate(q, rope), rotate(k, rope)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.out(z.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.space = Attention(dim, heads)
        self.time = Attention(dim, heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.mod = nn.Linear(dim, 9 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, context, rope, source_mask, local):
        b, t, h, w, d = x.shape
        scale, shift, gate, ts, tb, tg, fs, fb, fg = self.mod(context).chunk(9, -1)

        def norm(x, s, a):
            return F.layer_norm(x, (d,), eps=1.0e-6) * (1 + s) + a

        z = norm(x, scale, shift)
        if local:
            if h % local or w % local or source_mask is not None:
                raise ValueError("Local window must tile the grid. Use dense sources.")
            z = z.reshape(b * t, h // local, local, w // local, local, d).transpose(2, 3)
            z = self.space(z.reshape(-1, local * local, d), rope)
            z = z.reshape(b * t, h // local, w // local, local, local, d).transpose(2, 3)
        else:
            z = self.space(z.reshape(b * t, h * w, d), rope, mask=source_mask)
        x = x + gate * z.reshape_as(x)
        z = norm(x, ts, tb).permute(0, 2, 3, 1, 4).reshape(b * h * w, t, d)
        z = self.time(z, causal=True).reshape(b, h, w, t, d).permute(0, 3, 1, 2, 4)
        x = x + tg * z
        return x + fg * self.mlp(norm(x, fs, fb))


def cache_context():
    from torch.utils.checkpoint import create_selective_checkpoint_contexts

    # Reuse these expensive exact forward tensors on checkpoint replay.
    return create_selective_checkpoint_contexts(
        [
            torch.ops.aten._scaled_dot_product_flash_attention.default,
            torch.ops.aten._scaled_dot_product_efficient_attention.default,
        ]
    )
