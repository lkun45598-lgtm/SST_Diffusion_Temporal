"""PhysSpatial over native ocean cells with multi-resolution, causal summaries."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..protocol import H, W
from . import pixel, query
from .query import AGES


def kernels():
    age = torch.tensor(AGES, dtype=torch.float32)
    cuts = (0, 1, 2, 4, 8, 12, 24, 48, 72, 120, 192, 336)
    filters = [(age >= i) & (age < j) for i, j in zip(cuts, cuts[1:])]
    filters += [(age > 0) * torch.exp(-age / h) for h in (4, 16, 48, 120)]
    filters += [
        (age > 3) * torch.exp(-age / 58 + 1.8 * torch.cos((age - offset) * math.pi / 12))
        for offset in (0, 6, 12, 18)
    ]
    raw = torch.stack(filters).float()
    return raw[:, :, None, None]


def zero(op):
    nn.init.zeros_(op.weight)
    nn.init.zeros_(op.bias)
    return op


def interpolate(x, yx):
    h, w = x.shape[-2:]
    # x is on 4-cell supports centered at u=1.5,5.5,... of the padded observation grid.
    gy = (yx[..., 0].float() + 0.5) / (2.0 * h) - 1.0
    gx = (yx[..., 1].float() + 0.5) / (2.0 * w) - 1.0
    pos = torch.stack([gx, gy], -1).unsqueeze(1)
    return F.grid_sample(x.float(), pos, padding_mode="border", align_corners=False)[
        :, :, 0
    ].transpose(1, 2)


def pick(x, yx):
    return x[..., yx[:, 0], yx[:, 1]]


def pool4(x):
    return F.pad(F.avg_pool2d(x, 4, 4, ceil_mode=True, divisor_override=16), (0, 2, 0, 0))


def local_features(stat, yx):
    # Separable sums keep memory bounded for native 9 x 9 windows.
    y = torch.arange(H, device=stat.device)[:, None]
    x = torch.arange(W, device=stat.device)[None, :]
    z = torch.cat([stat, stat[:, :1] * y, stat[:, :1] * x], 1).flatten(0, 1)
    feats = []
    for width in pixel.WIDTHS:
        u = z
        if width > 1:
            r = width // 2
            u = F.avg_pool2d(u, (1, width), 1, (0, r), divisor_override=1)
            u = F.avg_pool2d(u, (width, 1), 1, (r, 0), divisor_override=1)
        n, t, q, v, w = pick(u, yx).T.reshape(len(yx), pixel.GROUPS, 5).unbind(-1)
        d = n.clamp_min(1.0)
        m = t / d
        sd = (q / d - m.square()).clamp_min(0.0).sqrt()
        dy = (v - n * yx[:, :1]) / d / width
        dx = (w - n * yx[:, 1:]) / d / width
        feats.append(torch.stack([m, n.log1p(), sd, dy, dx], -1))
    return torch.stack(feats, 1).flatten(1)


def double_size(x):
    # Exact half-pixel bilinear 2x interpolation with a deterministic backward pass.
    x = x.float()
    for dim in (-1, -2):
        prev = torch.cat([x.narrow(dim, 0, 1), x.narrow(dim, 0, x.size(dim) - 1)], dim)
        nex = torch.cat([x.narrow(dim, 1, x.size(dim) - 1), x.narrow(dim, x.size(dim) - 1, 1)], dim)
        a = dim % 4
        x = torch.stack([torch.lerp(x, prev, 0.25), torch.lerp(x, nex, 0.25)], a + 1).flatten(
            a, a + 1
        )
    return x


def sample(state, yx):
    if not torch.is_grad_enabled():
        return interpolate(state, yx[None].expand(len(state), -1, -1))
    # Avoid the nondeterministic CUDA grid_sample backward.
    t = (yx.float() + 0.5) * 0.25 - 0.5
    y, x = t.unbind(1)
    fy, fx = y.floor(), x.floor()
    a, b = (y - fy)[None, :, None], (x - fx)[None, :, None]
    s = state.flatten(2).transpose(1, 2)

    def corner(i, j):
        idx = (fy.long() + i).clamp(0, 175) * 240 + (fx.long() + j).clamp(0, 239)
        return s.index_select(1, idx)

    return torch.lerp(
        torch.lerp(corner(0, 0), corner(0, 1), b), torch.lerp(corner(1, 0), corner(1, 1), b), a
    )


class PhysSpatial(nn.Module):
    levels = (16, 8, 4, 2, 1)

    def __init__(self, arm):
        super().__init__()
        assert arm in ("A", "B")
        self.arm = arm
        self.register_buffer("basis", kernels())
        assert self.basis.shape == (19, 116, 1, 1)
        self.recent = nn.Sequential(nn.Conv2d(144, 48, 1), nn.SiLU(), nn.Conv2d(48, 16, 1))
        self.blocks = nn.ModuleList()
        self.heads = nn.ModuleList()
        for i in range(5):
            cin = 20 + 16 + 19 * 3 + 1 + (48 if i else 0)
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(cin, 48, 1),
                    nn.SiLU(),
                    nn.Conv2d(48, 48, 3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(48, 48, 3, padding=1),
                    nn.SiLU(),
                )
            )
            self.heads.append(zero(nn.Conv2d(48, 21, 1)))
        self.decoder = nn.Sequential(
            nn.Linear(48 + 1 + 19 + pixel.SIZE + query.CHANNELS * 7, 256),
            nn.SiLU(),
            nn.Linear(256, 144),
            nn.SiLU(),
            nn.Linear(144, 96),
            nn.SiLU(),
            zero(nn.Linear(96, 18)),
        )
        self.smooth = zero(nn.Conv2d(2, 1, 3, padding=1))
        assert 480000 <= sum(p.numel() for p in self.parameters()) <= 650000

    def encode(self, ag, aux):
        total, mass = ag.unbind(1)
        with torch.autocast("cuda", enabled=False):
            var = total.square() / mass.clamp_min(1 / 16.0)
            stats = F.conv2d(torch.cat([total, mass, var], 0), self.basis)
        if self.arm == "A":
            aux = torch.cat([aux[:, :8], torch.zeros_like(aux[:, 8:19]), aux[:, 19:]], 1)
        hourly = self.recent(
            torch.cat([total[:, :72], mass[:, :72]], 1).contiguous(
                memory_format=torch.channels_last
            )
        )
        sums, weights, _ = stats.chunk(3, 0)
        baseline = sums[:, 14:15].sum((2, 3), keepdim=True) / weights[:, 14:15].sum(
            (2, 3), keepdim=True
        ).clamp_min(1.0e-4)
        parent = state = None
        for idx, k in enumerate(self.levels):

            def pool(x):
                return F.avg_pool2d(x, k, k) if k > 1 else x

            t, n, q = pool(stats).chunk(3, 0)
            ok = n > 1.0e-5
            ref = baseline.expand(-1, -1, *n.shape[-2:]) if idx == 0 else double_size(parent)
            val = t / n.clamp_min(1.0e-5)
            delta = (val - ref).clamp(-7, 7).masked_fill(~ok, 0.0)
            sd = (q / n.clamp_min(1.0e-5) - val.square()).clamp(0, 16).sqrt()
            counts = torch.log1p(n * (k * k * 16))
            inp = [pool(aux), pool(hourly), delta, counts / 6, sd, ref / 3]
            if idx:
                inp.append(double_size(state))
            state = self.blocks[idx](
                torch.cat(inp, 1).contiguous(memory_format=torch.channels_last)
            )
            head = self.heads[idx](state).float()
            logits = (head[:, 2:] + 0.33 * counts.clamp_max(3) - 1.9).masked_fill(~ok, -1.0e4)
            alpha = torch.cat([head[:, :1] + (3.4 if idx else 0.0), logits], 1).softmax(1)
            parent = (
                ref
                + (alpha[:, 1:] * delta).sum(1, keepdim=True)
                + (0.65, 0.45, 0.32, 0.22, 0.15)[idx] * head[:, 1:2]
            )
        return torch.cat([parent, state.float()], 1)

    def forward(self, wet, yx, inputs, at=None):
        ag, aux, geo, local, x = inputs
        if self.arm == "A":
            geo = torch.cat([geo[:, :, :8], torch.zeros_like(geo[:, :, 8:])], 2)
        state = self.encode(ag, aux)
        f = sample(state, yx)
        ref = f[:, :, :1]
        m, logn, sd, dy, dx = local.view(*local.shape[:2], 3, 7, 5).unbind(-1)
        ok = logn[:, :, :, :5] > 0
        anomaly = (m[:, :, :, :5] - ref.unsqueeze(-1)).clamp(-6, 6).masked_fill(~ok, 0.0)
        centered = torch.cat([anomaly, m[:, :, :, 5:].clamp(-4, 4)], 3)
        norms = torch.stack([centered, logn / 5, sd.clamp(0, 4), dy, dx], -1).flatten(2)
        output = self.decoder(torch.cat([f[:, :, 1:], ref / 3.0, geo, norms, x], 2)).float()
        logits = (output[:, :, 3:] + 0.25 * logn[:, :, :, :5].flatten(2)).masked_fill(
            ~ok.flatten(2), -1.0e4
        )
        alpha = torch.cat([output[:, :, :1] + 4.0, logits], 2).softmax(2)
        center = (
            ref[:, :, 0] + (alpha[:, :, 1:] * anomaly.flatten(2)).sum(2) + 0.16 * output[:, :, 1]
        )
        sigma = 0.10 + F.softplus(output[:, :, 2])
        ids = yx[:, 0] * W + yx[:, 1]
        dense = center.new_zeros(len(ag), 2, H * W).index_copy(
            2, ids, torch.stack([center, sigma], 1)
        )
        dense = dense.view(-1, 2, H, W)
        smooth = self.smooth(torch.stack([dense[:, 0], wet.expand(len(ag), H, W)], 1))
        mu = dense[:, 0] + smooth[:, 0].float() * wet
        z = torch.stack([mu, dense[:, 1]], 1)
        return z if at is None else pick(z, at).transpose(1, 2)


def loss(pred, labels):
    mu, sig = pred.unbind(-1)
    obs, valid = labels.unbind(-1)
    err = mu - obs
    joint = valid[0] * valid[1:]
    weight = torch.cat([valid[:1], joint])
    denom = torch.cat([weight[:1].sum(1).clamp_min(1.0), joint.sum(1).clamp_min(64.0)])
    r = torch.cat([err[:1], err[:1] - err[1:]])
    terms = (weight * (0.6 * r.square() + 0.4 * torch.sqrt(r.square() + 0.04))).sum(1) / denom
    nll = ((0.5 * (err[0] / sig[0]).square() + sig[0].log()) * valid[0]).sum() / denom[0]
    value = terms[0] + terms[1] + 0.5 * terms[2] + 0.015 * nll
    rmse = ((weight * r.square()).sum(1) / weight.sum(1).clamp_min(1.0)).sqrt()
    return value, rmse, nll


@torch.no_grad()
def frame(anomaly, visible, wet, geometry, meteorology):
    """Build a single full-basin observation frame without using hidden targets.

    Histories have shape [116,H,W] in query.AGES order. The two feature matrices
    follow full grid row order, including land, with 8 and 11 channels respectively.
    """
    if anomaly.shape != (len(AGES), H, W) or visible.shape != anomaly.shape:
        raise ValueError("Expected 116 lags on the 701 by 951 native grid")
    if wet.shape != (H, W) or wet.dtype != torch.bool or visible.dtype != torch.bool:
        raise ValueError("Ocean and visibility masks must be boolean")
    yx = torch.nonzero(wet)
    visible = visible & wet
    anomaly = anomaly.float().masked_fill(~visible, 0.0)
    ag = pool4(torch.stack([anomaly, visible.float()]))
    field = torch.cat((geometry, meteorology, wet.reshape(-1, 1)), 1)
    coarse = pool4(field.T.reshape(20, H, W).contiguous())
    geo = field[yx[:, 0] * W + yx[:, 1], :19]
    details = local_features(pixel.native_stats(anomaly[:12], visible[:12]), yx)
    x = query.query_features(anomaly, visible, yx)
    # Preserve all seven spatial levels and all 13 bins / 9 same-cell pairs.
    q = x[:, :, :65].view(-1, 7, 13, 5)
    q[:, :, :, 0].clamp_(-8, 8).div_(3.0)
    q[:, :, :, 1].div_(6.0)
    q[:, :, :, 2].clamp_max_(4.0)
    r = x[:, :, 65:].view(-1, 7, 9, 3)
    r[:, :, :, 0].clamp_(-4, 4)
    r[:, :, :, 1].div_(6.0)
    r[:, :, :, 2].clamp_max_(4.0)

    return yx, tuple(m.unsqueeze(0) for m in (ag, coarse, geo, details, x.flatten(1)))


@torch.inference_mode()
def combine(predictions, climatology, wet):
    """Average seed predictions, including within- and between-seed variance."""
    if not len(predictions):
        raise ValueError("At least one prediction required")
    mean, scale = torch.stack(tuple(predictions)).unbind(2)
    mean = mean + climatology * wet
    return mean.mean(0), (scale.square().mean(0) + mean.var(0, unbiased=False)).sqrt()
