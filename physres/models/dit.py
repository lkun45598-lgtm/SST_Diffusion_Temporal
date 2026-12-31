"""WPT2 residual denoiser, training objective and 24-step projected Heun sampler."""

import math

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .wavelet import Block, cache_context, iwpt2, pad8, rope_grid, wpt2


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class NoTime(nn.Module):
    def forward(self, z, causal=True):
        return torch.zeros_like(z)


class PhysResDiT(nn.Module):
    def __init__(self, arm="M5a", keep=1):
        super().__init__()
        assert arm in ("M5a", "M5b", "M4", "M3")
        self.arm = arm
        self.keep = keep
        self.down = nn.Conv2d(13 * 16, 384, 3, stride=2, padding=1)
        self.skip = nn.Sequential(
            nn.Conv2d(13 * 16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1)
        )
        self.hf_gate = nn.Linear(1, 64)
        self.cond = nn.Sequential(nn.Linear(14, 384), nn.SiLU(), nn.Linear(384, 384), nn.SiLU())
        self.blocks = nn.ModuleList(Block(384, 6, 4) for _ in range(10))
        self.norm = nn.LayerNorm(384)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(384, 64, 3, padding=1),
            nn.SiLU(),
        )
        self.merge = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 16, 3, padding=1)
        )
        self.refine = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), zero(nn.Conv2d(16, 1, 3, padding=1))
        )
        if arm == "M3":
            for block in self.blocks:
                block.time = NoTime()
        for key, t in zip(("c", "s"), rope_grid(88, 120, 64, "cpu")):
            self.register_buffer(key, t, persistent=False)

    def forward(self, noisy, sigma, condition, source=None):
        assert source is None
        b, t, h, w = noisy.shape
        c, met = condition
        assert (
            (h, w) == (701, 951)
            and c.shape == (b, t, 12, h, w)
            and met.shape == (b, t, 13, 88, 120)
        )
        sig = sigma.float().reshape(-1, 1, 1, 1)
        cin = torch.rsqrt(1 + sig.square())
        noise = 0.25 * sig.log()
        x = noisy.float().reshape(b * t, 1, h, w)
        z = pad8(torch.cat([x * cin, c.flatten(0, 1)], dim=1))
        e = z[:, 3:4]
        packets = wpt2(z)
        hi = self.skip(packets) * self.hf_gate(noise.flatten(1)).sigmoid()[:, :, None, None]
        a = self.down(packets).permute(0, 2, 3, 1).reshape(b, t, 88, 120, 384)
        token_met = met.permute(0, 1, 3, 4, 2)
        ct = self.cond(
            torch.cat([token_met, noise.view(b, t, 1, 1, 1).expand(b, t, 88, 120, 1)], dim=-1)
        )
        rope = self.c.to(a.dtype), self.s.to(a.dtype)
        # Require the dense exact flash implementation. No key packing and no L mask.
        for i, block in enumerate(self.blocks):
            args = (a, ct, rope, None, 0)
            if torch.is_grad_enabled() and i >= self.keep:
                a = checkpoint(
                    block,
                    *args,
                    use_reentrant=False,
                    context_fn=cache_context,
                    preserve_rng_state=False,
                )
            else:
                a = block(*args)
        low = self.up(self.norm(a).reshape(-1, 88, 120, 384).permute(0, 3, 1, 2))
        u = iwpt2(self.merge(torch.cat([low, hi], dim=1)).float())
        raw = (u + self.refine(torch.cat([u * e, z[:, 2:3], e], dim=1)).float()) * e
        return ((x / (1 + sig.square()) + sig * cin * raw[:, :, :h, :w]) * e[:, :, :h, :w]).reshape(
            b, t, h, w
        )


def flash():
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION])


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def draw(step, seed):
    # Per optimizer step, independent of rank, microbatch, resume and loader order.
    g = torch.Generator().manual_seed(seed + step * 104729)
    s = float(
        torch.exp(torch.randn((), generator=g, dtype=torch.float64) * 1.1 - 1.2).clamp(0.005, 40)
    )
    anchor = bool(torch.rand((), generator=g) < 0.5)
    return s, anchor


def pattern(s, anchor, device):
    return torch.tensor(
        [[0.005 if anchor and k < 2 else s for k in range(6)]], device=device, dtype=torch.float32
    )


def losses(pred, truth, L, sig, anchor):
    # Reductions are fp32. L is separate from all conditioning.
    err = pred.float() - truth.float()
    lv = sig.float()[:, :, None, None]
    w = lv.clamp_min(0.05).square().reciprocal()
    base = ((1 + lv.square().reciprocal()) * err.square() * L).sum() / L.sum().clamp_min(1)
    gn = gd = 0
    for axis in (-1, -2):
        for j in (1, 2):

            def ends(a):
                n = a.size(axis) - j
                return a.narrow(axis, 0, n), a.narrow(axis, j, n)

            i, k = ends(L)
            p, q = ends(err)
            take = i & k
            gn = gn + ((p - q).square() * w * take).sum()
            gd = gd + take.sum()
    grad = gn / gd.clamp_min(64)
    # Only pairs of generated frames. Even sigma == .005 never reopens the anchor seam.
    start = 2 if anchor else 0
    mask = L[:, start + 1 :] & L[:, start:-1]
    dt = err[:, start + 1 :] - err[:, start:-1]
    temporal = (dt.square() * mask * w[:, start + 1 :]).sum() / mask.sum().clamp_min(64)
    return base + 0.20 * grad + 0.15 * temporal, torch.stack(
        [base, grad, temporal, L.sum(), gd, mask.sum()]
    ).detach()


def project(x, s, y, w, eps):
    return torch.where((w > 0.75) | ((w > 0.25) & (s > 0.35)), y + eps * s, x)


def levels(dev):
    t = torch.linspace(0, 1, 24, dtype=torch.float64, device=dev)
    z = (40 ** (1 / 7) + t * (0.005 ** (1 / 7) - 40 ** (1 / 7))) ** 7
    return torch.cat([z.float(), z.new_zeros(1).float()])


@torch.inference_mode()
def sample(model, condition, seed, prev=None):
    c, _ = condition
    y, w, e = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    if y.ndim != 4 or y.shape[1] != 6:
        raise ValueError("Expected six frames per sampling window")
    if prev is not None and prev.shape != y[:, :2].shape:
        raise ValueError("Expected two matching residual anchors")
    eps = torch.randn(
        y.shape, generator=torch.Generator(device=y.device).manual_seed(int(seed)), device=y.device
    )
    grid = levels(y.device)
    anchored = prev is not None

    def project_all(x, s):
        v = project(x, s, y, w, eps)
        if anchored:
            v[:, :2] = project(prev + eps[:, :2] * 0.005, 0.005, y[:, :2], w[:, :2], eps[:, :2])
        return v * e

    def derivative(x, s):
        sig = s.expand(y.shape[0], 6).clone()
        if anchored:
            sig[:, :2] = 0.005
        if y.is_cuda:
            with amp(), flash():
                clean = model(x, sig, condition)
        else:
            clean = model(x, sig, condition)
        return (x - clean) / sig[:, :, None, None]

    x = project_all(eps * grid[0], grid[0])
    for i in range(24):
        s, u = grid[i], grid[i + 1]
        d1 = derivative(x, s)
        proposal = project_all(x + (u - s) * d1, u)
        if i < 23:
            d2 = derivative(proposal, u)
            x = project_all(x + 0.5 * (u - s) * (d1 + d2), u)
        else:
            x = proposal
    if anchored:
        x[:, :2] = prev
    return x


def lr(step):
    assert 1 <= step <= 16000
    if step <= 1000:
        return 1.5e-4 * step / 1000
    return 1.5e-5 + 0.5 * (1.5e-4 - 1.5e-5) * (1 + math.cos(math.pi * (step - 1000) / 15000))


def step_batch(net, grid, payload, sig, anchor, gen_seed):
    batch, em = payload
    c, hidden, r, x = grid.training_inputs(
        batch, em, weather=getattr(net, "module", net).arm != "M4"
    )
    noise = torch.randn(
        x.shape, device=x.device, generator=torch.Generator(device=x.device).manual_seed(gen_seed)
    )
    z = (x + noise * sig[:, :, None, None]) * grid.wet
    if z.is_cuda:
        with amp(), flash():
            pred = net(z, sig, c)
    else:
        pred = net(z, sig, c)
    return losses(pred, r, hidden, sig, anchor)


@torch.inference_mode()
def roll(model, windows, residual_scale, member, block, seed=20261229):
    """Yield four new SST fields per six-frame window; reset between independent blocks.

    Each item is (condition, mean) from Grid.condition. The first window starts
    after 72 warm-up frames. Its first two generated frames are not scored.
    """
    if residual_scale <= 0 or member < 0 or block not in range(4):
        raise ValueError("Invalid residual scale, member or block")
    previous = None
    for window, (condition, mean) in enumerate(windows):
        start = 72 + 4 * window
        draw_seed = seed + 1_000_000 + member * 10_000 + block * 1000 + start
        residual = sample(model, condition, draw_seed, previous)
        previous = residual[:, -2:].clone()
        yield mean[:, 2:] + residual_scale * residual[:, 2:]
