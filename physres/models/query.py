"""Masked observation statistics for parallel queries on the native grid.

The inputs are anomalies in degrees Celsius with zero in unobserved cells. No
filled image or trained first-stage network is an input to this module.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

AGES = tuple(range(72)) + tuple(range(72, 336, 6))
# Array indices, not hours, above 72.
EDGES = (0, 1, 2, 4, 8, 12, 18, 24, 30, 48, 72, 80, 92, 116)
PAIRS = ((0, 1), (0, 3), (0, 6), (0, 12), (0, 24), (1, 2), (3, 9), (6, 12), (12, 36))
RADII = (1, 4, 12, 32, 80, 192, 512)
BINS = len(EDGES) - 1
CHANNELS = 5 * BINS + 3 * len(PAIRS)


def geometry(yx, hour, doy):
    """Only the requested coordinates, season and solar phase are needed."""
    y, x = yx.float().unbind(-1)
    rad = math.pi / 180.0
    lat = (29 - 0.02 * y) * rad
    lon = 104 + 0.02 * x
    phase = (hour + lon / 15.0 - 12.0) * math.pi / 12.0
    year = phase * 0.0 + (doy - 79.0) * 2.0 * math.pi / 365.25
    decl = 0.4091 * year.sin()
    height = lat.sin() * decl.sin() + lat.cos() * decl.cos() * phase.cos()
    return torch.stack(
        [
            y / 350.0 - 1,
            x / 475.0 - 1,
            phase.sin(),
            phase.cos(),
            year.sin(),
            year.cos(),
            height,
            height.clamp_min(0),
        ],
        -1,
    )


def sufficient_statistics(values, visible):
    """Unnormalized sums. Hidden values are not used in any pair or moment."""
    if values.ndim != 3 or values.shape != visible.shape or values.size(0) != len(AGES):
        raise ValueError("Clocked observation history required.")
    y = values.float().masked_fill(~visible, 0)
    stats = []
    for i, j in zip(EDGES[:-1], EDGES[1:]):
        obs = y[i:j]
        stats.append(
            torch.stack([visible[i:j].sum(0, dtype=torch.float32), obs.sum(0), obs.square().sum(0)])
        )
    for i, j in PAIRS:
        joint = visible[i] & visible[j]
        change = (y[i] - y[j]).masked_fill(~joint, 0.0)
        stats.append(torch.stack([joint, change, change.square()]))
    block = torch.stack(stats)
    counts = block[:BINS, 0]
    h, w = y.shape[-2:]
    rows = torch.arange(h, device=y.device).float().view(1, h, 1) - (h - 1) * 0.5
    cols = torch.arange(w, device=y.device).float().view(1, 1, w) - (w - 1) * 0.5
    return torch.cat([block.flatten(0, 1), counts * rows, counts * cols])


def sample_tiles(x, yx, k):
    """Average at a spatial scale, interpolating sums and mass before division."""
    if k == 1:
        return x[:, yx[:, 0], yx[:, 1]].T
    r = k // 4
    pooled = (
        x[None] if k == 4 else F.avg_pool2d(x[None], r, r, ceil_mode=True, divisor_override=r * r)
    )
    nh, nw = pooled.shape[-2:]
    positions = (
        (yx.float() + 0.5) * yx.new_tensor([2.0 / (k * nh), 2.0 / (k * nw)], dtype=torch.float32)
        - 1.0
    ).flip(-1)
    # 'border' keeps ocean coverage interpretable along the northern and western edges.
    return F.grid_sample(
        pooled, positions[None, None], mode="bilinear", padding_mode="border", align_corners=False
    )[0, :, 0].T * (k * k)


def read_queries(x, yx):
    h, w = x.shape[-2:]
    y = yx[:, 0:1] - (h - 1) * 0.5
    col = yx[:, 1:2] - (w - 1) * 0.5
    layers = []
    n = BINS + len(PAIRS)
    small = F.avg_pool2d(x[None], 4, 4, ceil_mode=True, divisor_override=16)[0]
    for k in RADII:
        row = sample_tiles(x if k == 1 else small, yx, k)
        moments = row[:, : 3 * n].reshape(len(yx), n, 3)
        count = moments[..., 0].clamp_min(0.0)
        denom = count.clamp_min(1.0e-5)
        mean = moments[..., 1] / denom
        sd = (moments[..., 2] / denom - mean.square()).clamp_min(0.0).sqrt()
        pair = torch.stack([mean, torch.log1p(count), sd], -1)
        loc = denom[:, :BINS]
        dy = (row[:, 3 * n : 3 * n + BINS] / loc - y) / k
        dx = (row[:, 3 * n + BINS :] / loc - col) / k
        offset = torch.stack([dy, dx], -1).masked_fill((count[:, :BINS] <= 1.0e-5)[..., None], 0)
        levels = torch.cat([pair[:, :BINS], offset], -1).flatten(1)
        layers.append(torch.cat([levels, pair[:, BINS:].flatten(1)], 1))
    return torch.stack(layers, 1)


def query_features(values, visible, yx):
    return read_queries(sufficient_statistics(values, visible), yx)
