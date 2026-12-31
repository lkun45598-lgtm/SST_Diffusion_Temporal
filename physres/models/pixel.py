"""Gather native, unfilled observations around a list of pixels."""

import torch

CUTS = (0, 1, 2, 4, 8, 12)
WIDTHS = (1, 3, 9)
OBS = len(CUTS) - 1
GROUPS = OBS + 2
SIZE = GROUPS * len(WIDTHS) * 5


def native_stats(y, v):
    """Inputs [12,H,W] from newest to oldest. Missing values never enter statistics."""
    if y.size(0) != 12 or v.shape != y.shape:
        raise ValueError("Twelve hourly observations and masks required.")
    y = y.float().masked_fill(~v, 0.0)
    out = []
    for i, j in zip(CUTS[:-1], CUTS[1:]):
        data = y[i:j]
        out.append(
            torch.stack([v[i:j].sum(0, dtype=torch.float32), data.sum(0), data.square().sum(0)])
        )
    for k in (1, 6):
        valid = v[0] & v[k]
        diff = (y[0] - y[k]).masked_fill(~valid, 0.0)
        out.append(torch.stack([valid, diff, diff.square()]))
    return torch.stack(out)
