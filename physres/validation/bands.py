"""Normalized convolution at coastlines; keep all three frequency bands before fitting."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from .context import ar, out, source, wetmask


@lru_cache(None)
def masks():
    wet = wetmask()
    s = [
        tuple(
            r
            * np.sqrt(2 * np.log(2))
            / (2 * np.pi * np.array([2.2239, 2.2239 * np.cos(22 * np.pi / 180)]))
        )
        for r in (32, 10)
    ]
    return wet, s, [gaussian_filter(wet.astype(float), v, mode="constant")[wet] for v in s]


def decompose(u, vis):
    wet, s, f = masks()
    x = np.zeros_like(wet, dtype="f8")
    x[wet] = np.where(vis, 0, u)
    a, b = [gaussian_filter(x, v, mode="constant")[wet] / d for v, d in zip(s, f)]
    r = np.stack([a, b - a, u - b], 1)
    r[vis] = 0.0
    assert np.max(np.abs(r.sum(1) - np.where(vis, 0, u))) < 1e-10
    return r


def compute(job):
    b, m = job
    x = source(b, m)
    mu = source(b, "mu")
    q = source(b, "quality")
    y = source(b, "truth")
    bands = out(b, "bands" + m, (len(ar(b, "y")), 3), "f8")
    p = 0
    for t in range(192):
        residual = x[t].mean(1, dtype=float) - mu[t]
        r = decompose(residual, q[t] == 5)
        keep = np.isfinite(y[t])
        bands[p : p + keep.sum()] = r[keep]
        p += keep.sum()
    bands.flush()
    np.testing.assert_allclose(
        bands.sum(1) + ar(b, "mu"), ar(b, m).mean(1, dtype=float), rtol=0, atol=1e-6
    )
