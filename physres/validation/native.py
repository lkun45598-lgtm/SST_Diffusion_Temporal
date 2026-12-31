"""Double precision mixture CRPS, CDF, quantiles and projected gradient probabilities."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from numpy.ctypeslib import ndpointer

from .context import WORK


@lru_cache(None)
def lib():
    lib = ct.CDLL(str(WORK / "mixtures.so"))
    lib.forecast.argtypes = (
        [ct.c_long, ct.c_int, ct.c_double, ct.c_double] + [ct.c_void_p] * 4 + [ct.c_int]
    )
    lib.quantiles.argtypes = [ct.c_long, ct.c_int] + [ct.c_void_p] * 3
    lib.forecast.restype = lib.quantiles.restype = None
    vector = ndpointer(dtype="float64", flags="C_CONTIGUOUS")
    lib.front.argtypes = [ct.c_long] + [vector] * 4 + [ct.c_int] + [vector] * 4 + [ct.c_int]
    lib.front.restype = None
    return lib


def mixp(u, e, s, a=1, b=1, flags=0):
    if (
        u.ndim != 2
        or e.shape != (len(u),)
        or s.shape != e.shape
        or not 0 < u.shape[1] <= 32
        or not np.all(s > 0)
        or b <= 0
    ):
        raise ValueError("Invalid mixture dimensions or scale")
    out = np.empty((len(e), 4))
    v = [np.ascontiguousarray(q, "f8") for q in (u, e, s, out)]
    lib().forecast(len(e), u.shape[1], a, b, *[q.ctypes.data for q in v], flags)
    assert np.isfinite(out).all()
    return out


def bounds(u, s):
    if u.ndim != 2 or s.shape != (len(u),) or not 0 < u.shape[1] <= 32 or not np.all(s > 0):
        raise ValueError("Invalid mixture quantiles")
    dest = np.empty((len(s), 4))
    v = [np.ascontiguousarray(q, "f8") for q in (u, s, dest)]
    lib().quantiles(len(s), u.shape[1], *[q.ctypes.data for q in v])
    return dest


def exceed(x, y, sx, sy, tau, nodes=32, ncpu=1):
    if (
        x.shape != y.shape
        or x.shape != (len(sx), 8)
        or sx.shape != sy.shape
        or sx.shape != (len(x),)
    ):
        raise ValueError("Expected two [N,8] means and two [N] scales")
    if not len(x):
        return np.empty(0)
    assert min(sx.min(), sy.min()) > 0
    from scipy.special import roots_legendre

    t, w = roots_legendre(nodes)
    gx = tau * np.sin(t * np.pi / 2)
    gy = tau * np.cos(t * np.pi / 2)
    gw = gy * w * (np.pi / 4) / np.sqrt(2 * np.pi)
    dest = np.empty(len(x))
    lib().front(
        len(x),
        *[np.ascontiguousarray(z, "f8") for z in (x, y, sx, sy)],
        nodes,
        gx,
        gy,
        gw,
        dest,
        ncpu,
    )
    return dest
