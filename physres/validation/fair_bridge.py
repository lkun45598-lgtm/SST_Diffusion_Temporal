"""Compare methods on identical support and distinguish ensemble means from members."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from .context import MODELS, RESULTS, WORK, H, W, ar, info, runpool, table
from .daily import dist, dxs, fmt, frontxy, group, load, records, store

scales = (1, 3, 5, 9, 13)


@lru_cache(None)
def boxfunc():
    lib = ct.CDLL(str(WORK / "box.so"))
    f = lib.fss
    f.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 2 + [ct.c_int] + [ct.c_void_p] * 2
    f.restype = None
    return f


def fss(loc, g, ws, shape=(H, W), binary=False):
    if (
        len(shape) != 2
        or min(shape) < 1
        or max(shape) > 8192
        or loc.ndim != 1
        or loc.dtype.kind not in "iu"
        or not len(ws)
        or any(int(w) != w or w < 1 or w > 8191 or w % 2 == 0 for w in ws)
        or g.size > 2**31 - 1
        or len(ws) * len(loc) > 2**31 - 1
        or len(loc) != len(g)
        or len(g) == 0
        or np.min(loc) < 0
        or np.max(loc) >= np.prod(shape)
        or g.ndim != 2
        or g.shape[1] < 2
    ):
        raise ValueError("Invalid FSS support")
    w = np.array(ws, dtype="i4")
    n, k = g.shape
    if binary:
        e = np.ascontiguousarray(g.T, "u1")
        mag = None
    else:
        m = max(1, round(0.1 * n))
        h = np.ascontiguousarray(g.T)
        threshold = np.partition(h, n - m, axis=1)[:, n - m, None]
        e = h > threshold
        eq = h == threshold
        for a in range(k):
            j = np.flatnonzero(eq[a])[: m - e[a].sum()]
            e[a, j] = True
        mag = (h * e).sum(1)
        e = e.view("u1")
    ij = np.ascontiguousarray(loc, dtype="i4")
    ans = np.zeros((k - 1, len(w), 2))
    boxfunc()(*shape, n, k, ij.ctypes.data, e.ctypes.data, len(w), w.ctypes.data, ans.ctypes.data)
    return ans, mag


def struct(b, x, mean=None, ws=scales):
    y, flat, t = [ar(b, j) for j in ("y", "flat", "t")]
    d = group(b)
    i = ar(b, "fr")
    vals = records()
    jt = np.searchsorted(t[i[:, 0]], np.arange(193))
    for hour in range(192):
        j = i[jt[hour] : jt[hour + 1]]
        if not len(j):
            continue
        day = d["day"][j[0, 0]]
        dx = dxs(flat, j)
        a = [v for v in (y, mean, x) if v is not None]
        g = np.column_stack([np.hypot(*frontxy(v, j, dx)) for v in a])
        ans, mag = fss(flat[j[:, 0]], g, ws)
        for label, sl in [("mean", slice(0, 1)), ("member", slice(int(mean is not None), None))]:
            if (label == "mean" and mean is None) or (label == "member" and x is None):
                continue
            vals[label + "/gradient"][:, day] += (mag[1:][sl].mean(), mag[0])
            for r, v in zip(ws, ans[sl].mean(0)):
                vals[label + "/FSS" + str(r)][:, day] += v
    return vals


def spectrum(b, z):
    y, flat = [ar(b, j) for j in ("y", "flat")]
    i = ar(b, "a32")
    f = np.fft.fftfreq(32)
    kk = np.hypot(f[:, None], f[None, :]) * 32
    dx = 2.2239 * np.cos(np.deg2rad(29 - 0.02 * (flat[i[:, 0]] // W + 15.5)))
    mag = np.hypot(f[None, :, None] / 2.2239, f[None, None, :] / dx[:, None, None])
    win = np.outer(np.hanning(32), np.hanning(32))

    def spec(x):
        q = x[i].reshape(len(i), 32, 32, -1).astype("f8")
        p = (
            np.abs(
                np.fft.fft2(
                    (q - q.mean((1, 2), keepdims=True)) * win[None, :, :, None], axes=(1, 2)
                )
            )
            ** 2
        )
        p = p.mean(-1)
        sm = p.sum(0)
        return np.r_[
            [sm[np.rint(kk) == j].sum() for j in range(1, 17)],
            [p[(mag > 0.10 + j * 0.02) & (mag <= 0.12 + j * 0.02)].sum() for j in range(6)],
        ]

    return np.stack((spec(y), spec(z)))


def specs(name, tag):
    power = sum(np.load(WORK / f"sp_{name}_{tag}_{b}.npy") for b in range(4))
    x = power[1]
    p = power[0]
    return dict(
        grid_slope=np.polyfit(np.log(np.arange(2, 9)), np.log(x[1:8]), 1)[0],
        km_slope=np.polyfit(np.log(np.arange(11, 22, 2)), np.log(x[16:]), 1)[0],
        km_energy=x[16:].sum() / p[16:].sum(),
        **{"shell" + str(j + 1): v for j, v in enumerate(x[:16])},
    )


def structrow(m, tag, v, pref=None):
    a = {k.split("/")[1]: dist(v, k)[0] for k in v if k.startswith(tag + "/")}
    return dict(model=m, field=tag, F1=a["FSS1"], **a, **specs(pref or m, tag))


def collect(job):
    b, m = job
    if m == "truth":
        np.save(WORK / f"sp_{m}_mean_{b}", spectrum(b, ar(b, "y")))
        return
    x = ar(b, m)
    mean = ar(b, "mu") if m in MODELS[:3] else (x if m == "M0" else x.mean(1, dtype=float))
    store("st" + m, b, struct(b, x, mean))
    for tag, arr in [("mean", mean), ("member", x)]:
        np.save(WORK / f"sp_{m}_{tag}_{b}", spectrum(b, arr))


def run():
    runpool(collect, [(b, m) for m in ["truth", "M0"] + MODELS for b in range(4)], 8)
    st = {m: load("st" + m) for m in ["M0"] + MODELS}
    rows = [structrow(m, tag, st[m]) for m in ["M0"] + MODELS for tag in ("mean", "member")]
    rows.append(dict(model="truth", field="ref", **specs("truth", "mean")))
    table(RESULTS / "A0_structure_mean_vs_member.csv", rows)
    a, b = [{**load("A1" + m), **st[m]} for m in ("M4", MODELS[-1])]
    np.testing.assert_array_equal(a["a4/RMSE"][1], b["a4/RMSE"][1])
    rows = [fmt(a, k, b, model="M4", reference=MODELS[-1]) for k in sorted(a)]
    table(RESULTS / "A0_fair_external_bridge.csv", rows)
    info(
        "fair_bridge",
        passed=True,
        pairs=4000,
        paired_unit="UTC+8 day within block, seed 20261229",
        sign="M4 minus DIRECT",
    )
