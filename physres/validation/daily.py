"""Project complete panels onto point, lagged, daily, area and front targets. Bootstrap by day."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.special import erf

from .context import LAT, RESULTS, ROOT, WORK, W, ar, read, save, source


def paired_days(rows, seed=20261229):
    gen = np.random.default_rng(seed)
    groups = [np.flatnonzero([int(r["block"]) == b for r in rows]) for b in range(4)]
    assert all(len(g) > 0 for g in groups)
    return np.concatenate([gen.choice(x, (4000, len(x))) for x in groups], axis=1)


def limits(x):
    x = np.asarray(x)
    if np.isfinite(x).sum() < 0.90 * len(x):
        return None, None
    return [float(q) for q in np.percentile(x[np.isfinite(x)], [2.5, 97.5])]


def boots():
    ix = paired_days([{"block": i // 9} for i in range(36)])
    return np.vstack([np.ones(36), np.repeat(np.eye(4), 9, axis=1), np.eye(36)[ix].sum(1)])


B = boots()


def bc(d, x=None):
    return np.bincount(d, x, minlength=9).astype("f8")


def records():
    return defaultdict(lambda: np.zeros((2, 9)))


def met(a, key, d, **vals):
    n = bc(d)
    for k, v in vals.items():
        a[key + "/" + k] += np.array((bc(d, v), n))


def ratio(a, key, d, x, y):
    a[key] += np.stack([bc(d, x), bc(d, y)])


def store(n, b, a):
    q = {k: v.tolist() for k, v in a.items()}
    save(WORK / f"day_{n}_{b}.json", q)


def load(n):
    d = [read(WORK / f"day_{n}_{b}.json") for b in range(4)]
    return {
        k: np.concatenate([m.get(k, np.zeros((2, 9))) for m in d], axis=1) for k in set().union(*d)
    }


def dist(d, k, A=B):
    a, b = (A @ d[k].T).T
    v = np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)
    if k.split("/")[-1] in ("RMSE", "vol", "SSR", "zRMS", "spread", "sd"):
        v = np.sqrt(v)
    return v


def ci(x):
    lo, h = limits(x[5:])
    return dict(value=float(x[0]), lo=lo, hi=h, **{f"b{i}": float(x[i + 1]) for i in range(4)})


def fmt(d, k, other=None, **kw):
    x = dist(d, k)
    r = dict(**kw, metric=k, denom=d[k][1].sum(), **ci(x))
    if other is not None:
        z = dist(other, k)
        r.update(ref_value=z[0], **{"delta_" + u: v for u, v in ci(x - z).items()})
    return r


def sliced(n, s=100000):
    for j in range(0, n, s):
        yield slice(j, min(j + s, n))


def chunks(b, key):
    if key == "pt":
        for sl in sliced(len(ar(b, "y")), 160000):
            yield sl, np.arange(sl.start, sl.stop, dtype="i4")[:, None], 1
    else:
        q = ar(b, key)
        for sl in sliced(len(q), min(145000, 2200000 // q.shape[1])):
            i = q[sl]
            if key == "warm":
                v = (i >= 0).reshape(-1, 2, 4)
                c = (v / v.sum(2, keepdims=True) * np.array([-1, 1])[None, :, None]).reshape(-1, 8)
                yield sl, i.clip(min=0), c
            else:
                yield sl, i, np.array([[-1.0, 1.0]]) if key.startswith("d") else 1 / i.shape[1]


def proj(z, i, c):
    if i.shape[1] == 1:
        return z[i[:, 0]].astype(float)
    if i.shape[1] == 2:
        return z[i[:, 1]].astype(float) - z[i[:, 0]]
    if np.isscalar(c):
        return z[i].mean(1, dtype=float)
    return np.einsum("ij...,ij->i...", z[i], c)


def dayix(i, key):
    return i[:, 4] if key == "warm" else i[:, -1]


def ncrps(e, s):
    v = e / s
    return e * erf(v / np.sqrt(2)) + s * (
        np.sqrt(2 / np.pi) * np.exp(-0.5 * v * v) - 1 / np.sqrt(np.pi)
    )


def emp(x, y):
    # The second score is valid only for independent, uncentered draws.
    if x.ndim != 2 or x.shape[1] < 2 or y.shape != (len(x),):
        raise ValueError("Expected [N,K>=2] and [N]")
    k = x.shape[1]
    first = np.abs(x - y[:, None]).mean(1)
    half = np.sort(x, axis=1) @ (np.arange(k, dtype=float) * 2 + 1 - k) / k**2
    return first - half, first - half * k / (k - 1)


def brier(p, y, k=8):
    bs = (p - y) ** 2
    return bs, bs - p * (1 - p) / (k - 1)


def vario(x, y):
    u = np.abs(x)
    v = np.abs(y)
    return dict(VS1=(u.mean(1) - v) ** 2, VS05=(np.sqrt(u).mean(1) - np.sqrt(v)) ** 2)


def group(b):
    return source(b, "support")


def frontxy(a, i, dx):
    z = a[i].astype(float)
    return (z[:, 2] - z[:, 1]) / dx.reshape((-1,) + (1,) * (z.ndim - 2)), (
        z[:, 4] - z[:, 3]
    ) / 4.4478


def dxs(flat, i):
    return 4.4478 * np.cos(np.deg2rad(LAT[flat[i[:, 0]] // W]))


def alpha(p):
    return np.minimum((p * 10).astype(int), 9)


def rel(stats, name, d, p, y):
    j = d.astype(int) * 10 + alpha(p)
    for z, k in ((None, "n"), (p, "sum"), (y, "obs")):
        stats[name + "/" + k] += np.bincount(j, z, minlength=90).reshape(9, 10)


def relstat():
    return defaultdict(lambda: np.zeros((9, 10)))


def relwrite(b, name, stats):
    save(WORK / f"rel_{name}_{b}.json", {k: v.tolist() for k, v in stats.items()})


def relrows(name):
    r = [read(WORK / f"rel_{name}_{b}.json") for b in range(4)]
    for key in sorted(set(k[:-2] for d in r for k in d if k.endswith("/n"))):
        levels = []
        for col in ("n", "sum", "obs"):
            z = np.array([d.get(key + "/" + col, np.zeros((9, 10))) for d in r]).sum(1)
            levels.append(np.vstack([z.sum(0), z]))
        for block, (n, p, y) in zip(["pool", 0, 1, 2, 3], zip(*levels)):
            if n.sum() == 0:
                continue
            base = y.sum() / n.sum()
            p = p / n.clip(1)
            y = y / n.clip(1)
            rr = ((p - y) ** 2 * n).sum() / n.sum()
            rs = ((y - base) ** 2 * n).sum() / n.sum()
            for j in range(10):
                yield dict(
                    model=name,
                    group=key,
                    block=block,
                    bin=j,
                    n=n[j],
                    pred=p[j] if n[j] else None,
                    obs=y[j] if n[j] else None,
                    base=base,
                    reliability=rr,
                    resolution=rs,
                )


@lru_cache(None)
def ker(id_):
    if id_ == 0:
        return [(1.0, 0.0, np.eye(1))]
    if id_ == 1:
        a = read(ROOT / "statistics.json")
        y, x = np.indices((64, 64))
        return [(1.0, a["ar1"], np.exp(-0.5 * (x * x + y * y) / a["length"] ** 2))]
    w, _, _, ps, pl = read(RESULTS / "B2_train_kernel_fit.json")["exponential"]["params"]
    d = np.load(WORK / "kernels.npz")
    return [(w, ps, d["ks"][:64, :64]), (1 - w, pl, d["kl"][:64, :64])]


def rho(r, y=0, x=0, h=0):
    if r == 0:
        return ((np.asarray(x) == 0) & (np.asarray(y) == 0) & (np.asarray(h) == 0)) * 1.0
    return sum(w * ph**h * mat[y, x] for w, ph, mat in ker(r))


@lru_cache(None)
def corr(r, n):
    y, x = np.indices((n, n)).reshape(2, -1)
    return rho(r, np.abs(y[:, None] - y), np.abs(x[:, None] - x))


def variance(r, key, sc, c, t=None):
    if key == "pt":
        return sc[:, 0] ** 2
    z = sc * c
    v = (z * z).sum(1)
    if r == 0:
        return v
    if key == "warm":
        for j in range(1, 8):
            v += 2 * z[:, j] * (rho(r, h=np.abs(t[:, j, None] - t[:, :j])) * z[:, :j]).sum(1)
        return v
    if key.startswith("a"):
        return ((z @ corr(r, int(key[1:]))) * z).sum(1)
    return v + 2 * z[:, 0] * z[:, 1] * (
        rho(r, h=int(key[1:])) if key.startswith("d") else rho(r, x=2)
    )


def gcov(s, r, dx):
    a, b, c, d = s[:, 1:].T
    return np.stack(
        (
            (a * a + b * b - 2 * a * b * rho(r, x=2)) / dx**2,
            (c * c + d * d - 2 * c * d * rho(r, y=2)) / 4.4478**2,
            (b - a) * (d - c) * rho(r, x=1, y=1) / (dx * 4.4478),
        ),
        1,
    )


def rotate(x, y, cov):
    a, b, u = cov.T
    t = 0.5 * np.arctan2(2 * u, a - b)
    co, si = np.cos(t)[:, None], np.sin(t)[:, None]
    delta = np.hypot(a - b, 2 * u)
    return (
        co * x + si * y,
        co * y - si * x,
        np.sqrt(0.5 * (a + b + delta)),
        np.sqrt(0.5 * (a + b - delta)),
    )


def exceed(x, y, cov, scale=1):
    tau = threshold()
    from . import native as mix

    a, b, s, t = rotate(x, y, cov)
    assert (t > 0).all()
    # Integrate in principal axes with adaptive quadrature order.
    n = len(x)
    p = np.empty(n)
    order = (
        np.ceil(
            np.maximum(24.0, np.maximum(9 * tau / s, 10 * tau / np.sqrt(s * t))) * scale / 8
        ).astype(int)
        * 8
    )
    for nodes in np.unique(order):
        j = np.flatnonzero(order == nodes)
        if x.shape[1] == 1:
            p[j] = mix.exceed(
                np.broadcast_to(a[j], (len(j), 8)),
                np.broadcast_to(b[j], (len(j), 8)),
                s[j],
                t[j],
                tau,
                int(nodes),
            )
        else:
            p[j] = np.mean(
                [
                    mix.exceed(a[j, i : i + 8], b[j, i : i + 8], s[j], t[j], tau, int(nodes))
                    for i in range(0, x.shape[1], 8)
                ],
                0,
            )
    assert np.isfinite(p).all() and p.min() > -1e-5 and p.max() < 1 + 1e-5, (p.min(), p.max())
    return p.clip(0, 1)


@lru_cache(None)
def threshold():
    return float(read(ROOT / "statistics.json")["tau90_C_km"])
