"""Correlated Gaussian and mixture laws. U6m matches the full covariance of U7."""

import numpy as np
from scipy.special import ndtri

from .context import RESULTS, ROOT, WORK, ar, info, out, read, runpool, save
from .daily import (
    dxs,
    exceed,
    frontxy,
    gcov,
    group,
    met,
    proj,
    records,
    rel,
    relstat,
    relwrite,
    sliced,
    store,
    threshold,
    variance,
)


def methods():
    return [
        ("M5a", q)
        for q in [
            "U7",
            "U8+",
            "U8-old",
            "Old-corr",
            "U0",
            "U1",
            "U2",
            "U2star",
            "U3",
            "U4",
            "U5",
            "U6",
            "U6m",
            "Raw",
            "StaticPatch",
        ]
    ] + [("M5b", q) for q in ["U7", "U8+", "U6m", "U2star"]]


def uid(m, z):
    return m + "_" + z


ZQ = ndtri((np.arange(8) + 0.5) / 8)
ZQ /= np.sqrt(np.mean(ZQ * ZQ))


class Law:
    def __init__(self, b, m, z):
        self.b = b
        self.m = m
        self.z = z
        self.uid = uid(m, z)
        self.param = p = read(RESULTS / f"B3_parameters_{m}_{b}.json")
        assert p["outer"] == b and b not in p["train"]
        self.c = p["c"]
        self.s = ar(b, "sd")
        self.mu = ar(b, "mu")
        self.base = ar(b, "B1" + m + "-4")
        self.g = 1.0 if z == "U4" else p["gamma"]
        self.r = 0 if z in ("U0", "U8-old") else 1 if z in ("U1", "U5") else 2
        self.x = ar(b, "M5b" if z in ("U8-old", "Old-corr") else m)
        if z in ("U0", "U1", "U2", "U3", "U8-old", "Old-corr"):
            self.base = self.mu
        if z == "U3":
            self.rank = ar(b, "rank" + m)
        if z in ("U8-old", "Old-corr"):
            self.param = read(ROOT / "statistics.json")["legacy"][b]
            self.c = 1.0
            assert self.param["tag"] == "M5b" and b not in self.param["train"]
        if z in ("Raw", "StaticPatch"):
            self.base = self.x.mean(1, dtype=float)
            if z == "StaticPatch":
                self.extra = read(RESULTS / f"static_{m}_{b}.json")["extra"]

    def params(self, i):
        z = self.z
        s = self.s[i].astype("f8") * self.c
        if z in ("U0", "U1", "U2", "U2star"):
            return None, [s], True
        if z == "U3":
            return s[..., None] * ZQ[self.rank[i]], [], False
        x = self.x[i].astype(float)
        x -= x.mean(-1, keepdims=True)
        if z == "Raw":
            return x, [], False
        if z == "StaticPatch":
            return None, [np.sqrt(x.var(-1, ddof=1) + self.extra)], True
        if z in ("U8-old", "U8+", "Old-corr"):
            return self.param["a"] * x, [self.param["b"] * s], False
        v = np.mean(x * x, -1)
        alpha = v / (v + 0.0009)
        g = self.g
        u = x * (s * np.sqrt(g / (v + 0.0009)))[..., None]
        if z in ("U4", "U5", "U6"):
            return u, [s * np.sqrt(g * (1 - alpha)), s * np.sqrt(1 - g)], True
        assert z in ("U7", "U6m")
        return u, [s * np.sqrt(1 - g * alpha)], z == "U6m" or g == 0

    def front(self, i, dx):
        x, ss, gauss = self.params(i)
        a, b = frontxy(self.base, i, dx)
        mu = a[:, None]
        mv = b[:, None]
        cov = sum(gcov(s, self.r, dx) for s in ss) if ss else None
        if x is not None:
            u = (x[:, 2] - x[:, 1]) / dx[:, None]
            v = (x[:, 4] - x[:, 3]) / 4.4478
            if gauss:
                cov += np.column_stack([(u * u).mean(1), (v * v).mean(1), (u * v).mean(1)])
            else:
                mu = mu + u
                mv = mv + v
        return mu, mv, cov

    def linear(self, key, i, c, t):
        x, ss, gauss = self.params(i)
        mean = proj(self.base, i, c)
        var = sum(variance(self.r, key, s, c, t) for s in ss)
        u = None
        if x is not None:
            if x.shape[1] == 1:
                q = x[:, 0]
            elif x.shape[1] == 2:
                q = x[:, 1] - x[:, 0]
            elif key == "warm":
                q = np.einsum("ijk,ij->ik", x, c)
            else:
                q = x.mean(1)
            if gauss:
                var += (q * q).mean(1)
            else:
                u = q
        return mean, u, np.sqrt(var) if ss else None


def frontjob(job):
    tau = threshold()
    b, m, z = job
    name = uid(m, z)
    if z in ["Raw", "StaticPatch"]:
        return
    if (WORK / f"okfront_{name}_{b}.json").exists():
        return
    law = Law(b, m, z)
    y = ar(b, "y")
    d = group(b)
    flat = ar(b, "flat")
    ii = ar(b, "fr")
    a = records()
    r = relstat()
    mx = 0.0
    pp = out(b, "pf" + name, len(ii), "f8")
    for sl in sliced(len(ii), 80000):
        i = ii[sl]
        day = d["day"][i[:, 0]]
        dx = dxs(flat, i)
        yy = np.hypot(*frontxy(y, i, dx)) >= tau
        x, v, g = law.front(i, dx)
        if g is None:
            p = (np.hypot(x, v) >= tau).mean(1)
        else:
            p = exceed(x, v, g)
            j = np.r_[
                0 : len(i) : 401, np.argmin(g[:, 0]), np.argmin(g[:, 1]), np.argmax(abs(g[:, 2]))
            ]
            mx = max(mx, float(np.max(np.abs(p[j] - exceed(x[j], v[j], g[j], 2.5)))))
        pp[sl] = p
        met(a, "front", day, p=p, obs=yy, BS=(p - yy) ** 2)
        rel(r, "front", day, p, yy)
    pp.flush()
    assert mx < 1e-5, mx
    store("F" + name, b, a)
    relwrite(b, "F" + name, r)
    save(WORK / f"okfront_{name}_{b}.json", dict(err=mx, n=len(ii)))
    print(b, name, mx)


def prep():
    for b in range(4):
        m = "M5a"
        n = 0
        tot = 0
        for q in range(4):
            if b == q:
                continue
            x = ar(q, m)
            y = ar(q, "y")
            n += len(x)
            for s in sliced(len(x)):
                u = x[s].astype("f8")
                tot += ((u.mean(1) - y[s]) ** 2 - u.var(1, ddof=1)).sum()
        save(RESULTS / f"static_{m}_{b}.json", dict(extra=max(0.0, tot / n), n=n, outer=b))


def run():
    prep()
    jobs = [(b, m, z) for m, z in methods() if z not in ("Raw", "StaticPatch") for b in range(4)]
    runpool(frontjob, jobs, 30)
    values = [read(WORK / f"okfront_{uid(m, z)}_{b}.json")["err"] for b, m, z in jobs]
    info("front", passed=True, max_quad_error=max(values), individual=values)
