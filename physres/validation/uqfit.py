"""Nested UQ fits. Tune on a fixed subsample, verify the NLL constraint on all three fit blocks."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, ndtr

from .context import DIFFUSION, RESULTS, TARGETS, ar, info, runpool, save
from .daily import corr, ncrps, proj, sliced, variance
from .native import bounds, mixp


def cal(b):
    y = ar(b, "y")
    mu = ar(b, "mu")
    sig = ar(b, "sd")
    z = (mu.astype(float) - y) / sig
    return np.array([len(y), z @ z, np.log(sig.astype(float)).sum()])


def training(b, q, m, c, key):
    x = ar(q, m)
    s = ar(q, "sd")
    mu = ar(q, "mu")
    w = ar(q, "inner" + m + str(b))
    y = ar(q, "y")
    rng = np.random.default_rng([20261231, q, TARGETS.index(key) if key in TARGETS else 20])
    if key == "pt":
        i = rng.choice(len(y), int(len(y) * 0.004), replace=False)[:, None]
        cf = 1
    else:
        rows = ar(q, "fr" if key == "sp" else key)
        v = np.sort(
            rng.choice(
                len(rows), len(rows) if key == "a16" else int(len(rows) * 0.0007), replace=False
            )
        )
        i = rows[v]
        cf = 1 / 256 if key == "a16" else np.array([[-1.0, 1.0]])
        if key == "sp":
            i = np.concatenate((i[:, 1:3], i[:, 3:5]))
    if not len(i):
        raise ValueError(f"Insufficient support for {key} in development block {q}")
    d = x[i].astype(float)
    d -= d.mean(2, keepdims=True)
    f = s[i].astype(float) * c
    v = (d * d).mean(2)
    alpha = v / (v + 0.03**2)
    u = d / np.sqrt(v[:, :, None] + 0.03**2)

    def project(z):
        return (z * (np.broadcast_to(cf, i.shape)[:, :, None])).sum(1)

    e = proj(w, i, cf) - proj(y, i, cf)
    e0 = proj(mu, i, cf) - proj(y, i, cf)
    sig = np.sqrt(variance(2, key, f, cf))
    s0 = ncrps(e0, sig)
    up = project(f[:, :, None] * u)
    vals = []
    for gam in gammas:
        sg = np.sqrt(variance(2, key, f * np.sqrt(1 - gam * alpha), cf))
        vals.append(mixp(up, e, sg, np.sqrt(gam))[:, 0].sum())
    return (
        project(d),
        e,
        sig,
        s0.sum(),
        np.array(vals),
        float((0.5 * (e0 / sig) ** 2 + np.log(sig) + 0.9189385332046727).sum()),
    )


gammas = [0.0, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]


def tune(job):
    b, m = job
    inner = [j for j in range(4) if j != b]
    n, sq, logs = sum(cal(j) for j in inner)
    c = float(np.sqrt(sq / n))
    u0 = 0.5 * np.log(2 * np.pi * np.e) + np.log(c) + logs / n
    keys = ["pt", "d1", "d6", "sp", "a16"]
    items = []
    vp = []
    for key in keys:
        pack = [training(b, j, m, c, key) for j in inner]
        if key == "pt":
            target = sum(v[5] for v in pack) / sum(len(v[1]) for v in pack)
        den = sum(v[3] for v in pack)
        vp.append(sum(v[4] for v in pack) / den)
        items.append((*[np.concatenate([v[i] for v in pack]) for i in range(3)], den))
    gi = int(np.argmin(np.mean(vp, 0)))
    gamma = gammas[gi]

    def obj(z):
        a, h = z
        return np.mean([mixp(u, e, s, a, h)[:, 0].sum() / den for u, e, s, den in items])

    def cons(z):
        u, e, s, _ = items[0]
        return target - mixp(u, e, s, *z, flags=3)[:, 1].mean()

    def full(z):
        total = 0.0
        for q in inner:
            x = ar(q, m)
            sd = ar(q, "sd")
            f = ar(q, "inner" + m + str(b))
            y = ar(q, "y")
            for sl in sliced(len(x), 250000):
                u = x[sl].astype(float)
                u -= u.mean(1, keepdims=True)
                total += mixp(u, f[sl] - y[sl], sd[sl].astype(float) * c, *z, flags=3)[:, 1].sum()
        return total / n

    def solve(margin):
        return minimize(
            obj,
            [0.45, 0.90],
            method="SLSQP",
            bounds=[(0, 3), (0.05, 3.0)],
            constraints={"type": "ineq", "fun": lambda z: cons(z) - margin},
            options={"ftol": 1.0e-6, "maxiter": 25},
        )

    z = solve(0.0)
    nll = full(z.x)
    if not z.success or nll > u0:
        z = solve(max(0.00010, nll - u0 + cons(z.x) + 0.00010))
        nll = full(z.x)
    if nll > u0:
        from scipy.optimize import brentq

        base = np.array(
            [
                0.0,
                np.sqrt(
                    sum(
                        np.square(
                            (ar(q, "inner" + m + str(b)) - ar(q, "y")) / (c * ar(q, "sd"))
                        ).sum()
                        for q in inner
                    )
                    / n
                ),
            ]
        )
        assert full(base) <= u0
        coef = brentq(lambda a: full(a * z.x + (1 - a) * base) - u0 + 1e-7, 0, 1, xtol=2e-5)
        z.x = coef * z.x + (1 - coef) * base
        nll = full(z.x)
    assert nll <= u0 + 1e-7 and z.success, (nll, u0, z)
    print("tuned", b, m, c, gamma, z.x, nll, u0)
    save(
        RESULTS / f"B3_parameters_{m}_{b}.json",
        dict(
            outer=b,
            train=inner,
            c=c,
            gamma=gamma,
            a=z.x[0],
            b=z.x[1],
            nll=nll,
            u0=u0,
            objective=obj(z.x),
            gammas=gammas,
            gamma_loss=np.asarray(vp).tolist(),
            tasks=keys,
            n=int(n),
            training_sizes=[len(z[0]) for z in items],
            vp="matched U5/6/7 grid",
            slsqp=str(z.message),
            nll_support="all 3 training blocks, nested held-out B1 predictions",
        ),
    )


def unit():
    rng = np.random.default_rng(31)
    n = 96
    s = rng.uniform(0.05, 2, n)
    x = rng.standard_normal((n, 8)) * rng.uniform(0.003, 1, (n, 1))
    x -= x.mean(1, keepdims=True)
    v = (x * x).mean(1)
    u = x / np.sqrt(v[:, None] + 0.0009)
    alpha = (u * u).mean(1)
    k = corr(2, 10)[:n, :n]
    mu = rng.normal(size=n)
    errs = []
    eig = []
    delta = []
    for g in [0, 0.1, 0.5, 0.75, 1.0]:
        centers = mu[:, None] + np.sqrt(g) * s[:, None] * u
        r = s * np.sqrt(1 - g * alpha)
        cov = np.cov(centers, bias=True) + k * np.outer(r, r)
        h = np.sqrt(1 - alpha)
        spec = np.outer(s, s) * (g * ((u @ u.T / 8) + k * np.outer(h, h)) + (1 - g) * k)
        hm = np.sqrt(1 - g * alpha)
        matched = np.outer(s, s) * (g * u @ u.T / 8 + k * np.outer(hm, hm))
        errs += [
            float(abs(centers.mean(1) - mu).max()),
            float(abs(cov.diagonal() - s * s).max()),
            float(abs(cov - matched).max()),
        ]
        if g == 0:
            errs.append(float(abs(cov - k * np.outer(s, s)).max()))
        delta.append(float(abs(cov - spec).max()))
        eig.extend([float(np.linalg.eigvalsh(w).min()) for w in [spec, cov, matched]])
    out = mixp(x, mu, s, flags=1)

    def ab(u, s):
        return s * np.sqrt(2 / np.pi) * np.exp(-0.5 * (u / s) ** 2) + u * erf(u / (np.sqrt(2) * s))

    test = ab(mu[:, None] + x, s[:, None]).mean(1) - 0.5 * ab(
        x[:, :, None] - x[:, None, :], np.sqrt(2) * s[:, None, None]
    ).mean((1, 2))
    errs.append(float(np.max(abs(out[:, 0] - test))))
    assert max(errs) < 1e-10 and min(eig) > -1e-10
    qs = bounds(x, s)
    assert (
        abs(
            ndtr((qs[:, :, None] - x[:, None, :]) / s[:, None, None]).mean(2)
            - [0.05, 0.10, 0.90, 0.95]
        ).max()
        < 1e-7
    )
    info(
        "uq_math",
        passed=True,
        mean_var_cov_max=max(errs),
        max_raw_formula_discrepancy=delta,
        eigen_min=min(eig),
        note="U6 task interpolation differs from U7 if alpha varies. U6m matches U7 exactly. gamma=0 covariance U2, full law U2star with matched location.",
    )


def run():
    unit()
    runpool(tune, [(b, m) for m in DIFFUSION for b in range(4)], 8)
