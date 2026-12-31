"""Match local distributions exactly, then test spatial and temporal rank permutations."""

import numpy as np
from scipy.special import ndtri

from .context import RESULTS, TARGETS, WORK, H, W, ar, info, out, runpool, table
from .daily import (
    chunks,
    dayix,
    dxs,
    emp,
    fmt,
    frontxy,
    group,
    load,
    met,
    proj,
    records,
    sliced,
    store,
    threshold,
    vario,
)
from .fair_bridge import struct

arms = ["Indep", "M2", "M2+", "M5a", "M5b", "M5a-TimeShuffle", "M5a-SpaceShuffle"]


def ranks(x, g):
    if x.ndim != 2 or x.shape[1] != 8:
        raise ValueError("Expected eight ensemble members per row")
    j = np.argsort(x, axis=1, kind="stable")
    xx = np.take_along_axis(x, j, 1)
    tie = (np.diff(xx, axis=1) == 0).any(1)
    if tie.any():
        seed = g.random((int(tie.sum()), 8))
        j[tie] = np.lexsort((seed, x[tie]), axis=1)
    v = np.empty(x.shape, "u1")
    np.put_along_axis(v, j, np.arange(8, dtype="u1")[None, :], 1)
    return v


def ec(job):
    tau = threshold()
    b, m = job
    n = len(ar(b, "y"))
    t, flat, y, mu, sd = [ar(b, key) for key in ("t", "flat", "y", "mu", "sd")]
    source = m.split("-")[0]
    if m != "Indep":
        raw = ar(b, source)
    g = np.random.default_rng([12386, b])
    rng = np.random.default_rng([98168, b])
    shuf = np.random.default_rng([45678, b])
    if "Time" in m:
        perm = shuf.random((192, 8)).argsort(1)
    if "Space" in m:
        perm = shuf.random((H * W, 8)).argsort(1)
    z = ndtri((np.arange(8) + 0.5) / 8)
    z /= np.sqrt(np.mean(z * z))
    x = np.empty((n, 8))
    v = out(b, "rank" + m, (n, 8), "u1") if m in ("M5a", "M5b") else np.empty((n, 8), "u1")
    for sl in sliced(n):
        v[sl] = ranks(raw[sl], g) if m != "Indep" else g.random((len(t[sl]), 8)).argsort(1)
        if "-" in m:
            v[sl] = np.take_along_axis(v[sl], perm[(t if "Time" in m else flat)[sl]], 1)
    d = group(b)
    for pool in ["Q", "R"]:
        name = "ECC" + pool + "_" + m
        if (WORK / f"day_{name}_{b}.json").exists():
            continue
        a = records()
        for sl in sliced(n):
            z0 = z if pool == "Q" else np.sort(rng.standard_normal((len(t[sl]), 8)), 1)
            q = mu[sl, None] + sd[sl, None] * z0
            x[sl] = np.take_along_axis(q, v[sl], axis=1)
            assert np.array_equal(np.sort(x[sl], axis=1), q)
            val = q.mean(1) - y[sl]
            met(a, "pt", d["day"][sl], RMSE=val * val, CRPS=emp(q, y[sl])[0])
        for key in TARGETS[1:]:
            for sl, i, c in chunks(b, key):
                j = dayix(i, key)
                day = d["day"][j]
                xx = proj(x, i, c)
                yy = proj(y, i, c)
                u = dict(CRPS=emp(xx, yy)[0])
                if key == "warm":
                    u.update(BS=((xx >= 1).mean(1) - (yy >= 1)) ** 2)
                if key.startswith("d"):
                    u.update(**vario(xx, yy))
                met(a, key, day, **u)
        fr = ar(b, "fr")
        for sl in sliced(len(fr)):
            i = fr[sl]
            day = d["day"][i[:, 0]]
            dx = dxs(flat, i)
            for j, k in ((1, 2), (3, 4)):
                met(
                    a,
                    "space",
                    day,
                    **vario(x[i[:, j]] - x[i[:, k]], y[i[:, j]].astype(float) - y[i[:, k]]),
                )
            met(
                a,
                "front",
                day,
                BS=(
                    (np.hypot(*frontxy(x, i, dx)) >= tau).mean(1)
                    - (np.hypot(*frontxy(y, i, dx)) >= tau)
                )
                ** 2,
            )
        a.update(struct(b, x, None, (3, 5, 13)))
        store(name, b, a)
        print(name, b)


def finish():
    rows = []
    for pool in ("Q", "R"):
        data = {m: load("ECC" + pool + "_" + m) for m in arms}
        for m, a in data.items():
            for k in ("pt/RMSE", "pt/CRPS"):
                assert np.array_equal(a[k], data["M2+"][k])
            for ref in ["M2+", "M5a", "M5b"]:
                for k in sorted(a):
                    rows.append(fmt(a, k, data[ref], pool=pool, model=m, reference=ref))
    table(RESULTS / "A2_ecc_attribution.csv", rows)
    info(
        "ecc_attribution",
        passed=True,
        site_pool="bitwise equal sorted; Q unit population variance; R same normals by seed; fixed seeded tiebreak",
        projection="QL5 deterministic by construction, support L disjoint",
        fair=False,
    )


def run():
    runpool(
        ec,
        [
            (b, m)
            for m in arms
            for b in (0, 2, 1, 3)
            if not (WORK / f"day_ECCR_{m}_{b}.json").exists()
        ],
        16,
    )
    finish()
