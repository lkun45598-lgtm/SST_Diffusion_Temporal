"""Evaluate pre-specified trajectory regimes using training-only quantiles."""

import numpy as np

from .context import MODELS, RESULTS, ROOT, ar, info, out, read, runpool, table
from .daily import (
    chunks,
    emp,
    fmt,
    group,
    load,
    met,
    proj,
    records,
    rel,
    relrows,
    relstat,
    relwrite,
    sliced,
    store,
    vario,
)


def classify(b):
    n = len(ar(b, "y"))
    idx = ar(b, "idx").reshape(192, -1)
    t = ar(b, "t")
    ft = ar(b, "flat")
    y = ar(b, "y")
    v = out(b, "regime", (n, 4), "u1")
    v[:] = 0
    near = ar(b, "near")
    age = group(b)["age"]
    for j, h in enumerate([1, 3, 6, 12]):
        q = read(ROOT / "statistics.json")["thresholds"][str(h)]
        pairs = ar(b, "d" + str(h))
        for sl in sliced(len(pairs), 300000):
            left, r = pairs[sl].T
            e = np.round(y[r].astype(float) - y[left], 4)
            v[r, j] = (
                (e >= q["q90"]).astype("u1")
                + 2 * (e <= q["q10"])
                + 4 * (np.abs(e) <= q["median_abs"])
                + 16 * (age[r] > 24)
                + 32 * near[r]
            )
    med = read(ROOT / "statistics.json")["thresholds"]["3"]["median_abs"]
    pairs = ar(b, "d6")
    for sl in sliced(len(pairs)):
        left, r = pairs[sl].T
        mid = idx[t[r] - 3, ft[r]]
        a = np.round(y[mid].astype(float) - y[left], 4)
        p = np.round(y[r].astype(float) - y[mid], 4)
        sel = (mid >= 0) & (a * p < 0) & (np.abs(a) > med) & (np.abs(p) > med)
        v[r[sel]] |= 8
    v.flush()


def trajectory(job):
    b, m = job
    y = ar(b, "y")
    x = ar(b, m)
    d = group(b)
    v = ar(b, "regime")
    mean = ar(b, "mu") if m in MODELS[:3] else x.mean(1, dtype="f8")
    a = records()
    g = relstat()
    for z, key in enumerate(("d1", "d3", "d6", "d12", "warm")):
        for sl, i, c in chunks(b, key):
            jj = i.max(1)
            day = d["day"][jj]
            reg = v[jj, z if z < 4 else 2]
            yy = proj(y, i, c)
            xx = proj(x, i, c)
            e = proj(mean, i, c) - yy
            vals = dict(bias=e, RMSE=e**2, CRPS=emp(xx, yy)[0], **vario(xx, yy))
            if key != "warm":
                q = read(ROOT / "statistics.json")["thresholds"][key[1:]]
                truth = (np.round(yy, 4) >= q["q90"]) | (np.round(yy, 4) <= q["q10"])
                p = ((xx >= q["q90"]) | (xx <= q["q10"])).mean(1)
                vals.update(BS=(p - truth) ** 2)
            for k, regime in enumerate(
                ["rise", "fall", "stable", "reversal", "long", "reacquire", "all"]
            ):
                sel = (reg & (1 << k)) > 0 if k < 6 else np.ones_like(day, bool)
                tag = key + "/" + regime
                met(a, tag, day[sel], **{u: j[sel] for u, j in vals.items()})
                if key != "warm":
                    rel(g, tag, day[sel], p[sel], truth[sel])
                    s = sel & (np.abs(yy) > 0.00005)
                    met(a, tag, day[s], direction=(yy[s] * (yy[s] + e[s]) > 0))
    store("A4" + m, b, a)
    relwrite(b, "A4" + m, g)
    print(m, b)


def finish():
    rels = [q for m in MODELS for q in relrows("A4" + m)]
    table(RESULTS / "A4_resolution.csv", rels)
    res = {(r["model"], r["group"]): r["resolution"] for r in rels if r["block"] == "pool"}
    base = load("A4M1")
    rows = []
    for m in MODELS:
        a = load("A4" + m)
        for k in sorted(a):
            rows.append(
                fmt(
                    a,
                    k,
                    base,
                    model=m,
                    reference="M1",
                    resolution=res.get(("A4" + m, k.rsplit("/", 1)[0]))
                    if k.endswith("/BS")
                    else None,
                )
            )
    table(RESULTS / "A4_trajectory_regimes.csv", rows)
    info(
        "trajectory_regimes",
        passed=True,
        regimes=read(ROOT / "statistics.json")["thresholds"],
        direction="nonzero truth, strict correct sign",
        strong="either tail inclusive",
        warm="condition on 6h state at final afternoon retrieval",
        reacquire="previously missing retrieval now visible within 4 cells Euclidean",
        reversal="two consecutive opposite 3h signed increments exceeding training median absolute",
        overlap=True,
    )


def run():
    runpool(classify, range(4), 4)
    runpool(trajectory, [(b, m) for m in MODELS for b in range(4)], 12)
    finish()
