"""Analytic Gaussian and finite-ensemble scores, with a separate independent-member correction."""

import numpy as np
from scipy.special import ndtr

from .context import (
    MODELS,
    RESULTS,
    TARGETS,
    WORK,
    ar,
    info,
    out,
    read,
    runpool,
    save,
    table,
)
from .daily import (
    brier,
    chunks,
    dayix,
    dist,
    dxs,
    emp,
    exceed,
    fmt,
    frontxy,
    gcov,
    group,
    load,
    met,
    ncrps,
    proj,
    ratio,
    records,
    sliced,
    store,
    threshold,
    variance,
)


def score(job):
    tau = threshold()
    b, m = job
    y, mu, sd, t, flat = [ar(b, k) for k in ("y", "mu", "sd", "t", "flat")]
    d = group(b)
    analytic = m.startswith("G")
    if analytic:
        r = int(m[1:])
        mean = mu
    else:
        x = ar(b, m)
        K = x.shape[1]
        mean = mu if m in MODELS[:3] else x.mean(1, dtype="f8")
    a = records()
    for key in TARGETS:
        for sl, i, c in chunks(b, key):
            jj = dayix(i, key)
            day = d["day"][jj]
            yy = proj(y, i, c)
            e = proj(mean, i, c) - yy
            vals = dict(RMSE=e**2, bias=e)
            if analytic:
                s = np.sqrt(
                    variance(
                        r, key, sd[i].astype(float), c, t[i].astype(int) if key == "warm" else None
                    )
                )
                vals.update(CRPS=ncrps(e, s), spread=s**2)
                if key == "warm":
                    vals.update(BS=(ndtr((yy + e - 1) / s) - (yy >= 1)) ** 2)
                mom = (yy + e) ** 2 + s * s
            else:
                xx = proj(x, i, c)
                q, f = emp(xx, yy)
                vals.update(CRPS=q, FairCRPS=f, spread=xx.var(1, ddof=1))
                if key == "warm":
                    bs, fb = brier((xx >= 1).mean(1), yy >= 1, K)
                    vals.update(BS=bs, FairBS=fb)
                mom = (xx**2).mean(1)
            met(a, key, day, **vals)
            ratio(a, key + "/SSR", day, vals["spread"], e**2)
            if key.startswith("d"):
                ratio(a, key + "/vol", day, mom, yy**2)
            if key == "pt":
                sub = d["deep"][jj]
                met(a, "deep", day[sub], **{k: v[sub] for k, v in vals.items()})
    print(m, b, "linear complete")
    ii = ar(b, "fr")
    mx = 0.0
    if analytic:
        pp = out(b, "p" + m, len(ii), "f8")
    for sl in sliced(len(ii)):
        i = ii[sl]
        day = d["day"][i[:, 0]]
        dx = dxs(flat, i)
        yy = np.hypot(*frontxy(y, i, dx)) >= tau
        if analytic:
            gc = gcov(sd[i].astype(float), r, dx)
            gx, gy = frontxy(mu, i, dx)
            gx = gx[:, None]
            gy = gy[:, None]
            p = exceed(gx, gy, gc)
            pp[sl] = p
            ind = np.r_[
                0 : len(i) : 397,
                np.argmin(gc[:, 0]),
                np.argmin(gc[:, 1]),
                np.argmax(np.abs(gc[:, 2])),
            ]
            mx = max(mx, float(np.max(np.abs(p[ind] - exceed(gx[ind], gy[ind], gc[ind], 3)))))
            met(a, "front", day, BS=(p - yy) ** 2, p=p, obs=yy)
        else:
            p = (np.hypot(*frontxy(x, i, dx)) >= tau).mean(1)
            bs, fb = brier(p, yy, K)
            met(a, "front", day, BS=bs, FairBS=fb, p=p, obs=yy)
    assert mx < 1e-5, mx
    store("A1" + m, b, a)
    save(WORK / f"ck_{m}_{b}.json", dict(err=mx))
    print(m, b, mx)


def finish():
    rows = []
    checks = {}
    for m in MODELS + ["G0", "G1", "G2"]:
        a = load("A1" + m)
        checks[m] = max(read(WORK / f"ck_{m}_{b}.json")["err"] for b in range(4))
        for k in sorted(a):
            typ = "analytic" if m.startswith("G") else "fair" if "Fair" in k else "empirical"
            rows.append(fmt(a, k, model=MODELS[int(m[-1])] if m.startswith("G") else m, score=typ))
    table(RESULTS / "A1_analytic_and_fair_scores.csv", rows)
    assert all(
        abs(dist(load("A1G0"), "pt/CRPS")[0] - dist(load("A1G" + str(j)), "pt/CRPS")[0]) < 1e-13
        for j in (1, 2)
    )
    info("analytic_and_fair", passed=True, quadrature_error=checks, n=len(rows))


def run():
    jobs = [
        (b, m)
        for m in ["G0", "G1", "G2"] + MODELS
        for b in range(4)
        if not (WORK / f"ck_{m}_{b}.json").exists()
    ]
    runpool(score, jobs, 22)
    finish()
