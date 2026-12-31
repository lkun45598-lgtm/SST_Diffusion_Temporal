"""Projected continuous scores, empirical controls and reliability tables."""

import numpy as np
from scipy.special import ndtr, ndtri

from .context import RESULTS, TARGETS, WORK, ar, info, out, runpool, save, table
from .daily import (
    chunks,
    dayix,
    emp,
    fmt,
    group,
    load,
    met,
    ncrps,
    proj,
    ratio,
    records,
    rel,
    relrows,
    relstat,
    relwrite,
    store,
)
from .native import bounds, mixp
from .uqcore import Law, methods, uid


def warmsets(b, j, d):
    age = d["age"][j]
    return dict(
        warm_deep=d["deep"][j],
        warm_sun=d["state"][j] == 1,
        warm_1to6=age <= 6,
        warm_7to12=(age > 6) & (age <= 12),
        warm_13to24=(age > 12) & (age <= 24),
        warm_over24=age > 24,
    )


def cstat(a, name, d, e, v, vals):
    met(a, name, d, **vals)
    ratio(a, name + "/SSR", d, v, e * e)


def linear(job):
    b, m, z = job
    name = uid(m, z)
    if (WORK / f"linear_{name}_{b}.json").exists():
        return
    law = Law(b, m, z)
    d = group(b)
    y = ar(b, "y")
    t = ar(b, "t")
    a = records()
    r = relstat()
    sv = out(b, "risk" + name, (len(y), 2))
    for key in TARGETS if z not in ("Raw", "StaticPatch") else ["pt"]:
        for sl, i, c in chunks(b, key):
            j = dayix(i, key)
            day = d["day"][j]
            mu, u, s = law.linear(key, i, c, t[i].astype(int) if key == "warm" else None)
            yy = proj(y, i, c)
            e = mu - yy
            vals = dict(RMSE=e * e, bias=e)
            if u is None:
                v = s * s
                qs = ncrps(e, s)
                if key == "pt":
                    cdf = ndtr(-e / s)
                    risk = 2 * ndtr(-1 / s)
                    vals["NLL"] = 0.5 * (e / s) ** 2 + np.log(s) + 0.9189385332046727
                if key == "warm":
                    p = ndtr((mu - 1) / s)
            elif s is None:
                v = u.var(1, ddof=int(z == "Raw"))
                qs = emp(u + mu[:, None], yy)[0]
                if key == "pt":
                    risk = (np.abs(u) > 1).mean(1)
                    cdf = (u <= -e[:, None]).mean(1)
                if key == "warm":
                    p = (mu[:, None] + u >= 1).mean(1)
            else:
                v = s * s + u.var(1)
                tmp = mixp(u, e, s, flags=int(key == "pt"))
                qs = tmp[:, 0]
                if key == "pt":
                    cdf = tmp[:, 3]
                    risk = tmp[:, 2]
                    vals["NLL"] = tmp[:, 1]
                if key == "warm":
                    p = ndtr((mu[:, None] + u - 1) / s[:, None]).mean(1)
            vals.update(CRPS=qs, spread=v)
            if key == "pt":
                sv[sl] = np.column_stack((np.sqrt(v), risk))
                vals.update(BS1=(risk - (np.abs(e) > 1)) ** 2)
                if z != "Raw":
                    vals.update(
                        zRMS=e * e / np.maximum(v, 1e-20), zmean=e / np.sqrt(np.maximum(v, 1e-20))
                    )
                if s is not None:
                    vals["P80"] = (cdf >= 0.1) & (cdf <= 0.9)
                    vals["P90"] = (cdf >= 0.05) & (cdf <= 0.95)
                else:
                    qq = np.quantile(u, [0.05, 0.10, 0.90, 0.95], axis=1)
                    vals["P80"] = (qq[1] <= -e) & (-e <= qq[2])
                    vals["P90"] = (qq[0] <= -e) & (-e <= qq[3])
            if key.startswith("a"):
                if u is None:
                    qq = s[:, None] * ndtri(np.array([0.05, 0.10, 0.90, 0.95]))
                elif s is None:
                    qq = np.quantile(u, [0.05, 0.10, 0.90, 0.95], axis=1).T
                else:
                    qq = bounds(u, s)
                for low, h, lab in [(0, 3, "90"), (1, 2, "80")]:
                    vals["P" + lab] = (qq[:, low] <= -e) & (qq[:, h] >= -e)
                    vals["W" + lab] = qq[:, h] - qq[:, low]
            if key.startswith("d"):
                ratio(a, key + "/vol", day, v + mu * mu, yy * yy)
            if key == "warm":
                target = yy >= 1
                vals.update(p=p, obs=target, BS=(p - target) ** 2)
                rel(r, key, day, p, target)
                for tag, sub in warmsets(b, j, d).items():
                    rel(r, tag, day[sub], p[sub], target[sub])
                    cstat(a, tag, day[sub], e[sub], v[sub], {k: vv[sub] for k, vv in vals.items()})
            cstat(a, key, day, e, v, vals)
    sv.flush()
    store("L" + name, b, a)
    relwrite(b, "L" + name, r)
    save(WORK / f"linear_{name}_{b}.json", dict(n=len(y)))
    print(name, b)


def allmetrics(m, z):
    a = load("L" + uid(m, z))
    if z not in ("Raw", "StaticPatch"):
        a.update(load("F" + uid(m, z)))
    return a


def finish():
    pairs = methods()
    allrows = []
    relbins = []
    diff = []
    for m, z in pairs:
        name = uid(m, z)
        a = allmetrics(m, z)
        for k in sorted(a):
            allrows.append(
                fmt(
                    a, k, model=m, method=z, law="empirical" if z in ("U3", "Raw") else "continuous"
                )
            )
        for prefix in ("F", "L"):
            if z not in ("Raw", "StaticPatch"):
                for r in relrows(prefix + name):
                    r.update(model=m, method=z)
                    relbins.append(r)
        for fm, fz in [
            ("M5a", "U2"),
            ("M5a", "U8-old"),
            (m, "U2star"),
            (m, "U6m"),
            ("M5a", z),
            ("M5b", z),
        ]:
            if (m, z) == (fm, fz) or not (WORK / f"day_L{uid(fm, fz)}_0.json").exists():
                continue
            b = allmetrics(fm, fz)
            for k in sorted(a):
                if k in b and k.split("/")[-1] in (
                    "CRPS",
                    "BS",
                    "SSR",
                    "NLL",
                    "BS1",
                    "P90",
                    "P80",
                    "RMSE",
                ):
                    diff.append(fmt(a, k, b, model=m, method=z, ref=uid(fm, fz)))
    name = "B3"
    table(RESULTS / f"{name}_uq_matrix.csv", allrows)
    table(RESULTS / f"{name}_reliability.csv", relbins)
    table(RESULTS / f"{name}_uq_contrasts.csv", diff)
    info(
        name + "_matrix",
        passed=True,
        rows=len(allrows),
        bins=len(relbins),
        models=pairs,
        age="first afternoon retrieval",
        sd="population projected law; Raw K-1",
        intervals="central 80/90, empirical linear order quantiles for U3/Raw; mixture inversion for areas",
    )


def run():
    runpool(linear, [(b, m, z) for m, z in methods() for b in range(4)], 18)
    finish()
