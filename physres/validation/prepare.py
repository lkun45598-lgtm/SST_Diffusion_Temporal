"""Prepare the common evaluation support, strictly separate from model conditioning."""

import numpy as np

from .context import (
    LON,
    MODELS,
    RESULTS,
    ROOT,
    TARGETS,
    WORK,
    H,
    W,
    ar,
    file,
    info,
    out,
    read,
    runpool,
    save,
    source,
    validate_time,
    wetmask,
    wk,
)
from .kernel import fit, simulate

MEMBERS = [m for m in MODELS if m != "M2+"]
SUPPORT = {
    "day": "u1",
    "bits": "u1",
    "age": "u2",
    "state": "u1",
    "near": "?",
    "deep": "?",
    "grad": "f4",
    "dist": "f4",
    "wind": "f4",
    "tr": "f4",
    "heat": "f4",
}


def inputs(b, width):
    base = {k: source(b, k) for k in ["truth", "mu", "sd", "M0", "quality"] + MEMBERS}
    for k, x in base.items():
        shape = (192, width, 8) if k in MEMBERS else (192, width)
        if x.shape != shape or x.dtype != ("u1" if k == "quality" else "f4"):
            raise ValueError(f"Invalid shape or dtype: block {b}, field {k}, expected {shape}")
    g = source(b, "support")
    if (
        g.ndim != 1
        or not len(g)
        or any(
            name not in (g.dtype.names or ()) or g.dtype[name] != d for name, d in SUPPORT.items()
        )
    ):
        raise ValueError(f"Expected a structured 1D support array with fields {SUPPORT}")
    return base, g


def panel(b):
    t0 = validate_time(read(ROOT / "statistics.json"))[b]
    wet = wetmask()
    fl = np.flatnonzero(wet)
    data, g = inputs(b, len(fl))
    wk(b).mkdir()
    n = len(g)
    idx = out(b, "idx", (192, H, W), "i4")
    z = {
        k: out(b, k, n, d)
        for k, d in dict(y="f4", mu="f4", sd="f4", M0="f4", t="u1", flat="i4").items()
    }
    z.update({m: out(b, m, (n, 8)) for m in MEMBERS})
    if not np.all(g["bits"] & 1) or np.any(g["grad"] < 0) or np.any(g["age"] == 0):
        raise ValueError(
            "Every evaluation row must be a hidden target with nonnegative gradient and positive age"
        )
    if (
        np.any(g["age"] > 336)
        or np.any(g["state"] > 3)
        or not np.array_equal(g["deep"], g["age"] > 12)
    ):
        raise ValueError("Invalid gap age, 12-hour deep mask or weather state")
    for k in SUPPORT:
        if not np.isfinite(g[k]).all():
            raise ValueError(f"Invalid support field {k}")
        if k in ("bits", "near", "dist", "heat", "tr", "wind"):
            np.save(file(b, k), g[k])
    p = 0
    areas = {k: [] for k in (4, 8, 16, 32)}
    for t in range(192):
        temp = data["truth"][t]
        ok = np.isfinite(temp)
        q = data["quality"][t]
        if np.any(np.isinf(temp)) or np.any(q[ok]) or not np.isin(q, [0, 4, 5]).all():
            raise ValueError(
                f"Invalid or overlapping visible and scored sets at block {b}, hour {t}"
            )
        sz = ok.sum()
        sl = slice(p, p + sz)
        if p + sz > n or np.any(g["day"][sl] != (t + t0 % 24 + 8) // 24 - (t0 % 24 + 8) // 24):
            raise ValueError(
                "Support must be ordered by hour and wet-cell index with UTC+8 day labels"
            )
        i = idx[t]
        i.fill(-1)
        i.ravel()[fl[ok]] = np.arange(p, p + sz)
        z["t"][sl] = t
        z["flat"][sl] = fl[ok]
        z["y"][sl] = temp[ok]
        for k in ["M0", "mu", "sd"] + MEMBERS:
            v = data[k][t]
            if not np.isfinite(v).all() or (k == "sd" and np.any(v[ok] <= 0)):
                raise ValueError(f"Invalid predictions at {b}, {k}, {t}")
            z[k][sl] = v[ok]
        for r in areas:
            v = i[: H // r * r, : W // r * r].reshape(H // r, r, W // r, r).transpose(0, 2, 1, 3)
            areas[r].append(v[(v >= 0).all((-2, -1))].reshape(-1, r * r))
        p += sz

    if p != n:
        raise ValueError("Inconsistent count of scored targets")
    for x in z.values():
        x.flush()
    for r, items in areas.items():
        np.save(file(b, "a" + str(r)), np.concatenate(items))
    for lag in (1, 3, 6, 12):
        ls = []
        for t in range(lag, 192):
            j, i = idx[t - lag], idx[t]
            q = (j >= 0) & (i >= 0)
            ls.append(np.stack((j[q], i[q]), 1))
        np.save(file(b, "d" + str(lag)), np.concatenate(ls))
    front = []
    for t in range(192):
        i = idx[t]
        v = [i[1:-1, 1:-1], i[1:-1, :-2], i[1:-1, 2:], i[:-2, 1:-1], i[2:, 1:-1]]
        ok = np.minimum.reduce(v) >= 0
        front.append(np.stack([r[ok] for r in v], 1))
    np.save(file(b, "fr"), np.concatenate(front))
    loc = (np.arange(t0, t0 + 192)[:, None] % 24 + np.array(LON, dtype="f4")[None, :] / 15) % 24
    aa = []
    for d in range(9):
        ts = np.flatnonzero(((np.arange(192) + t0 % 24 + 8) // 24 - (t0 % 24 + 8) // 24) == d)
        both = []
        for lo, hi in ((4, 7), (13, 16)):
            arr = np.full((4, H, W), -1, "i4")
            cnt = np.zeros((H, W), "i4")
            for t in ts:
                m = (idx[t] >= 0) & ((loc[t] >= lo) & (loc[t] <= hi))
                j, i = np.nonzero(m)
                arr[cnt[m], j, i] = idx[t][m]
                cnt[m] += 1
            both.append(arr)
        ok = (both[0][0] >= 0) & (both[1][0] >= 0)
        aa.append(np.concatenate(both)[:, ok].T)
    np.save(file(b, "warm"), np.concatenate(aa))
    sizes = {k: len(ar(b, k)) for k in TARGETS[1:] + ["fr", "y"]}
    if min(sizes.values()) <= 0:
        raise ValueError(f"Insufficient complete support: {sizes}")
    return sizes


def draw(b):
    p = read(RESULTS / "B2_train_kernel_fit.json")["exponential"]["params"]
    with np.load(WORK / "kernels.npz") as store:
        filters = {key: store[key] for key in ("fs", "fl")}
    mu, sd, flat, t = [ar(b, k) for k in ("mu", "sd", "flat", "t")]
    jt = np.searchsorted(t, np.arange(193))
    dst = out(b, "M2+", (len(mu), 8), "f8")
    for j in range(8):
        series = simulate(p, filters, [20261231, b, j])
        for hour in range(192):
            sl = slice(*jt[hour : hour + 2])
            dst[sl, j] = mu[sl] + sd[sl] * next(series).ravel()[flat[sl]]
    dst.flush()
    if not np.isfinite(dst).all():
        raise ArithmeticError("Invalid M2+ sample")


def run():
    stats = read(ROOT / "statistics.json")
    validate_time(stats)
    for b, legacy in enumerate(stats["legacy"]):
        if (
            legacy["tag"] != "M5b"
            or sorted(legacy["train"]) != [j for j in range(4) if j != b]
            or legacy["b"] <= 0
        ):
            raise ValueError("Legacy calibration must be out of fold")
    if (
        len(stats["legacy"]) != 4
        or stats["tau90_C_km"] <= 0
        or stats["length"] <= 0
        or not abs(stats["ar1"]) < 1
    ):
        raise ValueError("Invalid verification metadata")
    for h in (1, 3, 6, 12):
        q = stats["thresholds"][str(h)]
        if not q["q10"] < q["q90"] or q["median_abs"] < 0:
            raise ValueError("Invalid increment thresholds")
    width = wetmask().sum()
    for b in range(4):
        inputs(b, width)
    sizes = runpool(panel, range(4), 4)
    counts = {k: sum(v[k] for v in sizes) for k in sizes[0]}
    info("support", sizes=sizes, counts=counts)
    meta, filters = fit(stats["empirical"], stats["counts"])
    save(RESULTS / "B2_train_kernel_fit.json", meta)
    np.savez(WORK / "kernels.npz", **filters)
    runpool(draw, range(4), 4)
    info("draw", members=8, seed="SeedSequence(20261231,b,k)")
