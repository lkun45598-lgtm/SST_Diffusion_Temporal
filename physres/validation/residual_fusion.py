"""Four outer seasonal folds, with inner two-block fits and statistical controls."""

import numpy as np
from scipy.optimize import minimize

from .bands import compute
from .context import DIFFUSION, RESULTS, WORK, ar, info, out, read, runpool, save, table
from .daily import chunks, dayix, fmt, group, load, met, proj, records, sliced, store
from .fair_bridge import scales, spectrum, struct, structrow

opts = ["0", "1", "2", "3", "4", "4w", "Ctrl", "Ctrl3", "raw"]
cf = ["all", "sun6", "sun12", "dim6", "wind12", "night"]


def features(b, j):
    g = group(b)
    age = g["age"][j]
    sun = g["state"][j] == 1
    h, r, w, dist = [ar(b, k)[j].astype(float) for k in ("heat", "tr", "wind", "dist")]
    # same covariates for both controls and diffusion gates; no predictand
    return np.column_stack(
        (
            np.ones(len(h)),
            h / 6000,
            r,
            w / 7,
            np.log1p(40 * g["grad"][j]),
            np.log1p(age) / 4,
            dist,
            sun,
            (r > 0) & (r < 0.3),
        )
    )


def matrices(f, r):
    R = r.sum(1)
    cl = (
        ((f[:, 5] > np.log(7) / 4).astype(int) + (f[:, 5] > np.log(25) / 4)) * 3
        + (f[:, 6] > np.log(5) / 7)
        + (f[:, 6] > np.log(21) / 7)
    )
    sun = f[:, 7]
    dim = f[:, 8] * (1 - sun)
    return {
        "1": R[:, None],
        "2": np.eye(9)[cl] * R[:, None],
        "3": f * R[:, None],
        "4": r,
        "4w": np.concatenate([r * (1 - sun - dim)[:, None], r * sun[:, None], r * dim[:, None]], 1),
        "Ctrl": f,
        "Ctrl3": np.stack(
            (f[:, 0], f[:, 1] + f[:, 2] - f[:, 3] + f[:, 7] - f[:, 8], f[:, 4] + f[:, 5] + f[:, 6]),
            1,
        ),
    }


def calc(job):
    b, m = job
    Z = ar(b, "bands" + m)
    Y = ar(b, "y")
    U = ar(b, "mu")
    d = {}
    for sl in sliced(len(Y), 240000):
        e = Y[sl].astype(float) - U[sl]
        f = features(b, sl)
        r = Z[sl]
        for k, x in matrices(f, r).items():
            a = np.column_stack((x, e))
            d[k] = d.get(k, 0) + a.T @ a
        d["stats"] = d.get("stats", 0) + f.T @ f
    np.savez(WORK / f"gram_{m}_{b}.npz", **d)


def fit(m, fold):
    folds = [np.load(WORK / f"gram_{m}_{b}.npz") for b in fold]
    gram = {k: sum(x[k] for x in folds) for k in folds[0].files}
    n = gram["stats"][0, 0]
    st = gram["stats"] / n
    norm = np.eye(9)
    norm[0, 1:] = -st[0, 1:]
    norm[:, 1:] /= np.sqrt((np.diag(st) - st[0] ** 2)[1:].clip(1.0e-9))
    # Project the large-to-fine basis in the training metric, preserving the sum exactly
    G = gram["4"][:-1, :-1]
    L = np.linalg.cholesky(G)
    J = np.linalg.inv(L.T) * L.sum(0)[None, :]
    h = J.T @ G @ J
    np.testing.assert_allclose(J.sum(1), np.ones(3), atol=1e-12)
    assert np.abs(h - np.diag(np.diag(h))).max() / n < 1e-12
    sol = {"inner": list(fold), "J": J.tolist(), "n": int(n), "0": [0.0], "raw": [1.0]}
    for k, q in gram.items():
        if k == "stats":
            continue
        g, y = q[:-1, :-1] / n, q[:-1, -1] / n
        if k in ["1", "2"]:
            coef = (y / g.diagonal().clip(1e-12)).clip(0, 1)
        if k in ["3", "Ctrl", "Ctrl3"]:
            A = norm if k != "Ctrl3" else np.eye(3)
            coef = A @ np.linalg.solve(
                A.T @ g @ A + np.diag([1e-10] + [0.0001] * (len(y) - 1)), A.T @ y
            )
        if k in ["4", "4w"]:
            A = J if k == "4" else np.kron(np.eye(3), J)
            B = A.T @ g @ A
            Y = A.T @ y
            res = minimize(
                lambda z: (0.5 * z @ B @ z - z @ Y, B @ z - Y),
                np.ones(len(y)) * 0.4,
                jac=True,
                bounds=[(0.0, 1.0)] * len(y),
                method="L-BFGS-B",
                options={"gtol": 1e-10, "ftol": 1e-15},
            )
            assert res.success or np.max(abs(res.x - (res.x - res.jac).clip(0, 1))) < 1e-7
            sol[k + "lambda"] = res.x.tolist()
            coef = A @ res.x
        sol[k] = coef.tolist()
    return sol


def delta(k, param, f, r, mat=None):
    if k == "0":
        return np.zeros(len(r))
    if k == "raw":
        return r.sum(1)
    if k == "4":
        return r @ np.asarray(param["4"])
    if k == "3":
        return (f @ np.asarray(param[k])).clip(0, 1) * r.sum(1)
    if mat is None:
        mat = matrices(f, r)
    return mat[k] @ np.asarray(param[k])


def train(job):
    b, m = job
    fold = [i for i in range(4) if i != b]
    z = fit(m, fold)
    errors = {k: 0.0 for k in opts[:6]}
    details = []
    for q in fold:
        inner = [i for i in fold if i != q]
        params = fit(m, inner)
        assert b not in params["inner"] and q not in params["inner"]
        R = ar(q, "bands" + m)
        Y = ar(q, "y")
        U = ar(q, "mu")
        dest = out(q, "inner" + m + str(b), len(Y), "f8")
        for sl in sliced(len(Y), 200000):
            e = Y[sl].astype(float) - U[sl]
            f = features(q, sl)
            r = R[sl]
            mat = matrices(f, r)
            for k in errors:
                dd = delta(k, params, f, r, mat)
                if k == "4":
                    dest[sl] = U[sl] + dd
                errors[k] += float(np.sum((dd - e) ** 2))
        details.append(dict(hold=q, train=inner, coef4=params["4"]))
        dest.flush()
    z["nested"] = {k: v / z["n"] for k, v in errors.items()}
    z["select"] = min(errors, key=errors.get)
    z["outer"] = b
    z["prequential"] = details
    save(RESULTS / f"B1_{m}_{b}.json", z)
    print(m, b, "nested", z["select"], "4", z["4lambda"])


def scores(b, mean, tag, full=False):
    d = group(b)
    bit = ar(b, "bits")
    y = ar(b, "y")
    a = records()
    for sl in sliced(len(y)):
        e = mean[sl].astype(float) - y[sl]
        day = d["day"][sl]
        for j, k in enumerate(cf + ["deep"]):
            take = bit[sl] & (1 << j) > 0 if j < len(cf) else d["deep"][sl]
            met(a, k, day[take], RMSE=e[take] ** 2, bias=e[take])
    for k in ("d1", "d6", "d12", "warm", "a4", "a16"):
        for sl, i, c in chunks(b, k):
            day = d["day"][dayix(i, k)]
            e = proj(mean, i, c) - proj(y, i, c)
            met(a, k, day, RMSE=e**2, bias=e)
    a.update(struct(b, None, mean, scales if full else (5,)))
    if full:
        np.save(WORK / f"sp_{tag}_mean_{b}", spectrum(b, mean))
    store(tag, b, a)


def predict(job):
    b, m, k = job
    param = read(RESULTS / f"B1_{m}_{b}.json")
    assert b not in param["inner"]
    tag = "B1" + m + "-" + k
    R = ar(b, "bands" + m)
    U = ar(b, "mu")
    dest = out(b, tag, len(U), "f8")
    for sl in sliced(len(U), 250000):
        dest[sl] = U[sl] + delta(
            k, param, features(b, sl) if k not in ("0", "raw", "4") else None, R[sl]
        )
    dest.flush()
    scores(b, dest, tag, k in ("4", "4w", "raw", "0"))
    print("pred", tag, b)


def assemble(mods):
    rows = []
    structs = []
    for m in mods:

        def get(k):
            return load("B1" + m + "-" + k)

        allmodels = {k: get(k) for k in opts}
        selected = [read(RESULTS / f"B1_{m}_{b}.json")["select"] for b in range(4)]
        allmodels["select"] = {
            k: np.concatenate(
                [get(o)[k][:, 9 * b : 9 * b + 9] for b, o in enumerate(selected)], axis=1
            )
            for k in set.intersection(*[set(get(o)) for o in selected])
        }
        for k, v in allmodels.items():
            for ref in ["0", "Ctrl", "Ctrl3"]:
                for key in sorted(v):
                    if key in allmodels[ref]:
                        rows.append(fmt(v, key, allmodels[ref], model=m, variant=k, reference=ref))
            if k in ("4", "4w", "raw", "0"):
                structs.append(structrow(m + "-B1-" + k, "mean", v, "B1" + m + "-" + k))
    name = "B1_residual_fusion_lobo"
    table(RESULTS / (name + ".csv"), rows)
    table(RESULTS / (name + "_structure.csv"), structs)
    import csv

    path = RESULTS / "A0_structure_mean_vs_member.csv"
    with path.open(encoding="utf8") as handle:
        old = list(csv.DictReader(handle))
    old = [v for v in old if v["model"] not in [q["model"] for q in structs]]
    table(path, old + structs)
    info(
        name,
        passed=True,
        folds=4,
        inner="3 choose 2, hidden point MSE, fixed regularization 0.0001, clipped standardized linear gate",
        main="B1-4",
        control="Ctrl9 covariates; Ctrl3 same covariates compressed into 3 degrees of freedom",
        interval="4000 paired UTC+8 days within season",
        models=mods,
    )


def run():
    mods = DIFFUSION
    jobs = [(b, m) for m in mods for b in range(4)]
    runpool(compute, jobs, 8)
    runpool(calc, jobs, 8)
    runpool(train, jobs, 8)
    runpool(predict, [(b, m, k) for k in opts for b, m in jobs], 20)
    assemble(mods)
