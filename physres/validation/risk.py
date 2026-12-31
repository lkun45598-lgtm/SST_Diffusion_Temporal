"""Cross-fitted severe-error models with a common target and matched feature ablation."""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .context import RESULTS, WORK, ar, info, read, runpool, save, table
from .daily import B, ci, dist, group, load, met, records, sliced, store, threshold
from .residual_fusion import features
from .uqcore import Law, uid


def rfeatures(b, j, m, add=False):
    f = features(b, j)
    if add:
        f = np.column_stack(
            (f, np.log(0.03 + ar(b, "sd")[j]), np.log(0.03 + ar(b, m)[j].std(1, dtype=float)))
        )
    return f


def trainrisk(job):
    b, m = job
    X = []
    Y = []
    Z = []
    for q in range(4):
        if b == q:
            continue
        y = ar(q, "y")
        ii = np.sort(
            np.random.default_rng([655, q]).choice(len(y), int(0.012 * len(y)), replace=False)
        )
        X.append(rfeatures(q, ii, m, True))
        Y.append((np.abs(y[ii] - ar(q, "mu")[ii]) > 1).astype(float))
        Z.append((np.abs(y[ii] - ar(q, "inner" + m + str(b))[ii]) > 1).astype(float))
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    Z = np.concatenate(Z)

    def logistic(x, y):
        def obj(beta):
            logits = x @ beta
            return (np.logaddexp(0.0, logits) - logits * y).mean() + 0.5e-5 * beta @ beta, x.T @ (
                expit(logits) - y
            ) / len(x) + 1e-5 * beta

        z = minimize(
            obj,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1.0e-7, "maxiter": 300, "ftol": 1.0e-12},
        )
        assert z.success, z
        return z.x.tolist()

    save(
        RESULTS / f"risk_logistic_{m}_{b}.json",
        dict(
            outer=b,
            train=[q for q in range(4) if q != b],
            n=len(X),
            control=logistic(X[:, :9], Y),
            M1plus=logistic(X[:, :10], Y),
            matched=logistic(X[:, :10], Z),
            added=logistic(X, Z),
        ),
    )


def strata(b):
    tau = threshold()
    d = group(b)
    g = d["grad"]
    age = d["age"]
    reg = ar(b, "regime")
    return dict(
        all=age > 0,
        deep=d["deep"],
        long=age > 24,
        front_deep=(g >= tau) & d["deep"],
        front_long=(g >= tau) & (age > 24),
        sun=d["state"] == 1,
        fast=((reg[:, 1] | reg[:, 2]) & 3) > 0,
    )


def riskvectors(b, m, z):
    param = read(RESULTS / f"risk_logistic_{m}_{b}.json")
    if z in ("control", "M1plus", "matched", "added"):
        y = ar(b, "y")
        x = ar(b, "mu") if z in ("control", "M1plus") else ar(b, "B1" + m + "-4")
        co = np.asarray(param[z])
        p = np.empty(len(x))
        for sl in sliced(len(x), 220000):
            p[sl] = expit(rfeatures(b, sl, m, len(co) > 9)[:, : len(co)] @ co)
        return x.astype(float) - y, p
    law = Law(b, m, z)
    return law.base.astype(float) - ar(b, "y"), ar(b, "risk" + uid(m, z))[:, 1]


J = 1024


def riskjob(job):
    b, m, z = job
    name = uid(m, z)
    e, p = riskvectors(b, m, z)
    d = group(b)
    a = records()
    h = {}
    assert np.isfinite(p).all()
    code = d["day"].astype(int) * J + np.rint(np.sqrt(p) * (J - 1)).astype(int)
    for tag, q in strata(b).items():
        day = d["day"][q]
        sq = e[q] ** 2
        event = sq > 1
        idx = code[q]
        met(a, tag, day, BS=(p[q] - event) ** 2, base=event, RMSE=sq)
        h[tag] = np.stack(
            [
                np.bincount(idx, weights=wt, minlength=9 * J).reshape(9, J)
                for wt in (None, event, sq)
            ]
        )
    np.savez(WORK / f"hist_{name}_{b}", **h)
    store("risk" + name, b, a)
    print("risk", b, name)


def curves(job):
    m, z = job
    name = uid(m, z)
    a = load("risk" + name)
    h = [np.load(WORK / f"hist_{name}_{b}.npz") for b in range(4)]
    res = {}
    lines = []
    for tag in h[0].files:
        n, y, e = [np.concatenate([v[tag][j] for v in h]) for j in range(3)]
        metrics = defaultdict(list)
        # Correlated daily resampling with common weights. Linear interpolation within tied bins.
        for sl in sliced(len(B), 300):
            w = B[sl]
            alln = w @ n
            yes = w @ y
            sse = w @ e
            no = alln - yes
            ss = np.cumsum(sse, 1)
            cnt = np.cumsum(alln, 1)
            tp = np.cumsum(yes[:, ::-1], 1)
            fp = np.cumsum(no[:, ::-1], 1)

            def norm(u):
                return u / np.where(u[:, [-1]] == 0, np.nan, u[:, [-1]])

            tpr = norm(tp)
            fpr = norm(fp)
            retain = norm(cnt)
            metrics["AUC"].append(
                np.sum(
                    (tpr + np.column_stack([np.zeros(len(w)), tpr[:, :-1]])) * 0.5 * no[:, ::-1], 1
                )
                / np.maximum(fp[:, -1], 1)
            )

            def sample(x, y, level):
                ii = (x >= level).argmax(1)
                r = np.arange(len(ii))
                j = (ii - 1).clip(0)
                x0 = np.where(ii, x[r, j], 0)
                y0 = np.where(ii, y[r, j], 0)
                return y0 + (level - x0) * (y[r, ii] - y0) / np.maximum(x[r, ii] - x0, 1.0e-14)

            for q in [10, 20]:
                metrics["TPR" + str(q)].append(sample(fpr, tpr, q / 100))
            sel = np.zeros(len(w))
            for q in range(1, 101):
                v = np.sqrt(
                    np.maximum(sample(retain, ss, q / 100), 0)
                    / np.maximum(cnt[:, -1] * q / 100, 1.0e-12)
                )
                sel += v / 100
                if sl.start == 0:
                    lines.append(
                        dict(
                            model=m,
                            method=z,
                            group=tag,
                            pct=q,
                            rmse=v[0],
                            tpr=sample(fpr, tpr, q / 100)[0],
                        )
                    )
            metrics["AURC"].append(sel)
        res.update({tag + "/" + k: np.concatenate(v) for k, v in metrics.items()})
    for k in a:
        res[k] = dist(a, k)
    np.savez(WORK / f"curve_{name}", **res)
    return lines


def decile(m):
    tau = threshold()
    rows = []
    bins = []
    models = ["Raw", "StaticPatch", "U2", "U7", "U8+"]

    def cat(k):
        return np.concatenate([ar(b, k) for b in range(4)])

    sc = cat("sd")
    ref = np.quantile(sc, np.arange(1, 10) / 10)
    for z in models:
        ss = np.concatenate([ar(b, "risk" + uid(m, z))[:, 0] for b in range(4)])
        err = np.concatenate([Law(b, m, z).base.astype(float) - ar(b, "y") for b in range(4)])
        for label, id0 in [
            ("own", np.searchsorted(np.quantile(ss, np.arange(1, 10) / 10), ss)),
            ("common", np.searchsorted(ref, sc)),
        ]:
            num = np.bincount(id0)
            for j, (n, v, e) in enumerate(
                zip(num, np.bincount(id0, ss**2), np.bincount(id0, err**2))
            ):
                if not n:
                    continue
                rows.append(
                    dict(
                        method=z, bin=j, sort=label, n=n, spread=np.sqrt(v / n), rmse=np.sqrt(e / n)
                    )
                )
        if z == "U8+":
            for b in range(4):
                d = group(b)
                g = np.digitize(d["grad"], [0.025, 0.05, tau])
                a = np.digitize(d["age"], [7, 13, 25, 73])
                s = d["state"] == 1
                i = g + a * 4 + s * 20
                v = ar(b, "risk" + uid(m, z))[:, 0]
                e = Law(b, m, z).base - ar(b, "y")
                for j, (n, x, y) in enumerate(
                    zip(np.bincount(i), np.bincount(i, v**2), np.bincount(i, e**2))
                ):
                    bins.append(
                        dict(
                            block=b,
                            gradient=j % 4,
                            age=j % 20 // 4,
                            sun=j // 20,
                            n=n,
                            var_sum=x,
                            sse=y,
                        )
                    )
    table(RESULTS / "B3_deciles.csv", rows)
    table(RESULTS / "B3_risk_strata.csv", bins)


def run():
    m = "M5a"
    cols = (
        [
            "Raw",
            "StaticPatch",
            "U0",
            "U1",
            "U2",
            "U2star",
            "U3",
            "U4",
            "U5",
            "U6",
            "U6m",
            "U7",
            "U8+",
            "U8-old",
            "Old-corr",
        ]
    ) + ["control", "M1plus", "matched", "added"]
    jobs = [(m, z) for z in cols]
    runpool(trainrisk, [(b, m) for b in range(4)], 4)
    runpool(riskjob, [(b, m, z) for z in cols for b in range(4)], 12)
    lines = runpool(curves, jobs, 12)
    rows = []
    data = {z: np.load(WORK / f"curve_{uid(m, z)}.npz") for z in cols}
    for z in cols:
        for ref in ("control", "matched"):
            for k in data[z].files:
                x = data[z][k]
                y = data[ref][k]
                rows.append(
                    dict(
                        model=m,
                        method=z,
                        metric=k,
                        ref=ref,
                        **ci(x),
                        ref_value=y[0],
                        **{"delta_" + kk: q for kk, q in ci(x - y).items()},
                    )
                )
    prefix = "B3"
    table(RESULTS / (prefix + "_risk.csv"), rows)
    table(RESULTS / (prefix + "_curves.csv"), [v for x in lines for v in x])
    decile(m)
    info(
        prefix + "_risk",
        passed=True,
        ranking="p(|e|>1); 1024 sqrt-p bins with linear tie interpolation, AURC mean retained RMSE 1..100 percent",
        same_target="matched vs added; matched vs U8+; control versus U0",
        features="9 shared features, M1plus adds log scale, matched same log scale for fused error, added also log ensemble spread",
        fit="1.2% fixed random within each training panel. Inference full. Nested fusion never uses outer labels.",
        primary="control predicts M1 error. matched/added predict fused errors",
    )
