"""Paired comparison of deterministic, dependence and joint distribution scores."""

import numpy as np

from .context import RECEIPTS, RESULTS, TARGETS, info, read, save
from .daily import ci, dist, load
from .uq_correlated import allmetrics
from .uqcore import methods


def relgain(pair, keys, high=False):
    a, b = pair
    return np.mean(
        [((dist(a, k) - dist(b, k)) / dist(b, k)) * (1 if high else -1) for k in keys], axis=0
    )


def ecc(pool):
    pair = [load("ECC" + pool + "_" + m) for m in ("M5a", "M5b")]
    t = ["d1", "d3", "d6", "d12"]
    parts = [
        relgain(pair, [k + "/CRPS" for k in t]),
        relgain(pair, ["warm/CRPS", "warm/BS"]),
        relgain(pair, [k + "/CRPS" for k in TARGETS[6:]]),
        0.5
        * (
            relgain(pair, ["front/BS"])
            + relgain(pair, ["member/FSS" + str(k) for k in (3, 5, 13)], True)
        ),
        0.5
        * (
            relgain(pair, ["space/VS05", "space/VS1"])
            + relgain(pair, [h + "/" + p for h in t for p in ("VS05", "VS1")])
        ),
    ]
    return parts


def jointparts(pair):
    return [
        relgain(pair, keys)
        for keys in (
            ["pt/CRPS"],
            ["d1/CRPS", "d6/CRPS"],
            ["warm/CRPS", "warm/BS"],
            ["a16/CRPS"],
            ["front/BS"],
        )
    ]


def det():
    sub = []
    for tag in ["raw", "4"]:
        pair = [load("B1" + m + "-" + tag) for m in ("M5a", "M5b")]
        sub.append(
            (
                7
                * relgain(
                    pair, [k + "/RMSE" for k in ("all", "deep", "sun12", "warm", "d1", "d6", "a4")]
                )
                + relgain(pair, ["mean/FSS5"], True)
            )
            / 8
        )
    return sub


def run():
    counts = read(RECEIPTS / "support.json")["counts"]
    for m in ("M5a", "M5b"):
        for b in range(4):
            a = read(RESULTS / f"B1_{m}_{b}.json")
            p = read(RESULTS / f"B3_parameters_{m}_{b}.json")
            assert (
                a["inner"] == p["train"] == [i for i in range(4) if i != b]
                and p["nll"] <= p["u0"] + 1e-7
            )
            for inner in a["prequential"]:
                assert not set([b, inner["hold"]]) & set(inner["train"])
    assert read(RECEIPTS / "front.json")["max_quad_error"] < 1e-5
    assert read(RECEIPTS / "uq_math.json")["mean_var_cov_max"] < 1e-10
    for m, z in methods():
        a = allmetrics(m, z)
        assert a["pt/CRPS"][1].sum() == counts["y"]
        if z not in ["Raw", "StaticPatch"]:
            for k, n in [
                ("front/BS", counts["fr"]),
                ("warm/BS", counts["warm"]),
                ("a16/CRPS", counts["a16"]),
            ]:
                assert a[k][1].sum() == n
            if z in ("U0", "U1", "U2", "U2star", "U4", "U5", "U6", "U6m", "U7", "U3"):
                np.testing.assert_allclose(
                    a["pt/spread"], allmetrics("M5a", "U0")["pt/spread"], rtol=1e-10
                )
            if z == "U7" and all(
                read(RESULTS / f"B3_parameters_{m}_{b}.json")["gamma"] == 0 for b in range(4)
            ):
                for k in ("pt/CRPS", "d1/CRPS", "front/BS", "a16/CRPS", "warm/BS"):
                    np.testing.assert_allclose(a[k], allmetrics(m, "U2star")[k], atol=1e-9)
    val = {}
    for name, parts in [("det", det()), ("ECC-Q", ecc("Q")), ("ECC-R", ecc("R"))] + [
        (z, jointparts([allmetrics(m, z) for m in ("M5a", "M5b")])) for z in ("U7", "U8+")
    ]:
        val[name] = [ci(np.mean(parts, axis=0))] + [ci(q) for q in parts]
    val["UQ"] = [
        ci(
            np.mean(
                [
                    np.mean(jointparts([allmetrics(m, z) for m in ("M5a", "M5b")]), axis=0)
                    for z in ("U7", "U8+")
                ],
                axis=0,
            )
        )
    ]
    for k, v in val.items():
        print(k, v[0])
    passed = all(val[k][0]["value"] > 0 for k in ["det", "ECC-Q", "UQ"])
    summary = dict(
        domains=val, all_three_positive=passed, models=["M5a", "M5b"], sign="positive favors M5a"
    )
    save(RESULTS / "step2_gate.json", summary)
    info("verification", passed=True, **summary)
