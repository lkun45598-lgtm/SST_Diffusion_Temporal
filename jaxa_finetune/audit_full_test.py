"""Independent saved-field audit and physical statistics for the frozen test.

Rebuild masks from the original source frames and the manifest's training-period
cloud trajectory. No inference, model loading, or new test cases. Complete model
summaries are produced as soon as all its fields exist, independently of whether
the other model has finished. Signed spatial increments and consecutive-hour
increments are scored only where the required original Q5 labels exist.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import fcntl
import math
import os
import time
import traceback

import numpy as np
from scipy.ndimage import distance_transform_edt

import full_test as F
from training.cloudmask import get_bank


SCORE_GROUPS = ("Q5", "Q4plus", "Q5_empty12", "Q5_D12_ge4", "Q5_D12_ge25")
MOMENT_KEYS = ("n", "reference_sum", "prediction_sum", "reference_ss", "prediction_ss", "cross", "sse")


def independent_masks(ds, bank, row):
    wet = np.asarray(ds.ocean, dtype=bool)
    visible = []
    for offset in range(12):
        t = row["start"] + offset
        j = row["donor"] + offset
        assert ds.t[j] < ds.t[row["start"]]
        good = wet & np.isfinite(ds.sst[t]) & (ds.ql[t] >= 4)
        donor_good = np.isfinite(bank.sst[j]) & (bank.ql[j] >= 4)
        visible.append(good & donor_good)
    visible = np.stack(visible)
    t = row["t"]
    truth = np.asarray(ds.sst[t])
    original = wet & np.isfinite(truth) & (ds.ql[t] >= 4)
    withheld = original & ~visible[-1]
    q5 = withheld & (ds.ql[t] == 5)
    q5_original = original & (ds.ql[t] == 5)
    support = visible.any(axis=0)
    distance = distance_transform_edt(~support) if support.any() else np.full(wet.shape, np.inf)
    masks = {"Q5": q5, "Q4plus": withheld, "Q5_empty12": q5 & ~support,
             "Q5_D12_ge4": q5 & (distance >= 4), "Q5_D12_ge25": q5 & (distance >= 25)}
    return truth, original, q5_original, visible, masks


def compare_metric(field, truth, mask, area, expected):
    err = field[mask].astype(np.float64) - truth[mask].astype(np.float64)
    a = area[mask]
    got = {"n": int(err.size), "sse": float(np.sum(err**2)), "sae": float(np.sum(np.abs(err))),
           "bias_sum": float(np.sum(err)), "area_sum": float(np.sum(a)),
           "area_sse": float(np.sum(a * err**2))}
    assert got["n"] == expected["n"]
    for key in ("sse", "sae", "bias_sum", "area_sum", "area_sse"):
        assert math.isclose(got[key], expected[key], rel_tol=2e-10, abs_tol=2e-8), (key, got[key], expected[key])
    return got


def moments(reference, prediction):
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    assert ref.shape == pred.shape and np.isfinite(ref).all() and np.isfinite(pred).all()
    return dict(n=int(ref.size), reference_sum=float(ref.sum()), prediction_sum=float(pred.sum()),
                reference_ss=float(np.sum(ref**2)), prediction_ss=float(np.sum(pred**2)),
                cross=float(np.sum(ref*pred)), sse=float(np.sum((pred-ref)**2)))


def summarize_moments(stat):
    n = stat["n"]
    ref_ss, pred_ss = stat["reference_ss"], stat["prediction_ss"]
    if not n:
        return dict(**stat, RMSE_C=None, zero_change_RMSE_C=None, reference_RMS_C=None,
                    prediction_RMS_C=None, RMS_ratio=None, correlation=None)
    a = max(0., ref_ss-stat["reference_sum"]**2/n)
    b = max(0., pred_ss-stat["prediction_sum"]**2/n)
    cross = stat["cross"]-stat["reference_sum"]*stat["prediction_sum"]/n
    return dict(**stat, RMSE_C=math.sqrt(stat["sse"]/n), zero_change_RMSE_C=math.sqrt(ref_ss/n),
                reference_RMS_C=math.sqrt(ref_ss/n), prediction_RMS_C=math.sqrt(pred_ss/n),
                RMS_ratio=math.sqrt(pred_ss/ref_ss) if ref_ss>0 else None,
                correlation=max(-1.,min(1.,cross/math.sqrt(a*b))) if a>0 and b>0 else None)


def spatial(truth, pred, q5_original, hidden, retained):
    """Signed increments at native-grid lags, with no unobserved truth interpolation."""
    output = {}
    for lag in (1, 4, 8):
        for axis in ("x", "y"):
            first, second = (np.s_[:, :-lag], np.s_[:, lag:]) if axis=="x" else (np.s_[:-lag, :], np.s_[lag:, :])
            groups = {"both_hidden": hidden[first] & hidden[second]}
            if lag == 1:
                seen_q5 = q5_original & retained
                groups["hidden_visible_boundary"] = ((hidden[first] & seen_q5[second]) |
                                                       (seen_q5[first] & hidden[second]))
            for group, mask in groups.items():
                ref = truth[second][mask].astype(np.float64) - truth[first][mask].astype(np.float64)
                estimate = pred[second][mask].astype(np.float64) - pred[first][mask].astype(np.float64)
                output[f"{group}_{axis}_lag{lag}"] = moments(ref, estimate)
    return output


def load_field(manifest, name, row):
    task = (name, row["index"], False)
    p = F.task_path(task)
    rec = F.load_json(p)
    assert rec["index"] == row["index"] and rec["UTC"] == row["UTC"] and rec["model"] == name
    assert rec["source_start"] == row["start"] and rec["donor"] == row["donor"]
    assert not rec["native"] and rec["shape"] == manifest["native_shape"]
    assert rec["K"] == manifest["K"] and rec["steps"] == manifest["steps"]
    fields = p.with_suffix(".npz")
    assert rec["fields_sha256"] == F.sha(fields)
    with np.load(fields, allow_pickle=False) as z:
        assert set(z.files) == {"pred", "coarse"}
        pred, coarse = z["pred"], z["coarse"]
    assert pred.dtype == coarse.dtype == np.float32 and list(pred.shape) == rec["shape"]
    assert pred.shape == coarse.shape
    return rec, pred, coarse


def add_moments(rows):
    return {k: sum(r[k] for r in rows) for k in MOMENT_KEYS}


def aggregate_scores(rows):
    output = {}
    for method in ("diffusion", "coarse"):
        output[method] = {}
        for group in SCORE_GROUPS:
            values = [r["scores"][method][group] for r in rows]
            s = {k: sum(r[k] for r in values) for k in ("n", "sse", "sae", "bias_sum", "area_sum", "area_sse")}
            n = s["n"]
            mse = s["sse"]/n if n else None
            output[method][group] = dict(**s, RMSE_C=math.sqrt(mse) if n else None, MSE_C2=mse,
                                         MAE_C=s["sae"]/n if n else None, bias_C=s["bias_sum"]/n if n else None,
                                         area_weighted_IMSE_C2=s["area_sse"]/s["area_sum"] if s["area_sum"] else None)
    return output


def verify_model(manifest, name, indices, full):
    ds, bank = F.dataset(), get_bank()
    assert np.array_equal(ds.t, bank.t)
    assert np.array_equal(ds.starts, [r["start"] for r in manifest["cases"]])
    assert F.digest(ds.ocean) == manifest["wet_hash"]
    area = np.broadcast_to(np.cos(np.deg2rad(29-.02*np.arange(F.H)))[:, None], ds.ocean.shape)
    rows = []
    previous = None
    start = time.monotonic()
    for i in indices:
        row = manifest["cases"][i]
        truth, original, q5_original, visible, masks = independent_masks(ds, bank, row)
        rec, pred, coarse = load_field(manifest, name, row)
        assert rec["input_sha256"] == F.digest(visible) and rec["score_sha256"] == F.digest(masks["Q5"])
        assert rec["original_obs"] == int(original.sum()) and rec["retained_obs"] == int(visible[-1].sum())
        assert rec["natural_gap"] == int((ds.ocean & ~original).sum()) and rec["score_Q5"] == int(masks["Q5"].sum())
        for field in (pred, coarse):
            assert np.array_equal(np.isfinite(field), ds.ocean)
            assert np.array_equal(field[visible[-1]], truth[visible[-1]])
        checked = {k: {m: compare_metric(v, truth, mask, area, rec["scores"][k][m]) for m, mask in masks.items()}
                   for k, v in (("diffusion", pred), ("coarse", coarse))}
        increments = spatial(truth, pred, q5_original, masks["Q5"], visible[-1])
        temporal = None
        if previous is not None:
            pt, ptruth, ppred, pmask = previous
            if ds.t[row["t"]] - pt == np.timedelta64(1, "h"):
                common = masks["Q5"] & pmask
                true_change = truth[common].astype(np.float64) - ptruth[common].astype(np.float64)
                pred_change = pred[common].astype(np.float64) - ppred[common].astype(np.float64)
                temporal = moments(true_change, pred_change)
        previous = ds.t[row["t"]], truth.copy(), pred, masks["Q5"]
        rows.append(dict(index=i, UTC=row["UTC"], input_sha256=rec["input_sha256"], score_sha256=rec["score_sha256"],
                         fields_sha256=rec["fields_sha256"], scores=checked, spatial= increments, temporal=temporal))
        if len(rows) % 100 == 0:
            print("AUDIT", name, len(rows), "/", len(indices), "seconds", round(time.monotonic()-start,1), flush=True)
    spatial_summary = {k: summarize_moments(add_moments([r["spatial"][k] for r in rows])) for k in rows[0]["spatial"]}
    consecutive = [r["temporal"] for r in rows if r["temporal"] is not None]
    temporal_summary = summarize_moments(add_moments(consecutive)) if consecutive else None
    metrics = aggregate_scores(rows)
    label = "full" if full else "preview"
    summary = dict(verified_UTC=F.utc(), scope=label, model=name, manifest_sha256=F.sha(F.MANIFEST),
                   fields=len(rows), expected=len(manifest["cases"]), dates=len({r["UTC"][:10] for r in rows}),
                   metrics=metrics, spatial_signed_increments=spatial_summary, consecutive_hours=len(consecutive),
                   temporal_Q5_both_hours_withheld=temporal_summary, elapsed_seconds=time.monotonic()-start,
                   scope_note="Originally observed Q5 withheld by frozen artificial cloud trajectories. Natural missing cells are unscored. Spatial increment lags 1/4/8 native cells; consecutive hour differences require Q5 withheld at both endpoints.")
    F.save_json(F.OUT/f"audited_{name}_{label}_per_field.json",rows)
    F.save_json(F.OUT/f"audited_{name}_{label}_summary.json",summary)
    print("AUDIT_COMPLETE",name,label,metrics["diffusion"]["Q5"]["RMSE_C"],"hours",len(consecutive),flush=True)
    return summary


def pair_full(manifest):
    base = F.load_json(F.OUT/"audited_llc90k_full_per_field.json")
    joint = F.load_json(F.OUT/"audited_ft2048ema_full_per_field.json")
    assert len(base) == len(joint) == len(manifest["cases"])
    for a,b in zip(base,joint):
        assert all(a[k] == b[k] for k in ("index", "UTC", "input_sha256", "score_sha256"))
        for group in SCORE_GROUPS:
            assert a["scores"]["diffusion"][group]["n"] == b["scores"]["diffusion"][group]["n"]
        assert all(a["spatial"][k]["n"] == b["spatial"][k]["n"] for k in a["spatial"])
        if a["temporal"] is None:
            assert b["temporal"] is None
        else:
            assert a["temporal"]["n"] == b["temporal"]["n"]
    comparison = {}
    for group in SCORE_GROUPS:
        days = defaultdict(lambda: np.zeros(3, dtype=np.float64))
        wins, scored = 0, 0
        for a,b in zip(base,joint):
            x,y = a["scores"]["diffusion"][group],b["scores"]["diffusion"][group]
            days[a["UTC"][:10]] += [x["n"], x["sse"], y["sse"]]
            if x["n"]:
                scored += 1
                wins += y["sse"] < x["sse"]
        d = np.stack([v for v in days.values() if v[0]]) if any(v[0] for v in days.values()) else np.empty((0,3))
        if not len(d):
            comparison[group] = dict(n=0, scored_fields=0)
            continue
        n, s1, s2 = d.sum(0)
        bootstrap = np.random.default_rng(20261221).integers(0,len(d),(4000,len(d)))
        t = d[bootstrap].sum(1)
        delta = np.sqrt(t[:,2]/t[:,0])-np.sqrt(t[:,1]/t[:,0])
        comparison[group] = dict(n=int(n), scored_fields=scored, lower_RMSE_joint_fields=int(wins), days=len(d),
                                 LLC90k_RMSE_C=math.sqrt(s1/n), ft2048ema_RMSE_C=math.sqrt(s2/n),
                                 joint_minus_LLC90k_RMSE_C=math.sqrt(s2/n)-math.sqrt(s1/n),
                                 paired_UTC_day_resampled_delta_CI95_C=np.quantile(delta,[.025,.975]).tolist())
    F.save_json(F.OUT/"audited_full_paired_summary.json",dict(UTC=F.utc(),manifest_sha256=F.sha(F.MANIFEST),
                fields=len(base), comparison=comparison, bootstrap_note="4000 paired UTC-date resamples. Adjacent dates may remain dependent."))
    print("PAIR_COMPLETE",comparison["Q5"],flush=True)


def watch():
    manifest = F.load_json(F.MANIFEST)
    with (F.OUT/"audit_watch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        indices = list(range(len(manifest["cases"])))
        while True:
            verified = []
            for name in ("ft2048ema", "llc90k"):
                summary = F.OUT/f"audited_{name}_full_summary.json"
                if summary.exists():
                    assert F.load_json(summary)["fields"] == len(indices)
                    verified.append(name)
                    continue
                records = list((F.OUT/name).glob("case_*.json"))
                if len(records) == len(indices):
                    verify_model(manifest,name,indices,True)
                    verified.append(name)
            if len(verified) == 2:
                pair_full(manifest)
                F.save_json(F.OUT/"audit_watch_state.json",dict(UTC=F.utc(),status="completed",verified=verified))
                break
            F.save_json(F.OUT/"audit_watch_state.json", dict(UTC=F.utc(),status="waiting",verified=verified,
                           counts={name:len(list((F.OUT/name).glob("case_*.json"))) for name in F.MODELS}))
            time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preview", "watch"))
    args = parser.parse_args()
    try:
        if args.mode == "watch":
            watch()
        else:
            manifest = F.load_json(F.MANIFEST)
            for name in ("ft2048ema", "llc90k"):
                verify_model(manifest,name,manifest["preview_indices"],False)
    except Exception:
        traceback.print_exc()
        raise
