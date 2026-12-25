"""Full 701x951 JAXA, paired original/finetuned test-only evaluation on server.

Prepare freezes all eligible test starts, training-period donor windows, weights,
and noise seeds. Workers independently claim tasks and atomically save full fields.
The queue prioritizes the finetuned model and four paired visual examples.
"""
from pathlib import Path
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback

import numpy as np

PROJECT = Path.cwd()
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent
H, W = 701, 951
K, STEPS = 4, 24
TILES = [(y, x) for y in (0, 148, 297, 445) for x in (0, 174, 348, 521, 695)]
MODELS = {
    "llc90k": "outputs/experiments/20261213_1907_llc_llc_full_b1_resjoint_pmm0.6_ext90k/ckpt_step090000.pt",
    "ft2048ema": "outputs/experiments/20261222_2154_jaxa_llc90k_direct_finetune5000_v1/ckpt_step002048.pt",
}
MANIFEST = OUT / "manifest.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text())


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dataset():
    from training.dataset import SSTDataset
    return SSTDataset("jaxa", frames=12, split="test", target="last", global_in=True,
                      fusion=True, min_vis=False)


def prepare():
    from training.dataset import split_labels
    from training.cloudmask import get_bank
    ds = dataset()
    bank = get_bank()
    role = split_labels(ds.t)
    pool = bank.cons_pool(12)
    pool = pool[(role[pool] == 0) & (role[pool+11] == 0)]
    assert np.array_equal(ds.t, bank.t) and ds.ocean.shape == (H, W)
    assert len(pool) > 0 and len(ds.starts) == len(set(ds.starts)) > 0
    cases = []
    for i, s0 in enumerate(ds.starts):
        s = int(s0)
        assert (role[s:s+12] == 2).all()
        assert np.all(np.diff(ds.t[s:s+12]) == np.timedelta64(1, "h"))
        rng = np.random.default_rng([20261221, s])
        j = int(pool[rng.integers(len(pool))])
        assert ds.t[j+11] < ds.t[s] and (role[j:j+12] == 0).all()
        cases.append(dict(index=i, start=s, t=s+11, UTC=str(ds.t[s+11]), donor=j,
                          donor_target_UTC=str(ds.t[j+11])))
    preview = [0, len(cases)//3, 2*len(cases)//3, len(cases)-1]
    models = {}
    for name, path in MODELS.items():
        path = Path(path)
        assert path.is_file()
        models[name] = dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size,
                            mtime_ns=path.stat().st_mtime_ns, expected_step=2048 if name == "ft2048ema" else 90000)
    manifest = dict(created_UTC=utc(), purpose="Formal test read explicitly requested; fixed comparison, no subsequent selection from test.",
                    native_shape=[H, W], resolution_deg=.02, frames=12, K=K, steps=STEPS,
                    weights="per_model", tiles=TILES, models=models, cases=cases,
                    test_window_count=len(cases), days=len({r["UTC"][:10] for r in cases}),
                    donor_count=len(pool), preview_indices=preview, norms=dict(mu=ds.mu, scale=ds.scale),
                    wet_hash=digest(ds.ocean), wet_n=int(ds.ocean.sum()),
                    seed_protocol="SeedSequence(20261221, test source start) picks one earlier TRAIN 12h cloud trajectory. Tile noise seed 1000 + 100000*case_index + 97*tile + member, identical between methods.",
                    scoring="Artificially withdrawn originally observed native Q5 primary, Q4+ secondary. Natural gaps have no scoring labels; all wet pixels still reconstructed.",
                    metric="Pooled pixel RMSE=sqrt(sum SSE/sum count). Area-weighted normalized MSE uses cos(latitude), units C^2; report MSE and RMSE separately.",
                    code_sha256=sha(__file__), source_hash={p:sha(p) for p in ("training/dataset.py", "training/cloudmask.py", "training/cond_edm.py", "training/global_branch.py", "configs/model/baseline.yaml", "configs/data/norm.yaml")})
    assert not MANIFEST.exists()
    save_json(MANIFEST, manifest)
    for name in MODELS:
        (OUT / name).mkdir()
        (OUT / f"native_{name}").mkdir()
    (OUT/"locks").mkdir()
    (OUT/"failures").mkdir()
    print("FROZEN", len(cases), cases[0], cases[-1], "SHA", sha(MANIFEST), flush=True)
    # Check construction on first fixed test case after manifest is frozen.
    row = cases[0]
    z = inputs(ds, row, native=False)
    reference = ds._global_lowres(row["start"], row["donor"])
    assert np.array_equal(z["Gx"], reference), float(np.max(np.abs(z["Gx"] - reference)))
    modified = z["truth12"].copy()
    modified[~z["visible12"] & np.isfinite(modified)] += 37
    obs, gx = condition(modified, z["visible12"], ds)
    assert np.array_equal(obs, z["observed"]) and np.array_equal(gx, z["Gx"])
    save_json(OUT/"preflight.json", dict(manifest_sha256=sha(MANIFEST), exact_dataset_Gx=True,
                                        hidden_temperature_shift_C=37, no_change_in_observed_or_Gx=True,
                                        first_case=row["UTC"], first_q5_count=int(z["score"].sum()),
                                        primary_model="ft2048ema", status="passed"))


def condition(truth, visible, ds):
    from training.dataset import _block_sum
    ys = np.linspace(0, H, 89).astype(int)
    xs = np.linspace(0, W, 121).astype(int)
    area = _block_sum(np.ones((H, W)), ys, xs)
    sea = _block_sum(ds.ocean.astype("f8"), ys, xs) / area
    observed = np.where(visible, (truth - ds.mu) / ds.scale, 0).astype("f4")
    gx = np.empty((12, 3, 88, 120), "f4")
    for k in range(12):
        n = _block_sum(visible[k].astype("f8"), ys, xs)
        num = _block_sum(np.where(visible[k], truth[k], 0).astype("f8"), ys, xs)
        gx[k, 0] = np.where(n > 0, (num/np.maximum(n,1) - ds.mu)/ds.scale, 0)
        gx[k, 1] = n / area
        gx[k, 2] = sea
    assert np.isfinite(gx).all() and np.isfinite(observed).all() and not observed[~visible].any()
    return observed, gx


def inputs(ds, row, native):
    s, t = row["start"], row["t"]
    assert t == s + 11 and str(ds.t[t]) == row["UTC"]
    if native:
        a, vis = zip(*(ds._frame(k) for k in range(s, t+1)))
        truth12, visible12 = np.stack(a), np.stack(vis)
    else:
        truth12, wet12, visible12 = ds._full_masks(s, row["donor"])
        assert np.array_equal(wet12[-1], ds.ocean)
    raw, original = ds._frame(t)
    assert np.array_equal(raw, truth12[-1], equal_nan=True)
    assert not (visible12[-1] & ~original).any()
    withheld = original & ~visible12[-1]
    score = withheld & (ds.ql[t] == 5)
    assert not (score & visible12[-1]).any() and not (score & ~original).any()
    observed, gx = condition(truth12, visible12, ds)
    return dict(truth12=truth12, visible12=visible12, observed=observed, Gx=gx, original=original,
                score=score, withheld=withheld, raw=raw)


def get_model(manifest, name):
    import torch
    from training.cond_edm import build_model, attach_coarse
    meta = manifest["models"][name]
    path = Path(meta["path"])
    assert path.stat().st_size == meta["bytes"] and path.stat().st_mtime_ns == meta["mtime_ns"]
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["config"]
    assert (ck["step"] == meta["expected_step"] and cfg["frames"] == 12 and cfg["fusion"] and
            cfg["residual"] and cfg["share_features"] and cfg["model"]["sigma_data"] == .22)
    if name == "ft2048ema":
        assert cfg["stage"] == "jaxa" and not cfg["residual_frozen_base"] and cfg["init_from"] == MODELS["llc90k"]
    else:
        assert cfg["stage"] == "llc"
    model, _ = build_model(img_resolution=256, cond_channels=26, sigma_data=.22)
    attach_coarse(model, frames=12, share_features=True)
    weights = meta["weights"]
    assert len(ck[weights]) == 634
    model.load_state_dict(ck[weights], strict=True)
    model.detach_base = True
    return model.cuda().eval().requires_grad_(False)


def taper(n, origin):
    v = np.ones(256, "f8")
    ramp = np.sin((np.arange(48)+.5)*np.pi/96)**2
    if origin > 0:
        v[:48] = ramp
    if origin+256 < n:
        v[-48:] = ramp[::-1]
    return v


def infer(net, ds, row, z, tile_batch):
    import torch
    from training.cond_edm import residual_base, heun_sample
    wet = ds.ocean
    acc = np.zeros((H, W), "f8")
    coarse_acc = np.zeros_like(acc)
    weights = np.zeros_like(acc)
    gx = torch.from_numpy(z["Gx"])[None].cuda()
    tiles = [(i, y, x) for i, (y, x) in enumerate(TILES) if wet[y:y+256, x:x+256].any()]
    with torch.inference_mode():
        for first in range(0, len(tiles), tile_batch):
            chunk = tiles[first:first+tile_batch]
            cond, pos, seeds = [], [], []
            for i, y, x in chunk:
                sl = np.s_[y:y+256, x:x+256]
                v = z["visible12"][:,sl[0],sl[1]]
                c = np.concatenate([z["observed"][:,sl[0],sl[1]], v, wet[sl][None]], axis=0).astype("f4")
                cond.append(c)
                pos.append([y/H, x/W, 256/H, 256/W])
                seeds.extend([1000 + row["index"]*100000 + i*97 + j for j in range(K)])
            cond = torch.from_numpy(np.stack(cond)).cuda()
            pos = torch.tensor(pos, dtype=torch.float32, device="cuda")
            g = gx.repeat(len(chunk), 1, 1, 1, 1)
            c = residual_base(net, g, pos, 256)
            r = heun_sample(net, cond.repeat_interleave(K, dim=0), (len(chunk)*K,1,256,256),
                            steps=STEPS, seed=seeds, frames=1, reinject=True, obs_ch=(11,23),
                            Gx=g.repeat_interleave(K, dim=0), pos=pos.repeat_interleave(K, dim=0),
                            reinject_base=c.repeat_interleave(K, dim=0))
            result = (r+c.repeat_interleave(K,dim=0)).reshape(len(chunk),K,256,256).mean(1).cpu().numpy()*ds.scale+ds.mu
            coarse = c[:,0].cpu().numpy()*ds.scale+ds.mu
            assert np.isfinite(result).all() and np.isfinite(coarse).all()
            for (_, y, x), pred, bg in zip(chunk, result, coarse):
                sl = np.s_[y:y+256,x:x+256]
                w = taper(H,y)[:,None] * taper(W,x)[None,:]
                acc[sl] += w*pred
                coarse_acc[sl] += w*bg
                weights[sl] += w
    assert np.all(weights[wet] > 0)
    visible = z["visible12"][-1]
    def finalize(a):
        field = np.where(wet, a/np.maximum(weights, 1e-12), np.nan).astype("f4")
        field[visible] = z["raw"][visible]
        assert np.array_equal(np.isfinite(field), wet) and np.array_equal(field[visible], z["raw"][visible])
        return field
    return finalize(acc), finalize(coarse_acc), len(tiles)


def metric(pred, ref, mask):
    e = pred[mask].astype("f8") - ref[mask].astype("f8")
    area = np.broadcast_to(np.cos(np.deg2rad(29-.02*np.arange(H)))[:,None], (H,W))[mask]
    return dict(n=len(e), sse=float(e@e), sae=float(np.abs(e).sum()), bias_sum=float(e.sum()),
                area_sum=float(area.sum()), area_sse=float((area * e**2).sum()),
                RMSE_C=float(np.sqrt((e@e)/len(e))) if len(e) else None)


def evaluate(ds, row, name, native, net, tile_batch):
    import torch
    from scipy.ndimage import distance_transform_edt
    tag = "native_"+name if native else name
    case = OUT/tag/f"case_{row['index']:05d}"
    start = time.monotonic()
    z = inputs(ds, row, native)
    try:
        torch.cuda.reset_peak_memory_stats()
        pred, coarse, tiles = infer(net, ds, row, z, tile_batch)
    except torch.cuda.OutOfMemoryError:
        if tile_batch < 2:
            raise
        torch.cuda.empty_cache()
        tile_batch = max(1, tile_batch//2)
        pred, coarse, tiles = infer(net, ds, row, z, tile_batch)
    support = z["visible12"].any(0)
    dist = distance_transform_edt(~support) if support.any() else np.full((H,W), np.inf)
    q = z["score"]
    masks = {"Q5": q, "Q4plus": z["withheld"], "Q5_empty12": q & ~support,
             "Q5_D12_ge4": q & (dist >= 4), "Q5_D12_ge25": q & (dist >= 25)}
    scores = {k: {m: metric(v, z["raw"], mask) for m, mask in masks.items()}
              for k,v in (("diffusion",pred),("coarse",coarse))}
    dest = case.with_suffix(".npz")
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    assert not case.with_suffix(".json").exists()
    with tmp.open("xb") as f:
        np.savez_compressed(f, pred=pred, coarse=coarse)
    tmp.replace(dest)
    rec = dict(index=row["index"], UTC=row["UTC"], source_start=row["start"], model=name,
               native=native, donor=None if native else row["donor"], shape=[H,W], K=K, steps=STEPS,
               original_obs=int(z["original"].sum()), retained_obs=int(z["visible12"][-1].sum()),
               natural_gap=int((ds.ocean & ~z["original"]).sum()), score_Q5=int(q.sum()),
               input_sha256=digest(z["visible12"]), score_sha256=digest(q), fields_sha256=sha(dest),
               scores=scores, tiles=tiles, tile_batch=tile_batch,
               seconds=time.monotonic()-start, peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    save_json(case.with_suffix(".json"), rec)
    print("DONE", tag,row["index"],row["UTC"],"Q5",int(q.sum()),scores["diffusion"]["Q5"]["RMSE_C"],
          "seconds",round(rec["seconds"],1),"peakGiB",round(rec["peak_GiB"],2),flush=True)


def tasks(manifest):
    p = manifest["preview_indices"]
    n = len(manifest["cases"])
    # Put the first complete visual comparison and natural-cloud outputs first.
    result = [("ft2048ema",p[0],False),("llc90k",p[0],False),("ft2048ema",p[0],True),("llc90k",p[0],True)]
    for i in p[1:]:
        result += [("ft2048ema",i,False),("llc90k",i,False)]
    result += [("ft2048ema",i,False) for i in range(n) if i not in p]
    # After the primary fine-tuned test is underway, complete the paired baseline.
    result += [("llc90k",i,False) for i in range(n) if i not in p]
    return result


def task_path(task):
    name,i,native = task
    return OUT/("native_"+name if native else name)/f"case_{i:05d}.json"


def failure_path(task):
    name,i,native = task
    return OUT/"failures"/f"{'native_' if native else ''}{name}_{i:05d}.json"


def worker(tile_batch):
    import torch
    torch.set_num_threads(1)
    manifest = load_json(MANIFEST)
    assert load_json(OUT/"preflight.json")["manifest_sha256"] == sha(MANIFEST)
    ds = dataset()
    assert np.array_equal(ds.starts, [r["start"] for r in manifest["cases"]])
    assert digest(ds.ocean) == manifest["wet_hash"]
    net, loaded = None, None
    for task in tasks(manifest):
        dest = task_path(task)
        if dest.exists() or failure_path(task).exists():
            continue
        name,i,native = task
        lockfile = OUT/"locks"/f"{'native_' if native else ''}{name}_{i:05d}.lock"
        with lockfile.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists() or failure_path(task).exists():
                continue
            try:
                if loaded != name:
                    del net
                    net = None
                    torch.cuda.empty_cache()
                    net = get_model(manifest,name)
                    loaded = name
                evaluate(ds,manifest["cases"][i],name,native,net,tile_batch)
            except Exception as exc:
                save_json(failure_path(task), dict(task=task,UTC=utc(),error=repr(exc), traceback=traceback.format_exc()))
                print("FAILED", task, repr(exc), flush=True)
                # Continue independent tasks; repeated initialization errors warrant stopping worker.
                if net is None:
                    raise
    print("WORKER_FINISHED", utc(), flush=True)


def gpu_info():
    query = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    busy = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True)
    result = []
    for line in query.splitlines():
        i,u,m,p = map(str.strip,line.split(","))
        result.append(dict(index=int(i),uuid=u,memory_used_MiB=int(m),utilization=int(p),idle=(int(m)<64 and int(p)==0 and u not in busy)))
    return result


def aggregate(manifest, final=False):
    n = len(manifest["cases"])
    summary = {}
    for name in MODELS:
        records = [load_json(p) for p in sorted((OUT/name).glob("case_*.json"))]
        assert len({r["index"] for r in records}) == len(records)
        data = {}
        if records:
            for method in ("diffusion","coarse"):
                data[method] = {}
                for group in records[0]["scores"][method]:
                    ss = [r["scores"][method][group] for r in records]
                    sums = {k: sum(s[k] for s in ss) for k in ("n","sse","sae","bias_sum","area_sum","area_sse")}
                    a, b = sums["n"], sums["area_sum"]
                    mse = sums["sse"]/a if a else None
                    data[method][group] = dict(**sums,MSE_C2=mse,RMSE_C=math.sqrt(mse) if a else None,
                                                MAE_C=sums["sae"]/a if a else None,bias_C=sums["bias_sum"]/a if a else None,
                                                area_weighted_IMSE_C2=sums["area_sse"]/b if b else None)
        summary[name] = dict(complete=len(records),total=n,scored_cases=sum(r["score_Q5"]>0 for r in records),
                             elapsed_field_seconds=sum(r["seconds"] for r in records),metrics=data)
        if final:
            assert len(records) == n
            for r in records:
                row = manifest["cases"][r["index"]]
                assert r["UTC"] == row["UTC"] and r["donor"] == row["donor"]
                p = task_path((name,r["index"],False)).with_suffix(".npz")
                assert p.is_file() and sha(p) == r["fields_sha256"]
            save_json(OUT/f"{name}_per_field.json",records)
    return summary


def controller(tile_batch):
    manifest = load_json(MANIFEST)
    assert load_json(OUT/"preflight.json")["manifest_sha256"] == sha(MANIFEST)
    with (OUT/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        procs, counts, crashes = {}, {}, {}
        start = time.monotonic()
        while True:
            for idx,p in list(procs.items()):
                rc = p.poll()
                if rc is not None:
                    print("WORKER_EXIT",idx,p.pid,rc,flush=True)
                    crashes[idx] = crashes.get(idx,0) + (rc != 0)
                    del procs[idx]
            all_tasks = tasks(manifest)
            pending = sum(not task_path(t).exists() and not failure_path(t).exists() for t in all_tasks)
            failed = sum(failure_path(t).exists() for t in all_tasks)
            cur = gpu_info()
            if pending:
                for card in cur:
                    idx = card["index"]
                    if card["idle"] and idx not in procs and crashes.get(idx,0)<2 and len(procs)<pending:
                        count=counts.get(idx,0)+1
                        counts[idx]=count
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card["uuid"],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                                 MKL_NUM_THREADS="1",SST_SHARE_FEATURES="1")
                        log=(OUT/f"gpu{idx}_worker_{count}.log").open("x")
                        p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--tile-batch",str(tile_batch)],
                                           env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                        log.close();procs[idx]=p
                        print("WORKER_START",idx,p.pid,utc(),flush=True)
            summary=aggregate(manifest)
            state=dict(UTC=utc(),phase="running" if pending or procs else "terminal",pending=pending,failed=failed,
                       active=[dict(gpu=i,pid=p.pid) for i,p in procs.items()],gpus=cur,
                       seconds=time.monotonic()-start,summary=summary)
            save_json(OUT/"status.json",state)
            if pending == 0 and not procs:
                if failed:
                    raise RuntimeError(f"{failed} task failures; original artifacts preserved")
                final=aggregate(manifest,final=True)
                save_json(OUT/"final_summary.json",final)
                print("COMPLETE",utc(),flush=True)
                break
            time.sleep(20)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","worker","controller","check"))
    p.add_argument("--tile-batch",type=int,default=4)
    a=p.parse_args()
    if a.mode=="prepare":
        prepare()
    elif a.mode=="worker":
        worker(a.tile_batch)
    elif a.mode=="controller":
        controller(a.tile_batch)
    else:
        print(json.dumps(aggregate(load_json(MANIFEST)),indent=2))


if __name__=="__main__":
    main()
