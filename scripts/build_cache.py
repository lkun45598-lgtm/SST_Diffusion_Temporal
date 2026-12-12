"""全量缓存构建：把三个源写成目标网格上的 memmap，供训练与评估随机读取。

命令:
  python scripts/build_cache.py --source mur  --workers 6
  python scripts/build_cache.py --source llc  --workers 6
  python scripts/build_cache.py --source jaxa --workers 6
  python scripts/build_cache.py --source mur  --workers 2 --limit 8   # 小样本自检

产物（cache/<source>/）:
  sst.dat    float32 (N, 636, 896)  °C，缺失为 NaN
  ql.dat     uint8   (N, 636, 896)  仅 JAXA：quality_level，0 表示无效
  stats.npy  float32 (N,)           每帧有效像素比例
  done.npy   bool    (N,)           已完成标记，可断点续跑
  index.json                        [{i, path, time}]

注意：写入 /data1 本地盘；进程数按 NFS 读取瓶颈调，6 路通常够。
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import grids, sstdata

S = os.environ.get("SST_DATA_ROOT", "/data/sst_data/sst_missing_value_imputation")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 每个任务的全局配置（fork 后共享，不序列化大对象）
_CFG = {}


def _parse_time(path, source):
    b = os.path.basename(path)
    if source == "llc":
        return datetime.strptime(b.split("_")[-1].split(".")[0], "%Y%m%dT%H%M%SZ").isoformat()
    return datetime.strptime(b[:14], "%Y%m%d%H%M%S").isoformat()


def _discover(source):
    """返回 (files, vers)。vers 仅 JAXA 有意义：每条文件的 GHRSST 处理版本。

    注意 JAXA 目录结构不统一：多数是 YYYYMM/DD/，但 2020/ 下还套了一层月份，
    且 2015–2019 只有 fv01、2021 之后是 fv02、2020 两者都有。因此递归扫描，
    同一时间戳优先取 fv02，并把版本号记进 index.json。
    """
    if source == "mur":
        files = sorted(f"{S}/Jaxa_Vaild/mur_sst/raw/{y}/{d}/{f}"
                       for y in os.listdir(f"{S}/Jaxa_Vaild/mur_sst/raw")
                       for d in os.listdir(f"{S}/Jaxa_Vaild/mur_sst/raw/{y}")
                       for f in os.listdir(f"{S}/Jaxa_Vaild/mur_sst/raw/{y}/{d}")
                       if f.endswith(".nc"))
        return files, [None] * len(files)
    if source == "llc":
        files = sorted(f"{S}/Jaxa_Vaild/mitgcm_llc4320_sst/global_top/raw/{y}/{d}/{f}"
                       for y in os.listdir(f"{S}/Jaxa_Vaild/mitgcm_llc4320_sst/global_top/raw")
                       for d in os.listdir(f"{S}/Jaxa_Vaild/mitgcm_llc4320_sst/global_top/raw/{y}")
                       for f in os.listdir(f"{S}/Jaxa_Vaild/mitgcm_llc4320_sst/global_top/raw/{y}/{d}")
                       if f.endswith(".nc"))
        return files, [None] * len(files)

    root = f"{S}/jaxa_data/jaxa_raw_data_L2"
    best = {}
    for dp, _, fns in os.walk(root):
        for f in fns:
            if f.endswith("-fv02.0.nc"):
                ver = 2
            elif f.endswith("-fv01.0.nc"):
                ver = 1
            else:
                continue
            ts = f[:14]
            if ts not in best or ver > best[ts][0]:
                best[ts] = (ver, os.path.join(dp, f))
    keys = sorted(best)
    return [best[k][1] for k in keys], [best[k][0] for k in keys]


def _read(task):
    i, path = task
    src = _CFG["source"]
    try:
        if src == "mur":
            sst, ocean = sstdata.read_mur(path)
            ql = None
            frac = float(ocean.mean())
        elif src == "llc":
            sst, oc = sstdata.read_llc(path, weights=_CFG["llc_w"], wet=_CFG["llc_wet"])
            ql = None
            frac = float(np.isfinite(sst).mean())
        else:
            sst, ql = sstdata.read_jaxa_full(path)
            frac = float((np.isfinite(sst) & (ql >= 4)).mean())
        out = os.path.join(_CFG["out"])
        mm = np.memmap(os.path.join(out, "sst.dat"), dtype="f4", mode="r+", shape=_CFG["shape"])
        mm[i] = sst
        mm.flush(); del mm
        if ql is not None:
            mq = np.memmap(os.path.join(out, "ql.dat"), dtype="u1", mode="r+", shape=_CFG["shape"])
            mq[i] = ql
            mq.flush(); del mq
        st = np.memmap(os.path.join(out, "stats.dat"), dtype="f4", mode="r+", shape=(_CFG["n"],))
        st[i] = frac
        st.flush(); del st
        return i, frac, ""
    except Exception as e:
        return i, np.nan, f"{type(e).__name__}: {e}"


def _worker_init(cfg):
    _CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["mur", "llc", "jaxa"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个（自检用）")
    ap.add_argument("--reset", action="store_true", help="忽略旧 done 标记，全部重做（改目标网格后用这个）")
    a = ap.parse_args()

    files, vers = _discover(a.source)
    if a.limit:
        files, vers = files[: a.limit], vers[: a.limit]
    n = len(files)
    out = os.path.join(ROOT, "cache", a.source)
    os.makedirs(out, exist_ok=True)
    shape = (n, *grids.SHAPE)

    # 预分配（已存在则复用，便于断点续跑）
    for k, dt in [("sst.dat", "f4")] + ([("ql.dat", "u1")] if a.source == "jaxa" else []):
        p = os.path.join(out, k)
        if not os.path.exists(p) or os.path.getsize(p) != int(np.prod(shape)) * np.dtype(dt).itemsize:
            with open(p, "wb") as fh:
                fh.truncate(int(np.prod(shape)) * np.dtype(dt).itemsize)
    stats_p = os.path.join(out, "stats.dat")            # 裸二进制，按 memmap 读写，不能存成 .npy
    if not os.path.exists(stats_p) or os.path.getsize(stats_p) != 4 * n:
        with open(stats_p, "wb") as fh:
            fh.truncate(4 * n)
    done_p = os.path.join(out, "done.npy")
    done = np.load(done_p) if os.path.exists(done_p) else np.zeros(n, bool)
    if done.shape != (n,):                      # 小样本自检留下的旧标记，尺寸不符就重建
        done = np.zeros(n, bool)
    if a.reset:
        done[:] = False
    json.dump([{"i": i, "path": p, "time": _parse_time(p, a.source), "ver": v}
               for i, (p, v) in enumerate(zip(files, vers))],
              open(os.path.join(out, "index.json"), "w"))

    cfg = dict(source=a.source, out=out, shape=shape, n=n)
    if a.source == "llc":
        cfg["llc_w"] = grids.load_llc_weights()
        cfg["llc_wet"] = sstdata.llc_wet_subset()

    todo = [(i, p) for i, p in enumerate(files) if not done[i]]
    print(f"[{a.source}] files {n}, todo {len(todo)}, workers {a.workers}, shape {shape}", flush=True)
    t0 = time.time()
    errs = []
    with mp.Pool(a.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for k, (i, frac, err) in enumerate(pool.imap_unordered(_read, todo, chunksize=4), 1):
            done[i] = True
            if err:
                errs.append((i, err))
            if k % 50 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  {el/60:.1f} min  eta {el/max(k,1)*(len(todo)-k)/60:.1f} min  err {len(errs)}", flush=True)
                np.save(done_p, done)
    np.save(done_p, done)
    print(f"[{a.source}] done in {(time.time()-t0)/60:.1f} min, errors {len(errs)}", flush=True)
    for i, e in errs[:10]:
        print(f"  err idx {i}: {e}", flush=True)


if __name__ == "__main__":
    main()
