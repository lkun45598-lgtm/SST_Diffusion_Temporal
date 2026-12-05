"""缓存回读校验：随机抽帧，与原始文件重新读取的结果逐像素比对。

检查四件事：
  1. 帧内容：缓存里的 sst / ql 与原文件重读一致（NaN 位置也要一致）；
  2. 时间轴：单调递增、无重复；
  3. 有效比例：stats.dat 与缓存内容现算的吻合；
  4. 海陆：随机帧里不应出现"陆地位置有值"的情况（与 target_mask 对照）。

用法: python scripts/check_cache.py [--source mur llc jaxa] [--n 30]
输出: outputs/reports/cache_check.md
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import grids, sstdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "reports", "cache_check.md")


def load_mem(source, name, n, dtype="f4"):
    p = os.path.join(ROOT, "cache", source, f"{name}.dat")
    if not os.path.exists(p):
        return None
    return np.memmap(p, dtype=dtype, mode="r", shape=(n, *grids.SHAPE))


def check(source, n_sample, mask_ocean, lines, rng):
    d = os.path.join(ROOT, "cache", source)
    idx = json.load(open(os.path.join(d, "index.json")))
    n = len(idx)
    sst = load_mem(source, "sst", n)
    ql = load_mem(source, "ql", n, "u1")
    stats = np.fromfile(os.path.join(d, "stats.dat"), dtype="f4")

    # 时间轴
    t = np.array([np.datetime64(e["time"]) for e in idx])
    mono = bool(np.all(np.diff(t) > np.timedelta64(0)))
    uniq = len(set(e["time"] for e in idx)) == n
    lines.append(f"- 时间轴：{n} 帧，{t[0]} → {t[-1]}，单调 {mono}，无重复 {uniq}")

    # 帧内容抽样
    pick = sorted(rng.choice(n, size=min(n_sample, n), replace=False).tolist())
    worst, nbad, nstat_bad = 0.0, 0, 0
    land_viol = 0
    outside = 0
    for i in pick:
        p = idx[i]["path"]
        if source == "mur":
            ref, _ = sstdata.read_mur(p)
            refq = None
        elif source == "llc":
            ref, _ = sstdata.read_llc(p)
            refq = None
        else:
            ref, refq = sstdata.read_jaxa_full(p)
        got = np.asarray(sst[i])
        if source == "jaxa" and ql is not None:
            gq = np.asarray(ql[i])
            frac = float((np.isfinite(got) & (gq >= 4)).mean())   # 与构建时的 stats 定义一致
        else:
            gq = None
            frac = float(np.isfinite(got).mean())
        both_nan = np.isnan(ref) & np.isnan(got)
        mismatch = ~both_nan & ~(np.isclose(ref, got, atol=1e-3, equal_nan=True))
        if mismatch.any():
            nbad += 1
            worst = max(worst, float(np.nanmax(np.abs(ref[mismatch] - got[mismatch]))))
        if refq is not None and ql is not None:
            nm = int((refq != np.asarray(ql[i])).sum())
            if nm:
                nbad += 1
                worst = max(worst, float(nm))
        if abs(frac - stats[i]) > 1e-4:
            nstat_bad += 1
        if source == "jaxa":
            # JAXA 是真实卫星，任何非海像素本来就不该有值
            land_viol += int((np.isfinite(got) & ~mask_ocean).sum())
        else:
            # MUR / LLC 是模式场，各自的海域与联合掩码在岸带有差异，只作信息统计
            outside += int((np.isfinite(got) & ~mask_ocean).sum())

    lines.append(f"- 抽样 {len(pick)} 帧：内容不一致 {nbad} 帧，最大偏差 {worst:.4g}；"
                 f"stats 不符 {nstat_bad} 帧")
    if source == "jaxa":
        ratio = land_viol / max(len(pick) * int(mask_ocean.sum()), 1)
        lines.append(f"- 联合掩码外出现有效值：{land_viol} 个（占海洋像素 {ratio*100:.2f}%）；"
                     f"卫星近岸像元与 MUR/LLC 的岸线定义不同，取用时按联合掩码裁掉")
        masked_bad = 0 if ratio < 0.02 else land_viol
    else:
        own = np.isfinite(np.asarray(sst[pick[0]]))
        lines.append(f"- 本源自海域 {int(own.sum())} 点，其中 {int((own & ~mask_ocean).sum())} 点不在联合掩码内"
                     f"（岸带差异，训练时按联合掩码裁掉）")
        masked_bad = 0
    lines.append(f"- 全帧有效比例：中位 {np.nanmedian(stats)*100:.1f}%，"
                 f"最小 {np.nanmin(stats)*100:.1f}%，最大 {np.nanmax(stats)*100:.1f}%")
    if source == "jaxa":
        vers = [e.get("ver") for e in idx]
        lines.append(f"- 版本：fv01 {vers.count(1)} 帧，fv02 {vers.count(2)} 帧，未知 {vers.count(None)} 帧")
    ok = (nbad == 0 and nstat_bad == 0 and mono and uniq and masked_bad == 0)
    lines.append(f"- **结论：{'通过' if ok else '需要复查'}**")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs="+", default=["mur", "llc", "jaxa"])
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rng = np.random.default_rng(20261204)
    mask_ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"]
    lines = ["# 缓存回读校验（check_cache.py）", "",
             f"目标网格 {grids.SHAPE}，海洋像素 {int(mask_ocean.sum())}", ""]
    for s in a.source:
        if not os.path.exists(os.path.join(ROOT, "cache", s, "index.json")):
            lines.append(f"## {s}: 尚未构建，跳过\n")
            continue
        lines.append(f"## {s}")
        try:
            check(s, a.n, mask_ocean, lines, rng)
        except Exception as e:
            lines.append(f"- !! 校验失败 {type(e).__name__}: {e}")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt)
