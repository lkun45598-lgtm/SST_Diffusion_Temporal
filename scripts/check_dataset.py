"""Step 2 Check：Dataset 形状 / 掩码不变式 / 归一化 / 云洞比例 / 多帧连续性 / JAXA 无泄漏。
输出 outputs/reports/dataset_check.md
"""
import os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset

OUT = os.path.join(ROOT, "outputs", "reports", "dataset_check.md")
lines, fails = ["# Dataset Check（check_dataset.py）", ""], []


def ck(name, cond, info=""):
    lines.append(f"- [{'OK' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        fails.append(name)


def run(source, frames, n=40, patch=256):
    lines.append(f"## {source}  frames={frames}  patch={patch}")
    ds = SSTDataset(source, patch=patch, frames=frames, length=n, seed=1)
    lines.append(f"- 合法窗口起点 {len(ds.starts)} / {ds.N}")
    t0 = time.time()
    ratios, vis, xs = [], [], []
    for k in range(n):
        s = ds[k]
        T = frames
        for key in "x y V E L".split():
            ck(f"{key} 形状", s[key].shape == (T, 1, patch, patch) and s[key].dtype == torch.float32) if k == 0 else None
        assert all(torch.isfinite(s[key]).all() for key in "x y V E L".split()), "出现 NaN/Inf"
        V, E, L, x, y = s["V"], s["E"], s["L"], s["x"], s["y"]
        assert ((V == 0) | (V == 1)).all() and ((L == 0) | (L == 1)).all()
        assert (V * L).sum() == 0, "V 与 L 重叠"
        assert (V <= E).all() and (L <= E).all(), "V/L 超出 E"
        assert torch.equal(y, x * V), "y != x*V"
        if source == "jaxa":
            # 无泄漏：L 与 V 位置都必须是真实有效观测（x 在这些位置由真实值归一化，E 外为 0 占位）
            # 通过独立重读原缓存核对
            y0, x0 = s["yx"]
            i = int(np.searchsorted(ds.t, np.datetime64(s["t"])))
            fr, m = ds._frame(i)
            real = m[y0:y0 + patch, x0:x0 + patch]
            assert (L[0, 0].numpy().astype(bool) <= real).all(), "泄漏：L 落在真实缺测"
            assert (V[0, 0].numpy().astype(bool) <= real).all(), "泄漏：V 落在真实缺测"
        ratios.append(float(L.sum() / E.sum().clamp(min=1)))
        vis.append(float(V.sum() / E.sum().clamp(min=1)))
        xs.append(x[E.bool()].numpy())
    xv = np.concatenate(xs)
    ck("不变式（有限/二值/V∩L=∅/V,L⊆E/y=x·V" + ("/L,V⊆真实观测" if source == "jaxa" else "") + "）", True, f"{n} 样本")
    ck("归一化后量级合理", abs(xv.mean()) < 1.5 and 0.3 < xv.std() < 2.0,
       f"mean {xv.mean():.3f} std {xv.std():.3f}（跨时段/区域，非严格 0/1）")
    ck("遮挡比例落在设定区间", 0.05 < np.mean(ratios) < 0.9, f"L/E 平均 {np.mean(ratios):.2f}，范围 {min(ratios):.2f}–{max(ratios):.2f}")
    lines.append(f"- 平均取样 {(time.time()-t0)/n*1000:.0f} ms/样本，可见比例 V/E 平均 {np.mean(vis):.2f}")
    if frames > 1:
        s = ds[0]
        i = int(np.searchsorted(ds.t, np.datetime64(s["t"])))
        d = np.diff(ds.t[i:i + frames])
        ck("窗口内相邻帧恰好间隔一步", bool((d == d[0]).all()), f"间隔 {d[0]}")
    lines.append("")


if __name__ == "__main__":
    for src, T in [("mur", 1), ("llc", 1), ("llc", 11), ("jaxa", 1)]:
        try:
            run(src, T)
        except AssertionError as e:
            ck(f"{src} T={T} 断言", False, str(e)); lines.append("")
    lines.append(f"**结论：{'通过' if not fails else '失败 ' + str(fails)}**")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt)
    sys.exit(1 if fails else 0)
