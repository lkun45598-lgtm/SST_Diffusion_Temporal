"""T2 Check：12 帧时空重建的 Dataset 改动（target="last" / min_vis=False / global_in=True）。

  1. 默认参数（target=all, min_vis=True, global_in=False）与改动前代码逐位一致（由调用方传入
     改动前的输出文件，见 --ref；生成方法：git stash 后用 --dump 跑一遍）；
  2. target=last：L 只在第 T 帧非零；第 T 帧 L = E∧C；过去帧 x 只在 V 处非零（云下不给真值）；
     y = x·V；V∩L=∅；V,L ⊆ E；全部有限；
  3. 云洞缺失率按第 T 帧计：L[T-1]/E[T-1] 落在 ratio 区间（或兜底时最接近）；
  4. 全局输入 Gx 形状 (T,3,gy,gx)、有限、覆盖率/海域比例 ∈ [0,1]、无观测格均值通道为 0；
  5. 整场掩码与 patch 掩码逐位一致：_full_masks 裁到 patch 位置 = 样本里的 V、E；
  6. 零泄漏：把整场云下真值（E∧¬V）改成 99 °C，Gx 逐位不变（并核对确实投毒了像素）；
  7. min_vis=False 时确实出现第 T 帧可见像素极少的样本（门槛已去掉）。
CPU 即可。输出 outputs/reports/dataset_t12_check.md
"""
import argparse, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.dataset import SSTDataset, MIN_VIS, MIN_VIS_PX

OUT = os.path.join(ROOT, "outputs", "reports", "dataset_t12_check.md")
KEYS = ("x", "y", "V", "E", "L")
lines, fails = ["# Dataset T2 Check（check_dataset_t12.py）", ""], []


def ck(name, cond, info=""):
    lines.append(f"- [{'OK' if cond else 'FAIL'}] {name} {info}")
    print(lines[-1], flush=True)
    if not cond:
        fails.append(name)


def legacy_cases():
    """与改动前比较用的固定样本：(source, frames, center, seed, n)。"""
    return [("mur", 1, "visible", 7, 6), ("llc", 12, "global", 7, 4), ("llc", 1, "visible", 3, 4)]


def dump(path):
    out = {}
    for src, T, c, seed, n in legacy_cases():
        ds = SSTDataset(src, patch=256, frames=T, length=n, seed=seed, center=c, split="train")
        for k in range(n):
            s = ds[k]
            for key in KEYS:
                out[f"{src}_{T}_{c}_{k}_{key}"] = s[key].numpy()
            out[f"{src}_{T}_{c}_{k}_mu"] = np.float32(s["mu"])
    np.savez_compressed(path, **out)
    print("写出", path)


class _Poisoned:
    """包一层 sst memmap：指定帧的非可见像素改成 99 °C。"""

    def __init__(self, base, frames):
        self.base, self.frames = base, frames

    def __getitem__(self, i):
        return self.frames.get(i, np.asarray(self.base[i])) if isinstance(i, (int, np.integer)) \
            else self.base[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="", help="只把默认参数的输出写到该文件（在改动前代码上跑）")
    ap.add_argument("--ref", default="", help="改动前代码的输出文件，用于逐位对比")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    if a.dump:
        dump(a.dump)
        return

    # 1. 默认行为逐位不变
    lines.append("## 1. 默认参数与改动前逐位一致")
    if a.ref:
        ref = np.load(a.ref)
        worst = 0.0
        for src, T, c, seed, n in legacy_cases():
            ds = SSTDataset(src, patch=256, frames=T, length=n, seed=seed, center=c, split="train")
            for k in range(n):
                s = ds[k]
                for key in KEYS:
                    d = np.abs(s[key].numpy() - ref[f"{src}_{T}_{c}_{k}_{key}"]).max()
                    worst = max(worst, float(d))
                worst = max(worst, abs(float(s["mu"]) - float(ref[f"{src}_{T}_{c}_{k}_mu"])))
        ck("默认参数（mur T1 / llc T12 / llc T1，含 center=visible）逐位一致", worst == 0.0,
           f"max|Δ|={worst:.2e}")
    else:
        ck("默认参数逐位一致（未提供 --ref，跳过）", False, "必须提供 --ref")

    # 2–7. 新模式
    T, P, ratio = 12, 256, (0.0, 1.0)
    ds = SSTDataset("llc", patch=P, frames=T, length=a.n, seed=11, center="global", split="train",
                    ratio=ratio, target="last", min_vis=False, global_in=True)
    gy, gx = ds.gin_shape
    lines.append(f"\n## 2–7. llc T={T} target=last min_vis=False global_in=True  Gx {gy}×{gx}")
    bad = {k: 0 for k in ("shape", "finite", "L_last_only", "L_eq", "past_x", "y", "VL", "sub",
                          "gx_shape", "gx_range", "gx_zero", "crop", "leak")}
    low_vis, ratios, pois_px = 0, [], []
    for k in range(a.n):
        s = ds[k]
        x, y, V, E, L = (s[key].numpy()[:, 0] for key in KEYS)
        if any(s[key].shape != (T, 1, P, P) for key in KEYS):
            bad["shape"] += 1
        if not all(np.isfinite(s[key].numpy()).all() for key in KEYS):
            bad["finite"] += 1
        if L[:-1].any():
            bad["L_last_only"] += 1
        if not np.array_equal(V * L, np.zeros_like(V)) or (V > E).any() or (L > E).any():
            bad["sub"] += 1
        if not np.array_equal(y, x * V):
            bad["y"] += 1
        if (x[:-1][V[:-1] == 0] != 0).any():
            bad["past_x"] += 1                                # 过去帧云下必须为 0（不给真值）
        # 第 T 帧：L = E ∧ ¬V
        if not np.array_equal(L[-1].astype(bool), E[-1].astype(bool) & ~V[-1].astype(bool)):
            bad["L_eq"] += 1
        ratios.append(L[-1].sum() / max(E[-1].sum(), 1))
        if V[-1].sum() < max(MIN_VIS_PX, MIN_VIS * E[-1].sum()):
            low_vis += 1
        # 全局输入
        G = s["Gx"].numpy()
        if G.shape != (T, 3, gy, gx):
            bad["gx_shape"] += 1
        if not np.isfinite(G).all() or G[:, 1:].min() < 0 or G[:, 1:].max() > 1 + 1e-6:
            bad["gx_range"] += 1
        if (G[:, 0][G[:, 1] == 0] != 0).any():
            bad["gx_zero"] += 1
        # 5. 整场掩码裁到 patch = 样本掩码
        y0, x0 = s["yx"]
        i = int(np.searchsorted(ds.t, np.datetime64(s["t"])))
        # 用样本自己的随机数复现 j：重新走一遍 __getitem__ 太绕，改为直接核对 V/E 与整场重建一致
        # —— 从 Gx 无法反推 j，所以这里在数据集内部取 j：
        rng_j = _recover_j(ds, k)
        xs_f, E_f, V_f = ds._full_masks(i, rng_j)
        sl = (slice(None), slice(y0, y0 + P), slice(x0, x0 + P))
        if not (np.array_equal(V_f[sl], V.astype(bool)) and np.array_equal(np.asarray(E_f)[sl], E.astype(bool))):
            bad["crop"] += 1
        # 6. 零泄漏：整场"有真值但被云遮"的像素（E∧¬V）改 99 °C。只能改这些位置：
        #    陆地/NaN 处若也改成 99，_frame 的 isfinite 会把它当成有效像素，E 本身就变了，
        #    那测的是"海陆掩码变了"而不是"云下真值是否泄漏"（首版检查即因此误报）。
        pois = {}
        for t in range(T):
            f = np.array(xs_f[t], copy=True)
            f[np.asarray(E_f[t]) & ~V_f[t]] = 99.0
            pois[i + t] = f
        orig = ds.sst
        ds.sst = _Poisoned(orig, pois)
        try:
            G2 = ds._global_lowres(i, rng_j)
        finally:
            ds.sst = orig
        n_pois = int(sum((np.asarray(E_f[t]) & ~V_f[t]).sum() for t in range(T)))
        if n_pois == 0 or not np.array_equal(G, G2):
            bad["leak"] += 1                                # n_pois=0 说明没测到东西，同样算失败
        pois_px.append(n_pois)
    n = a.n
    ck("形状 (T,1,P,P) / 全部有限", bad["shape"] == 0 and bad["finite"] == 0, f"{n} 样本")
    ck("L 只在第 T 帧非零", bad["L_last_only"] == 0, f"违例 {bad['L_last_only']}/{n}")
    ck("第 T 帧 L = E ∧ ¬V", bad["L_eq"] == 0, f"违例 {bad['L_eq']}/{n}")
    ck("过去帧云下 x = 0（不给真值）", bad["past_x"] == 0, f"违例 {bad['past_x']}/{n}")
    ck("y = x·V；V∩L=∅；V,L ⊆ E", bad["y"] == 0 and bad["sub"] == 0, f"违例 {bad['y'] + bad['sub']}/{n}")
    ck("Gx 形状 (T,3,gy,gx)", bad["gx_shape"] == 0)
    ck("Gx 有限，覆盖率/海域比例 ∈ [0,1]", bad["gx_range"] == 0)
    ck("Gx 无观测格均值通道 = 0", bad["gx_zero"] == 0)
    ck("整场掩码裁到 patch 与样本 V/E 逐位一致", bad["crop"] == 0, f"违例 {bad['crop']}/{n}")
    ck("零泄漏：云下真值（E∧¬V）改 99 °C 后 Gx 逐位不变", bad["leak"] == 0,
       f"违例 {bad['leak']}/{n}，每样本投毒像素 {min(pois_px)}–{max(pois_px)}")
    lines.append(f"- 第 T 帧缺失率 L/E：均值 {np.mean(ratios):.2f}，范围 {min(ratios):.2f}–{max(ratios):.2f}")
    ck("min_vis=False：出现第 T 帧可见像素低于旧门槛的样本", low_vis > 0, f"{low_vis}/{n}")

    # 3. 缺失率按第 T 帧：窄区间下第 T 帧应落在区间内（第 0 帧则不一定）
    ds_r = SSTDataset("llc", patch=P, frames=T, length=8, seed=5, center="global", split="train",
                      ratio=(0.55, 0.65), target="last", min_vis=False)
    rl, r0 = [], []
    for k in range(8):
        s = ds_r[k]
        E_, L_, V_ = (s[key].numpy()[:, 0] for key in ("E", "L", "V"))
        rl.append(L_[-1].sum() / max(E_[-1].sum(), 1))
        r0.append(((E_[0] > 0) & (V_[0] == 0)).sum() / max(E_[0].sum(), 1))
    inside = sum(0.55 - 1e-6 <= r <= 0.65 + 1e-6 for r in rl)
    ck("缺失率按第 T 帧计（ratio 0.55–0.65）", inside == 8,
       f"第 T 帧 {np.round(rl, 3).tolist()}；第 0 帧 {np.round(r0, 3).tolist()}")

    lines.append("")
    lines.append(f"**结论：{'通过' if not fails else '失败 ' + str(fails)}**")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(lines))
    print(lines[-1])
    sys.exit(1 if fails else 0)


def _recover_j(ds, k):
    """按 __getitem__ 的同一随机序列复现所用 JAXA 帧号 j（只读，不改数据集状态）。"""
    import training.dataset as D
    rec = {}
    orig = D.get_bank

    class _Spy:
        def __init__(self, b):
            self.b = b

        def sample(self, *args, **kw):
            m, j = self.b.sample(*args, **{**kw, "return_index": True})
            rec["j"] = j
            return (m, j) if kw.get("return_index") else m

        def __getattr__(self, n):
            return getattr(self.b, n)

    gi = ds.global_in
    D.get_bank = lambda: _Spy(orig())
    ds.global_in = False                          # 复现时不用算全局输入
    try:
        ds[k]
    finally:
        D.get_bank = orig
        ds.global_in = gi
    return rec["j"]


if __name__ == "__main__":
    main()
