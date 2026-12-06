"""时序信息增益诊断（Step 6 前置，纯 CPU）。

问题：Stage 2 的 11 帧窗口，对某一帧的云洞像素，相邻帧到底能不能看见？
若相邻帧几乎看不见同一批像素，Temporal Adapter 就只能学到"平滑过渡"，
补不了信息空洞，投入算力没有意义。

做法：完全走 SSTDataset 的真实取样路径，反推云洞掩码 C = E & ~V，
统计每帧云洞像素在窗口其它帧中的可见比例。

用法：
  python scripts/check_temporal_gain.py --stage llc --n 40
  python scripts/check_temporal_gain.py --stage mur --n 40
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.dataset import SSTDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="llc", choices=["mur", "llc", "jaxa"])
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--frames", type=int, default=11)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()

    ds = SSTDataset(a.stage, patch=a.patch, frames=a.frames, length=10 ** 6,
                    seed=20261206,
                    center="visible", scale=1.244, ratio=(0.1, 0.8), split=a.split)

    T = a.frames
    # 每帧云洞：在其它帧里可见的比例
    per_frame = np.zeros(T)
    per_frame_cnt = np.zeros(T)
    any_vis = []          # 整窗都看不见的云洞像素占比
    ratios = []
    for k in range(a.n):
        it = ds[k]
        E = it["E"].numpy()[:, 0].astype(bool)          # 可信像素
        V = it["V"].numpy()[:, 0].astype(bool)          # 条件里可见
        C = E & ~V                                      # 云洞
        ocean = E.any(0)
        if C.sum() == 0:
            continue
        ratios.append(C.sum() / max(E.sum(), 1))
        # 像素在窗口内是否至少一帧可见
        vis_any = V.any(0)
        hole_any = C.any(0)
        if hole_any.sum():
            any_vis.append(float((hole_any & ~vis_any).sum()) / hole_any.sum())
        for t in range(T):
            h = C[t]
            if h.sum() == 0:
                continue
            others = np.delete(V, t, axis=0).any(0)
            per_frame[t] += float((h & others).sum())
            per_frame_cnt[t] += h.sum()

    print(f"=== {a.stage}  T={T}  split={a.split}  n={len(ratios)} 个有效窗口 ===")
    print(f"云洞占比（相对可信像素）均值 {np.mean(ratios):.3f}")
    print("\n每帧云洞像素在【其它帧】可见的比例：")
    for t in range(T):
        if per_frame_cnt[t]:
            print(f"  t={t:2d}  云洞 {int(per_frame_cnt[t]/max(len(ratios),1)):6d} px  "
                  f"其它帧可见 {per_frame[t]/per_frame_cnt[t]*100:5.1f}%")
    print(f"\n整个窗口内【任何一帧都看不见】的云洞像素占比：{np.mean(any_vis)*100:.1f}%")
    print("（这一部分即使给 T 帧也补不了，是真正的信息空洞）")


if __name__ == "__main__":
    main()
