"""合并 8 分片的全测试集评估结果，输出总体 / 分档 / 分月统计。

用法：
  python scripts/summarize_fulltest.py --eval-dir outputs/reports/eval --pattern 'ft8_g*.json' \
      --out outputs/reports/20261208_fulltest
"""
import argparse, glob, json, os

import numpy as np


def bucket(v):
    return "empty" if v == 0 else ("near" if v <= 0.05 else ("mid" if v <= 0.2 else "obs"))


BINS = ["empty", "near", "mid", "obs"]
BIN_LABEL = {"empty": "=0", "near": "(0,5%]", "mid": "(5%,20%]", "obs": ">20%"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="outputs/reports/eval")
    ap.add_argument("--pattern", default="ft8_g*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--monthly", action="store_true", help="按月分组（需要 --dates）")
    a = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(a.eval_dir, a.pattern))):
        rows += json.load(open(f))
    keys = sorted({r["key"] for r in rows})
    samples = sorted({r["sample"] for r in rows})
    print(f"合并 {len(rows)} 行：{len(samples)} 个 case，键 {keys}")

    json.dump(rows, open(os.path.join(a.out, "full_test_merged.json"), "w"),
              ensure_ascii=False, indent=1)

    md = ["# 全测试集评估（863 起点，K=8，32 步，`split test`）", "",
          f"- 合并 {len(samples)} 个 case，指标只在 L 区（被遮挡且有真值）、单位 °C",
          "- 分档按目标帧 patch 可见率", ""]

    # ---- 总体 ----
    md += ["## 总体", "",
           "| 方法 | RMSE | MAE | VRMSE | 梯度相对误差 | 方向误差(°) | 高频占比 | 真值高频 |",
           "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        s = [r for r in rows if r["key"] == k]
        f = lambda n: float(np.nanmean([r[n] for r in s]))
        md.append(f"| {k} | {f('rmse'):.3f} | {f('mae'):.3f} | {f('vrmse'):.3f} | "
                  f"{f('mag_rel_err'):.3f} | {f('ang_err_deg'):.1f} | {f('hi'):.4f} | {f('gt_hi'):.4f} |")

    # ---- 按可见率分档 ----
    md += ["", "## 按目标帧可见率分档（RMSE °C，括号内样本数）", "",
           "| 方法 | " + " | ".join(BIN_LABEL[b] for b in BINS) + " |",
           "|---|" + "---|" * len(BINS)]
    for k in keys:
        cells = []
        for b in BINS:
            v = [r["rmse"] for r in rows if r["key"] == k and bucket(r["vis"]) == b]
            v = [q for q in v if q == q]
            cells.append(f"{np.mean(v):.3f} ({len(v)})" if v else "–")
        md.append(f"| {k} | " + " | ".join(cells) + " |")

    # ---- 分档内的细尺度指标（只看模型）----
    model = [r for r in rows if r["key"] == "sample"]
    md += ["", "## 模型细尺度指标（按可见率分档）", "",
           "| 档 | n | RMSE | 梯度相对误差 | 方向误差(°) | 高频占比 | 真值高频 |",
           "|---|---|---|---|---|---|---|"]
    for b in BINS:
        s = [r for r in model if bucket(r["vis"]) == b]
        if not s:
            continue
        f = lambda n: float(np.nanmean([r[n] for r in s]))
        md.append(f"| {BIN_LABEL[b]} | {len(s)} | {f('rmse'):.3f} | {f('mag_rel_err'):.3f} | "
                  f"{f('ang_err_deg'):.1f} | {f('hi'):.4f} | {f('gt_hi'):.4f} |")

    # ---- 误差分布 ----
    rmse = np.array([r["rmse"] for r in model if r["rmse"] == r["rmse"]])
    md += ["", "## 模型 RMSE 分布", "",
           f"- 中位数 {np.median(rmse):.3f}，均值 {rmse.mean():.3f}，"
           f"p10 {np.percentile(rmse, 10):.3f}，p90 {np.percentile(rmse, 90):.3f}，"
           f"p99 {np.percentile(rmse, 99):.3f}，最大 {rmse.max():.3f}",
           f"- 大于 1 °C 的 case：{(rmse > 1).sum()} / {len(rmse)}"
           f"（{(rmse > 1).mean():.1%}）"]

    path = os.path.join(a.out, "summary.md")
    open(path, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n写出 {path}")


if __name__ == "__main__":
    main()
