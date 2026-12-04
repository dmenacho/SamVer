"""SAM3 vs SAM2 per class, from the full-test-set results in results/*.csv (no GPU or data needed).

Usage:  python analysis/compare_results.py [results_dir] [out_dir]     (defaults: results, outputs/analysis/results)
Writes per_class_comparison.csv and per_class_comparison.png.
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = sys.argv[1] if len(sys.argv) > 1 else "results"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/analysis/results"
os.makedirs(out, exist_ok=True)


def read(path):
    rows = {r["class"]: r for r in csv.DictReader(open(path))}
    per = {c: (float(r["IoU"]), float(r["accuracy"])) for c, r in rows.items()
           if c not in ("mIoU", "mAcc", "overall_accuracy")}
    tot = dict(mIoU=float(rows["mIoU"]["IoU"]), mAcc=float(rows["mAcc"]["accuracy"]),
               oAcc=float(rows["overall_accuracy"]["accuracy"]))
    return per, tot


datasets = [("wildscenes", "WildScenes"), ("semantickitti", "SemanticKITTI")]
fig, axes = plt.subplots(2, 1, figsize=(11, 8.5))
with open(os.path.join(out, "per_class_comparison.csv"), "w") as f:
    f.write("dataset,class,SAM2_IoU,SAM3_IoU,IoU_diff,SAM2_acc,SAM3_acc,acc_diff\n")
    for ax, (ds, title) in zip(axes, datasets):
        p2, t2 = read(os.path.join(res, f"{ds}_sam2.csv"))
        p3, t3 = read(os.path.join(res, f"{ds}_sam3.csv"))
        classes = sorted(p2, key=lambda c: p3[c][0] - p2[c][0])
        d_iou = np.array([p3[c][0] - p2[c][0] for c in classes])
        for c in classes:
            f.write(f"{ds},{c},{p2[c][0]:.2f},{p3[c][0]:.2f},{p3[c][0] - p2[c][0]:+.2f},"
                    f"{p2[c][1]:.2f},{p3[c][1]:.2f},{p3[c][1] - p2[c][1]:+.2f}\n")
        f.write(f"{ds},mIoU,{t2['mIoU']:.2f},{t3['mIoU']:.2f},{t3['mIoU'] - t2['mIoU']:+.2f},,,\n")
        f.write(f"{ds},mAcc,,,,{t2['mAcc']:.2f},{t3['mAcc']:.2f},{t3['mAcc'] - t2['mAcc']:+.2f}\n")
        f.write(f"{ds},overall_acc,,,,{t2['oAcc']:.2f},{t3['oAcc']:.2f},{t3['oAcc'] - t2['oAcc']:+.2f}\n")
        colors = np.where(d_iou >= 0, "#e6730d", "#1f77b4")
        bars = ax.bar(classes, d_iou, color=colors)
        for b, c in zip(bars, classes):
            ax.text(b.get_x() + b.get_width() / 2, 0, f"{p2[c][0]:.0f}→{p3[c][0]:.0f}", rotation=90,
                    ha="center", va="bottom" if b.get_height() < 0 else "top", fontsize=7, color="#333")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("IoU SAM3 − SAM2 (points)")
        ax.set_title(f"{title}: mIoU SAM2 {t2['mIoU']:.2f} → SAM3 {t3['mIoU']:.2f} "
                     f"(orange = SAM3 better, blue = SAM2 better; labels: IoU SAM2→SAM3)", fontsize=10)
        ax.tick_params(axis="x", rotation=40)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
fig.tight_layout()
fig.savefig(os.path.join(out, "per_class_comparison.png"), dpi=150)
print(open(os.path.join(out, "per_class_comparison.csv")).read())
