"""Per-class IoU / accuracy + mIoU, mAcc and overall accuracy from an evaluation metrics.csv.

Usage:  python evaluation/compute_metrics.py <wildscenes|semantickitti> <eval_run_dir>/metrics.csv > per_class.csv

Where the numbers come from:
  During evaluation Vernata accumulates, over all points of all scans, the true positives / false positives /
  false negatives of every class (vernata/source/vernata_utils/metrics/core.py: DistanceJaccardIndex and
  DistanceAccuracy, "overall" = all distances). It writes the per-class values into metrics.csv:
      IoU_c = TP_c / (TP_c + FP_c + FN_c)          accuracy_c = TP_c / (TP_c + FN_c)
  This script reads those per-class values and computes the totals:
      mIoU = mean over classes of IoU_c            mAcc = mean over classes of accuracy_c
      overall accuracy = correctly labelled points / all labelled points (logged by Vernata)
  Points with label -1 (unlabelled) are ignored everywhere.
"""

import csv
import sys

dataset, metrics_csv = sys.argv[1], sys.argv[2]
base = f"val/seg/{dataset}/max/original/linear"
iou_key = f"val_dist/seg/{dataset}/max/original/linear/distance_mIoU/overall/per_class/"
acc_key = f"val_dist/seg/{dataset}/max/original/linear/distance_accuracy/overall/per_class/"

# The evaluation writes one row with the validation results; take the last row that has them.
rows = [r for r in csv.DictReader(open(metrics_csv)) if r.get(f"{base}/mIoU")]
row = rows[-1]

classes = [k[len(iou_key):] for k in row if k.startswith(iou_key)]
iou = {c: float(row[iou_key + c]) for c in classes}
acc = {c: float(row[acc_key + c]) for c in classes}

print("class,IoU,accuracy")
for c in classes:
    print(f"{c},{100 * iou[c]:.2f},{100 * acc[c]:.2f}")
miou = sum(iou.values()) / len(classes)
macc = sum(acc.values()) / len(classes)
print(f"mIoU,{100 * miou:.2f},")
print(f"mAcc,,{100 * macc:.2f}")
print(f"overall_accuracy,,{100 * float(row[f'{base}/accuracy']):.2f}")
# Same totals as logged by Vernata (sanity check, goes to the terminal only)
print(
    f"[check] logged mIoU {100 * float(row[f'{base}/mIoU']):.2f}, logged mAcc {100 * float(row[f'{base}/maccuracy']):.2f}",
    file=sys.stderr,
)
