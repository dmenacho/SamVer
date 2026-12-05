# Visualization and analysis

Easiest way to run everything: open `SamVer_Colab.ipynb` in Colab (T4 GPU) and run the cells in order.

## 1. Save per-point predictions
`evaluation/evaluate.sh` saves one `.npz` per scan when you set `SAVE_PREDS=1`
(`coord`, ground-truth `label`, predicted `pred`, softmax `conf`):

```bash
CUDA_VISIBLE_DEVICES=0 NAME=sk_sam3 SAVE_PREDS=1 bash evaluation/evaluate.sh semantickitti <ckpt> <test_data>
# -> outputs/eval/preds/sk_sam3/<scan>.npz   (PRED_EVERY=N keeps every N-th scan, BATCH=2 if out of memory)
```
To evaluate on fewer scans: `python evaluation/make_subset.py <test_data> <local_copy> 5` (every 5th shard).

## 2. Analysis (CPU, numpy/scipy/matplotlib)
```bash
python analysis/compare_results.py                       # SAM3 vs SAM2 per class, full test sets (results/*.csv)
python analysis/analyze_boundaries.py semantickitti outputs/analysis/sk \
    SAM2=outputs/eval/preds/sk_sam2 SAM3=outputs/eval/preds/sk_sam3 --radius 0.3
```
A point is a **boundary** point if a point of a different ground-truth class is within `--radius` m (3D), else
**interior**. For each group, IoU / accuracy come from a confusion matrix summed over all points of all scans,
the same way as the main evaluation. Outputs: `summary.csv`, `per_class_region.csv`, `dist_to_boundary.csv`,
`range.csv`, `model_agreement.csv`, and plots (`region_summary.png`, `acc_vs_boundary_distance.png`,
`per_class_region_iou.png`, `per_class_diff.png`, `range.png`, `confusion_boundary_<model>.png`).

## 3. Pictures
```bash
python analysis/visualize.py semantickitti outputs/vis/sk SAM2=outputs/eval/preds/sk_sam2 SAM3=outputs/eval/preds/sk_sam3 --auto 6
```
Picks the scans where the models disagree most, plus the worst and best scan (`scan_ranking.csv` lists all),
and writes, as isometric views:
- `<scan>_pred.png`: ground truth and each model's prediction; the legend lists only the classes in that scan's ground truth
- `<scan>_errors.png`: each model's errors (red), plus a direct comparison of the last model against the first,
  with its own legend: blue = improved, red = worse, dark grey = both wrong, light grey = both right
- `<scan>.html`: interactive 3D view, dropdown to switch the colouring

Options: `--scans a.npz b.npz`, `--crop 30` (only points within 30 m of the sensor; 0 = whole scan),
`--azim 225` / `--elev 35.26` (view direction; 35.26 is isometric).
