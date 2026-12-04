"""Region vs boundary analysis of the per-point predictions saved by evaluation/evaluate.sh (SAVE_PREDS=1).

Usage:
  python analysis/analyze_boundaries.py <wildscenes|semantickitti> <out_dir> NAME=PRED_DIR [NAME=PRED_DIR ...]
      [--radius 0.3] [--max-scans 0]
Example:
  python analysis/analyze_boundaries.py semantickitti outputs/analysis/sk \
      SAM2=outputs/eval/preds/sk_sam2 SAM3=outputs/eval/preds/sk_sam3

Definitions (only labelled points, label != -1, are used):
  d_b(p)    = distance from point p to the nearest point with a DIFFERENT ground-truth label
              ("distance to the boundary"), computed in 3D in the sensor frame.
  boundary  = d_b <= radius (default 0.3 m);  interior = d_b > radius.
  Every score is computed from a confusion matrix summed over all points of all scans, exactly like the
  main evaluation (IoU = TP / (TP + FP + FN), acc = TP / (TP + FN)), but restricted to one group of points.
  Only scans present in every PRED_DIR are used, so all models are scored on the same points.

Outputs in <out_dir>:
  summary.csv            mIoU / mAcc / overall acc / mean confidence per model and region (all, interior, boundary)
  per_class_region.csv   per-class IoU per model and region (+ number of points)
  dist_to_boundary.csv   accuracy and mean confidence per distance-to-boundary bin
  range.csv              accuracy and mIoU per distance-from-sensor bin
  model_agreement.csv    (2+ models) where models agree / only one of them is right, per region
  *.png                  the plots
"""

import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES  # noqa: E402

DIST_BINS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, np.inf]
RANGE_BINS = [0.0, 10.0, 20.0, 30.0, 40.0, np.inf]


def dist_to_other_label(coord: np.ndarray, label: np.ndarray) -> np.ndarray:
    """For each point, the distance to the nearest point that has a different label."""
    d = np.full(len(label), np.inf, dtype=np.float32)
    for c in np.unique(label):
        mine, other = label == c, label != c
        if other.any():
            d[mine], _ = cKDTree(coord[other]).query(coord[mine], k=1, workers=-1)
    return d


def confusion(gt: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(gt * n + pred, minlength=n * n).reshape(n, n)


def scores(cm: np.ndarray) -> dict:
    """IoU / acc per class + totals. Classes with no ground-truth points are left out of the means
    (NaN), so a small subset or a region without a class does not count as 0."""
    tp = np.diag(cm).astype(np.float64)
    gt = cm.sum(1).astype(np.float64)
    pr = cm.sum(0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(gt > 0, tp / (gt + pr - tp), np.nan)
        acc = np.where(gt > 0, tp / gt, np.nan)
    total = cm.sum()
    return dict(
        iou=iou, acc=acc, gt=gt,
        mIoU=np.nanmean(iou) if np.isfinite(iou).any() else np.nan,
        mAcc=np.nanmean(acc) if np.isfinite(acc).any() else np.nan,
        oAcc=tp.sum() / total if total else np.nan,
        n=int(total),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(CLASSES))
    ap.add_argument("out_dir")
    ap.add_argument("models", nargs="+", help="NAME=PRED_DIR")
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--max-scans", type=int, default=0, help="0 = all common scans")
    args = ap.parse_args()

    classes = CLASSES[args.dataset]
    nc = len(classes)
    models = dict(m.split("=", 1) for m in args.models)
    names = list(models)
    os.makedirs(args.out_dir, exist_ok=True)

    scan_sets = [{f for f in os.listdir(d) if f.endswith(".npz")} for d in models.values()]
    scans = sorted(set.intersection(*scan_sets))
    if args.max_scans:
        scans = scans[:: max(1, len(scans) // args.max_scans)][: args.max_scans]
    if not scans:
        sys.exit("No scan is present in every prediction folder.")
    print(f"{len(scans)} common scans ({', '.join(f'{n}: {len(s)}' for n, s in zip(names, scan_sets))})")

    regions = ["all", "interior", "boundary"]
    nd, nr = len(DIST_BINS) - 1, len(RANGE_BINS) - 1
    cm = {m: {r: np.zeros((nc, nc), np.int64) for r in regions} for m in names}
    cm_range = {m: [np.zeros((nc, nc), np.int64) for _ in range(nr)] for m in names}
    dist_ok = {m: np.zeros(nd) for m in names}
    dist_conf = {m: np.zeros(nd) for m in names}
    dist_n = np.zeros(nd)
    conf_sum = {m: {r: 0.0 for r in regions} for m in names}
    # agreement: [region][pattern] where pattern is a tuple of "right/wrong" per model
    agree = {r: {} for r in regions}

    for i, scan in enumerate(scans):
        data = {m: np.load(os.path.join(d, scan)) for m, d in models.items()}
        ref = data[names[0]]
        coord, label = ref["coord"], ref["label"].astype(np.int64)
        for m in names[1:]:
            if len(data[m]["label"]) != len(label) or not np.array_equal(data[m]["label"], ref["label"]):
                sys.exit(f"{scan}: {m} has different points/labels than {names[0]}; were they run on the same data?")
        keep = label >= 0
        coord, label = coord[keep], label[keep]
        if len(label) == 0:
            continue
        d_b = dist_to_other_label(coord, label)
        is_b = d_b <= args.radius
        masks = {"all": np.ones_like(is_b), "interior": ~is_b, "boundary": is_b}
        dbin = np.clip(np.digitize(d_b, DIST_BINS) - 1, 0, nd - 1)
        rbin = np.clip(np.digitize(np.linalg.norm(coord, axis=1), RANGE_BINS) - 1, 0, nr - 1)
        dist_n += np.bincount(dbin, minlength=nd)

        right = {}
        for m in names:
            pred = data[m]["pred"][keep].astype(np.int64)
            conf = data[m]["conf"][keep].astype(np.float64)
            ok = pred == label
            right[m] = ok
            for r, mk in masks.items():
                cm[m][r] += confusion(label[mk], pred[mk], nc)
                conf_sum[m][r] += conf[mk].sum()
            dist_ok[m] += np.bincount(dbin, weights=ok, minlength=nd)
            dist_conf[m] += np.bincount(dbin, weights=conf, minlength=nd)
            for b in range(nr):
                mk = rbin == b
                cm_range[m][b] += confusion(label[mk], pred[mk], nc)
        if len(names) >= 2:
            code = np.zeros(len(label), np.int64)
            for j, m in enumerate(names):
                code |= right[m].astype(np.int64) << j
            for r, mk in masks.items():
                for c, cnt in zip(*np.unique(code[mk], return_counts=True)):
                    agree[r][int(c)] = agree[r].get(int(c), 0) + int(cnt)
        if (i + 1) % 50 == 0 or i + 1 == len(scans):
            print(f"  {i + 1}/{len(scans)} scans")

    # ---------------- tables ----------------
    S = {m: {r: scores(cm[m][r]) for r in regions} for m in names}
    with open(os.path.join(args.out_dir, "summary.csv"), "w") as f:
        f.write("model,region,points,share_of_points,mIoU,mAcc,overall_acc,mean_conf\n")
        for m in names:
            for r in regions:
                s = S[m][r]
                f.write(f"{m},{r},{s['n']},{100 * s['n'] / S[m]['all']['n']:.2f},{100 * s['mIoU']:.2f},"
                        f"{100 * s['mAcc']:.2f},{100 * s['oAcc']:.2f},{100 * conf_sum[m][r] / max(s['n'], 1):.2f}\n")
    with open(os.path.join(args.out_dir, "per_class_region.csv"), "w") as f:
        f.write("class," + ",".join(f"{m}_{r}_IoU" for m in names for r in regions)
                + ",points_interior,points_boundary\n")
        for c, cname in enumerate(classes):
            vals = [S[m][r]["iou"][c] for m in names for r in regions]
            f.write(cname + "," + ",".join("" if np.isnan(v) else f"{100 * v:.2f}" for v in vals)
                    + f",{int(S[names[0]]['interior']['gt'][c])},{int(S[names[0]]['boundary']['gt'][c])}\n")
    with open(os.path.join(args.out_dir, "dist_to_boundary.csv"), "w") as f:
        f.write("bin_m,points," + ",".join(f"{m}_acc,{m}_conf" for m in names) + "\n")
        for b in range(nd):
            n = max(dist_n[b], 1)
            f.write(f"{DIST_BINS[b]}-{DIST_BINS[b + 1]},{int(dist_n[b])},"
                    + ",".join(f"{100 * dist_ok[m][b] / n:.2f},{100 * dist_conf[m][b] / n:.2f}" for m in names) + "\n")
    with open(os.path.join(args.out_dir, "range.csv"), "w") as f:
        f.write("range_m,points," + ",".join(f"{m}_mIoU,{m}_acc" for m in names) + "\n")
        for b in range(nr):
            ss = {m: scores(cm_range[m][b]) for m in names}
            f.write(f"{RANGE_BINS[b]}-{RANGE_BINS[b + 1]},{ss[names[0]]['n']},"
                    + ",".join(f"{100 * ss[m]['mIoU']:.2f},{100 * ss[m]['oAcc']:.2f}" for m in names) + "\n")
    if len(names) >= 2:
        with open(os.path.join(args.out_dir, "model_agreement.csv"), "w") as f:
            f.write("region,pattern,points,share\n")
            for r in regions:
                tot = sum(agree[r].values())
                for c in sorted(agree[r]):
                    pat = " ".join(f"{m}:{'right' if c >> j & 1 else 'wrong'}" for j, m in enumerate(names))
                    f.write(f"{r},{pat},{agree[r][c]},{100 * agree[r][c] / tot:.2f}\n")
    np.savez(os.path.join(args.out_dir, "confusion.npz"),
             **{f"{m}_{r}": cm[m][r] for m in names for r in regions})

    # ---------------- plots ----------------
    plot(args, names, classes, S, dist_ok, dist_conf, dist_n, cm_range, regions)

    print(open(os.path.join(args.out_dir, "summary.csv")).read())
    print("Wrote", args.out_dir)


def plot(args, names, classes, S, dist_ok, dist_conf, dist_n, cm_range, regions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = args.out_dir
    title = {"wildscenes": "WildScenes", "semantickitti": "SemanticKITTI"}[args.dataset]
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # 1. mIoU / overall acc by region
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    w = 0.8 / len(names)
    for ax, key, lab in [(axes[0], "mIoU", "mIoU (%)"), (axes[1], "oAcc", "Overall accuracy (%)")]:
        for j, m in enumerate(names):
            v = [100 * S[m][r][key] for r in regions]
            bars = ax.bar(np.arange(3) + (j - (len(names) - 1) / 2) * w, v, w, label=m, color=cols[j])
            ax.bar_label(bars, fmt="%.1f", fontsize=8)
        ax.set_xticks(range(3), [f"{r}\n({100 * S[names[0]][r]['n'] / S[names[0]]['all']['n']:.0f}% of pts)" for r in regions])
        ax.set_ylabel(lab)
    axes[0].legend()
    fig.suptitle(f"{title}: interior vs boundary (boundary = within {args.radius} m of another class)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "region_summary.png"), dpi=150)
    plt.close(fig)

    # 2. accuracy vs distance to boundary
    centers = [f"{a:g}-{b:g}" if np.isfinite(b) else f">{a:g}" for a, b in zip(DIST_BINS[:-1], DIST_BINS[1:])]
    fig, ax = plt.subplots(figsize=(8, 4))
    n = np.maximum(dist_n, 1)
    for j, m in enumerate(names):
        ax.plot(centers, 100 * dist_ok[m] / n, "o-", color=cols[j], label=f"{m} accuracy")
        ax.plot(centers, 100 * dist_conf[m] / n, "--", color=cols[j], alpha=0.6, label=f"{m} mean confidence")
    ax.set_xlabel("Distance to nearest point of another class (m)")
    ax.set_ylabel("%")
    ax2 = ax.twinx()
    ax2.bar(centers, dist_n / dist_n.sum() * 100, alpha=0.12, color="k")
    ax2.set_ylabel("share of points (%)", color="grey")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.legend(fontsize=8)
    ax.set_title(f"{title}: accuracy vs distance to boundary")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "acc_vs_boundary_distance.png"), dpi=150)
    plt.close(fig)

    # 3. per-class IoU, interior vs boundary
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(classes)), 4.5))
    x = np.arange(len(classes))
    k = 0
    w = 0.8 / (2 * len(names))
    for j, m in enumerate(names):
        for r, alpha in [("interior", 1.0), ("boundary", 0.45)]:
            ax.bar(x + (k - (2 * len(names) - 1) / 2) * w, 100 * np.nan_to_num(S[m][r]["iou"]), w,
                   color=cols[j], alpha=alpha, label=f"{m} {r}")
            k += 1
    ax.set_xticks(x, classes, rotation=45, ha="right")
    ax.set_ylabel("IoU (%)")
    ax.legend(fontsize=8, ncol=len(names))
    ax.set_title(f"{title}: per-class IoU inside regions vs at boundaries")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_class_region_iou.png"), dpi=150)
    plt.close(fig)

    # 4. difference between the last and the first model, per class and region
    if len(names) >= 2:
        a, b = names[0], names[-1]
        fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(classes)), 4))
        for k, (r, c) in enumerate([("interior", cols[2]), ("boundary", cols[3])]):
            diff = 100 * (S[b][r]["iou"] - S[a][r]["iou"])
            ax.bar(x + (k - 0.5) * 0.4, np.nan_to_num(diff), 0.4, label=r, color=c)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, classes, rotation=45, ha="right")
        ax.set_ylabel(f"IoU {b} − {a} (points)")
        ax.legend()
        ax.set_title(f"{title}: where {b} beats {a} (positive) inside regions and at boundaries")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "per_class_diff.png"), dpi=150)
        plt.close(fig)

    # 5. vs distance from the sensor
    rl = [f"{a:g}-{b:g}" if np.isfinite(b) else f">{a:g}" for a, b in zip(RANGE_BINS[:-1], RANGE_BINS[1:])]
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, m in enumerate(names):
        ax.plot(rl, [100 * scores(c)["mIoU"] for c in cm_range[m]], "o-", color=cols[j], label=f"{m} mIoU")
        ax.plot(rl, [100 * scores(c)["oAcc"] for c in cm_range[m]], "s--", color=cols[j], alpha=0.6, label=f"{m} accuracy")
    ax.set_xlabel("Distance from sensor (m)")
    ax.set_ylabel("%")
    ax.legend(fontsize=8)
    ax.set_title(f"{title}: performance vs range")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "range.png"), dpi=150)
    plt.close(fig)

    # 6. boundary confusion matrix of each model (row-normalised)
    for m in names:
        c = S[m]["boundary"]
        cmb = np.load(os.path.join(out, "confusion.npz"))[f"{m}_boundary"].astype(np.float64)
        cmn = cmb / np.maximum(cmb.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(0.45 * len(classes) + 2, 0.45 * len(classes) + 1.5))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=90)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("ground truth")
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cmn[i, j] >= 0.1:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cmn[i, j] > 0.5 else "black")
        fig.colorbar(im, fraction=0.04)
        ax.set_title(f"{title} {m}: confusion at boundaries (mIoU {100 * c['mIoU']:.1f})")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"confusion_boundary_{m}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
