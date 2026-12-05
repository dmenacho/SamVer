"""Pictures of the segmentation results, from the predictions saved by evaluation/evaluate.sh (SAVE_PREDS=1).

Usage:
  python analysis/visualize.py <wildscenes|semantickitti> <out_dir> NAME=PRED_DIR [NAME=PRED_DIR ...]
      [--scans a.npz b.npz ...] [--auto 6] [--radius 0.3] [--max-points 40000] [--crop 30] [--azim 225]
Example:
  python analysis/visualize.py semantickitti outputs/vis/sk SAM2=outputs/eval/preds/sk_sam2 SAM3=outputs/eval/preds/sk_sam3

Without --scans, picks --auto scans (default 6): the ones where the models disagree most, the ones with
the lowest and the highest accuracy, so you get interesting cases and not random ones (see scan_ranking.csv).

For every chosen scan it writes (isometric views; --azim/--elev change the angle, --crop the area):
  <scan>_pred.png    ground truth | each model's prediction; legend = the classes in this scan's ground truth
  <scan>_errors.png  each model's errors (red) | direct comparison of the last model against the first
                     (blue = improved, red = worse, dark grey = both wrong, light grey = both right)
  <scan>.html        interactive 3D view (open in a browser or show in Colab); dropdown switches the colouring
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_boundaries import dist_to_other_label  # noqa: E402
from classes import CLASSES, COLORS, color_array  # noqa: E402

RIGHT, WRONG, UNLAB = (0.8, 0.8, 0.8), (0.9, 0.05, 0.05), (0.55, 0.55, 0.55)
# comparison of the last model against the first one (e.g. SAM3 against SAM2)
IMPROVED, WORSE, BOTH_WRONG, BOTH_RIGHT = (0.1, 0.4, 0.9), (0.9, 0.05, 0.05), (0.3, 0.3, 0.3), (0.85, 0.85, 0.85)


def load(models, scan):
    return {m: np.load(os.path.join(d, scan)) for m, d in models.items()}


def rank_scans(models, scans):
    names = list(models)
    rows = []
    for scan in scans:
        data = load(models, scan)
        lab = data[names[0]]["label"]
        keep = lab >= 0
        if not keep.any():
            continue
        accs = [float((data[m]["pred"][keep] == lab[keep]).mean()) for m in names]
        dis = float((data[names[0]]["pred"][keep] != data[names[-1]]["pred"][keep]).mean()) if len(names) > 1 else 0.0
        rows.append((scan, accs, dis, int(keep.sum())))
    return rows


def pick(rows, k):
    if not rows:
        return []
    chosen = []
    by_dis = sorted(rows, key=lambda r: -r[2])
    by_acc = sorted(rows, key=lambda r: np.mean(r[1]))
    for lst in (by_dis, by_acc, by_acc[::-1]):
        for r in lst:
            if len(chosen) >= k:
                break
            if r[0] not in chosen:
                chosen.append(r[0])
                break
    i = 0
    while len(chosen) < min(k, len(rows)):  # fill with more high-disagreement scans
        if by_dis[i][0] not in chosen:
            chosen.append(by_dis[i][0])
        i += 1
    return chosen


def comparison_colors(lab, pred_a, pred_b):
    """Colour per point: is model b better or worse than model a here?"""
    ra, rb = pred_a == lab, pred_b == lab
    c = np.tile(np.array(BOTH_RIGHT), (len(lab), 1))
    c[~ra & rb] = IMPROVED
    c[ra & ~rb] = WORSE
    c[~ra & ~rb] = BOTH_WRONG
    # drawing priority: improved / worse on top, then both wrong, then both right
    rank = np.where(ra != rb, 2, np.where(~ra & ~rb, 1, 0))
    return c, rank, {"improved": int((~ra & rb).sum()), "worse": int((ra & ~rb).sum()),
               "both wrong": int((~ra & ~rb).sum()), "both right": int((ra & rb).sum())}


def layers(dataset, data, names, radius):
    """Colourings for the interactive 3D view: name -> (N,3) colours in 0..1."""
    ref = data[names[0]]
    lab = ref["label"].astype(np.int64)
    unl = lab < 0
    out = {"ground truth": color_array(dataset, lab)}
    for m in names:
        out[f"{m} prediction"] = color_array(dataset, data[m]["pred"].astype(np.int64))
    for m in names:
        c = np.where((data[m]["pred"] == lab)[:, None], RIGHT, WRONG)
        c[unl] = UNLAB
        out[f"{m} errors (red = wrong)"] = c
    if len(names) >= 2:
        a, b = names[0], names[-1]
        c, _, _ = comparison_colors(lab, data[a]["pred"], data[b]["pred"])
        c[unl] = UNLAB
        out[f"{b} vs {a}: blue = {b} improved, red = {b} worse, dark grey = both wrong"] = c
    # boundary points (ground truth), for reference
    keep = ~unl
    d = np.full(len(lab), np.inf, np.float32)
    d[keep] = dist_to_other_label(ref["coord"][keep], lab[keep])
    c = np.tile(np.array(RIGHT), (len(lab), 1))
    c[d <= radius] = (0.0, 0.0, 0.0)
    c[unl] = UNLAB
    out[f"boundary points (black, within {radius} m of another class)"] = c
    return out


# ------------------------------------------------------------------ isometric pictures
def isometric(coord, azim_deg, elev_deg):
    """Orthographic projection seen from azimuth/elevation (isometric for elevation 35.26 deg).
    Returns screen u, v and the depth towards the camera (larger = nearer)."""
    a, e = np.radians(azim_deg), np.radians(elev_deg)
    p = coord - np.median(coord, axis=0)
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    toward_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return p @ right, p @ up, p @ toward_camera


def draw(ax, u, v, depth, col, highlight=None, size=1.0):
    """Painter's algorithm: far points first; highlighted points (errors) on top of everything."""
    key = depth if highlight is None else depth + highlight * 1e6
    o = np.argsort(key, kind="stable")
    ax.scatter(u[o], v[o], c=col[o], s=size, linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")


def patch(color, label):
    from matplotlib.patches import Patch

    return Patch(facecolor=color, edgecolor="none", label=label)


def scan_pictures(base, dataset, data, names, title, args, rng):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = data[names[0]]
    lab = ref["label"].astype(np.int64)
    sel = lab >= 0  # unlabelled points are not evaluated, so they are not drawn
    if args.crop > 0:
        sel &= np.all(np.abs(ref["coord"][:, :2]) <= args.crop, axis=1)
    idx = np.flatnonzero(sel)
    idx = idx[rng.permutation(len(idx))[: args.max_points * 2]]
    coord, lab = ref["coord"][idx], lab[idx]
    preds = {m: data[m]["pred"][idx].astype(np.int64) for m in names}
    u, v, depth = isometric(coord, args.azim, args.elev)
    size = float(np.clip(8e4 / max(len(idx), 1), 0.4, 3.0))
    crop_txt = f", within {args.crop:g} m of the sensor" if args.crop > 0 else ""
    note = f"isometric view{crop_txt}; unlabelled points not shown"
    panel = 5.0
    aspect = float(np.clip(np.ptp(v) / max(np.ptp(u), 1e-6), 0.3, 1.5))  # height / width of the view
    height = panel * aspect

    # Figure 1: ground truth and predictions, legend = classes in this scan's ground truth
    n = 1 + len(names)
    fig, axes = plt.subplots(1, n, figsize=(panel * n, height + 1.3), layout="constrained", squeeze=False)
    axes = axes[0]
    draw(axes[0], u, v, depth, color_array(dataset, lab), size=size)
    axes[0].set_title("ground truth", fontsize=11)
    for ax, m in zip(axes[1:], names):
        acc = 100 * (preds[m] == lab).mean()
        draw(ax, u, v, depth, color_array(dataset, preds[m]), size=size)
        ax.set_title(f"{m} prediction (acc in view {acc:.1f}%)", fontsize=11)
    present = np.unique(lab)
    fig.legend(handles=[patch(np.array(COLORS[dataset][c]) / 255, CLASSES[dataset][c]) for c in present],
               loc="outside lower center", ncol=min(len(present), 10), fontsize=9, frameon=False)
    fig.suptitle(f"{title}\n{note}", fontsize=11)
    fig.savefig(base + "_pred.png", dpi=130)
    plt.close(fig)

    # Figure 2: errors of each model + direct comparison (last model vs first), each with its own legend
    compare = len(names) >= 2
    n = len(names) + int(compare)
    fig, axes = plt.subplots(1, n, figsize=(panel * n, height + 1.6), layout="constrained", squeeze=False)
    axes = axes[0]
    for ax, m in zip(axes, names):
        wrong = preds[m] != lab
        col = np.where(wrong[:, None], WRONG, RIGHT)
        draw(ax, u, v, depth, col, highlight=wrong, size=size)
        ax.set_title(f"{m} errors ({100 * wrong.mean():.1f}% of points in view wrong)", fontsize=11)
        ax.legend(handles=[patch(RIGHT, "correct"), patch(WRONG, "wrong")], loc="upper center",
                  bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=9, frameon=False)
    if compare:
        a, b = names[0], names[-1]
        col, rank, cnt = comparison_colors(lab, preds[a], preds[b])
        ax = axes[-1]
        draw(ax, u, v, depth, col, highlight=rank, size=size)
        tot = max(len(lab), 1)
        ax.set_title(f"{b} vs {a}: net {100 * (cnt['improved'] - cnt['worse']) / tot:+.1f}% of points", fontsize=11)
        ax.legend(handles=[
            patch(IMPROVED, f"improved: {b} right, {a} wrong ({100 * cnt['improved'] / tot:.1f}%)"),
            patch(WORSE, f"worse: {b} wrong, {a} right ({100 * cnt['worse'] / tot:.1f}%)"),
            patch(BOTH_WRONG, f"both wrong ({100 * cnt['both wrong'] / tot:.1f}%)"),
            patch(BOTH_RIGHT, f"both right ({100 * cnt['both right'] / tot:.1f}%)"),
        ], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"{title}\n{note}", fontsize=11)
    fig.savefig(base + "_errors.png", dpi=130)
    plt.close(fig)


def html_3d(path, coord, lays, title, max_points, rng):
    import plotly.graph_objects as go

    idx = rng.permutation(len(coord))[:max_points]
    keys = list(lays)

    def rgb(c):
        return [f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}" for r, g, b in c[idx]]

    fig = go.Figure(go.Scatter3d(
        x=coord[idx, 0], y=coord[idx, 1], z=coord[idx, 2], mode="markers",
        marker=dict(size=1.2, color=rgb(lays[keys[0]])), hoverinfo="skip"))
    fig.update_layout(
        title=title, scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
        margin=dict(l=0, r=0, t=40, b=0), height=700,
        updatemenus=[dict(type="dropdown", x=0, y=1.0, xanchor="left", buttons=[
            dict(label=k[:60], method="restyle", args=[{"marker.color": [rgb(lays[k])]}]) for k in keys])],
    )
    fig.write_html(path, include_plotlyjs="cdn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(CLASSES))
    ap.add_argument("out_dir")
    ap.add_argument("models", nargs="+", help="NAME=PRED_DIR")
    ap.add_argument("--scans", nargs="*")
    ap.add_argument("--auto", type=int, default=6)
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--max-points", type=int, default=40000)
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--azim", type=float, default=225.0, help="view direction in degrees (225: from behind-left)")
    ap.add_argument("--elev", type=float, default=35.26, help="35.26 = isometric")
    ap.add_argument("--crop", type=float, default=30.0, help="only draw points within this many m (x and y) "
                    "of the sensor in the pictures; 0 = whole scan")
    args = ap.parse_args()

    models = dict(m.split("=", 1) for m in args.models)
    names = list(models)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    if args.scans:
        chosen = args.scans
    else:
        common = sorted(set.intersection(*[{f for f in os.listdir(d) if f.endswith(".npz")} for d in models.values()]))
        rows = rank_scans(models, common)
        with open(os.path.join(args.out_dir, "scan_ranking.csv"), "w") as f:
            f.write("scan,points," + ",".join(f"{m}_acc" for m in names) + ",disagreement\n")
            for r in sorted(rows, key=lambda r: -r[2]):
                f.write(f"{r[0]},{r[3]}," + ",".join(f"{100 * a:.2f}" for a in r[1]) + f",{100 * r[2]:.2f}\n")
        chosen = pick(rows, args.auto)

    for scan in chosen:
        data = load(models, scan)
        coord = data[names[0]]["coord"]
        lab = data[names[0]]["label"]
        keep = lab >= 0
        accs = ", ".join(f"{m} acc {100 * (data[m]['pred'][keep] == lab[keep]).mean():.1f}%" for m in names)
        title = f"{scan[:-4]}  (whole scan: {accs})"
        base = os.path.join(args.out_dir, scan[:-4])
        scan_pictures(base, args.dataset, data, names, title, args, rng)
        if not args.no_html:
            html_3d(base + ".html", coord, layers(args.dataset, data, names, args.radius), title, args.max_points, rng)
        print("wrote", base + "_pred.png,", base + "_errors.png", "" if args.no_html else "and .html")


if __name__ == "__main__":
    main()
