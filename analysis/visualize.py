"""Pictures of the segmentation results, from the predictions saved by evaluation/evaluate.sh (SAVE_PREDS=1).

Usage:
  python analysis/visualize.py <wildscenes|semantickitti> <out_dir> NAME=PRED_DIR [NAME=PRED_DIR ...]
      [--scans a.npz b.npz ...] [--auto 6] [--radius 0.3] [--max-points 40000]
Example:
  python analysis/visualize.py semantickitti outputs/vis/sk SAM2=outputs/eval/preds/sk_sam2 SAM3=outputs/eval/preds/sk_sam3

Without --scans, picks --auto scans (default 6): the ones where the models disagree most, the ones with
the lowest and the highest accuracy, so you get interesting cases and not random ones (see scan_ranking.csv).

For every chosen scan it writes:
  <scan>_bev.png   top-down view: ground truth | each model | each model's errors | where models disagree
  <scan>.html      interactive 3D view (open in a browser or show in Colab); buttons switch the colouring
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_boundaries import dist_to_other_label  # noqa: E402
from classes import CLASSES, COLORS, color_array  # noqa: E402

RIGHT, WRONG, UNLAB = (0.8, 0.8, 0.8), (0.9, 0.05, 0.05), (0.55, 0.55, 0.55)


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


def layers(dataset, data, names, radius):
    """Colourings to show: name -> (N,3) colours in 0..1."""
    ref = data[names[0]]
    lab = ref["label"].astype(np.int64)
    unl = lab < 0
    out = {"ground truth": color_array(dataset, lab)}
    for m in names:
        out[f"{m} prediction"] = color_array(dataset, data[m]["pred"].astype(np.int64))
    for m in names:
        c = np.where((data[m]["pred"] == lab)[:, None], RIGHT, WRONG)
        c[unl] = UNLAB
        out[f"{m} errors (red)"] = c
    if len(names) >= 2:
        a, b = names[0], names[-1]
        ra, rb = data[a]["pred"] == lab, data[b]["pred"] == lab
        c = np.tile(np.array(RIGHT), (len(lab), 1))
        c[ra & ~rb] = (0.12, 0.47, 0.71)  # only a right
        c[~ra & rb] = (1.0, 0.5, 0.05)  # only b right
        c[~ra & ~rb] = (0.85, 0.1, 0.1)  # both wrong
        c[unl] = UNLAB
        out[f"{a} vs {b}: blue={a} only right, orange={b} only right, red=both wrong, grey=both right"] = c
    # boundary points (ground truth), for reference
    keep = ~unl
    d = np.full(len(lab), np.inf, np.float32)
    d[keep] = dist_to_other_label(ref["coord"][keep], lab[keep])
    c = np.tile(np.array(RIGHT), (len(lab), 1))
    c[d <= radius] = (0.0, 0.0, 0.0)
    c[unl] = UNLAB
    out[f"boundary points (black, within {radius} m of another class)"] = c
    return out


def legend_handles(dataset, labels_present):
    from matplotlib.patches import Patch

    return [Patch(color=np.array(COLORS[dataset][c]) / 255, label=CLASSES[dataset][c]) for c in labels_present]


def bev_png(path, dataset, coord, lays, title, max_points, rng):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = rng.permutation(len(coord))[:max_points]
    idx = idx[np.argsort(coord[idx, 2])]  # draw low points first, so the top is visible
    keys = [k for k in lays if not k.startswith("boundary")]
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5.4 * nrow + 0.8), squeeze=False, layout="constrained")
    size = float(np.clip(4e4 / len(idx), 0.3, 2.0))
    for ax, k in zip(axes.flat, keys):
        col = lays[k][idx]
        # in error / agreement maps, draw the highlighted (non-grey) points last so they stay visible
        order = np.arange(len(idx))
        if "error" in k or " vs " in k:
            highlighted = np.any(np.abs(col - np.array(RIGHT)) > 1e-3, axis=1)
            order = np.argsort(highlighted, kind="stable")  # grey first, highlighted last
        ax.scatter(coord[idx[order], 0], coord[idx[order], 1], c=col[order], s=size, linewidths=0)
        ax.set_title(k.replace(": ", "\n"), fontsize=8 if " vs " in k else 9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("white")
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    return fig, axes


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
        title = f"{scan[:-4]}  ({accs})"
        lays = layers(args.dataset, data, names, args.radius)
        base = os.path.join(args.out_dir, scan[:-4])

        fig, axes = bev_png(base + "_bev.png", args.dataset, coord, lays, title, args.max_points * 2, rng)
        present = sorted(set(np.unique(lab[keep]).tolist())
                         | {int(c) for m in names for c in np.unique(data[m]["pred"])})
        fig.legend(handles=legend_handles(args.dataset, present), loc="outside lower center",
                   ncol=min(10, len(present)), fontsize=8, frameon=False)
        fig.suptitle(title, fontsize=11)
        fig.savefig(base + "_bev.png", dpi=130)
        import matplotlib.pyplot as plt

        plt.close(fig)
        if not args.no_html:
            html_3d(base + ".html", coord, lays, title, args.max_points, rng)
        print("wrote", base + "_bev.png", "" if args.no_html else "and .html")


if __name__ == "__main__":
    main()
