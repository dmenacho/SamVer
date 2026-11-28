"""Make a small, self-contained test-data folder for evaluation/evaluate.sh (this is what goes to Drive).

Usage:  python evaluation/make_test_data.py <src_root> <split> <dst_root>
  WildScenes:    split = test  (2061 scans)
  SemanticKITTI: split = val   (sequence 08, 4071 scans; the KITTI test labels are not public)

What it does:
  - copies the <split> shards of src_root into <dst_root>/val/ (the evaluation runs the validation loop,
    so the scans to evaluate must be called "val")
  - keeps only what the evaluation reads: coord, color, normal, has_color_index, segment, pose (+ meta.json).
    The SAM point_features are dropped (they are only used in pre-training and are ~93% of the size),
    so the result is the same for the SAM3 and the SAM2 shards.
  - writes the index file with the val/ entries
"""

import io
import os
import sys
import tarfile

KEEP = {"coord.npy", "color.npy", "normal.npy", "has_color_index.npy", "segment.npy", "pose.npy", "meta.json"}
src, split, dst = sys.argv[1], sys.argv[2], sys.argv[3]
index_name = next(f for f in os.listdir(src) if f.endswith("_processed_index.txt"))

os.makedirs(os.path.join(dst, "val"), exist_ok=True)
for name in os.listdir(os.path.join(src, split)):
    with tarfile.open(os.path.join(src, split, name)) as tf, tarfile.open(os.path.join(dst, "val", name), "w") as out:
        for member in tf:
            if member.name.split(".", 1)[1] in KEEP:
                out.addfile(member, io.BytesIO(tf.extractfile(member).read()))

lines = [l.strip() for l in open(os.path.join(src, index_name)) if l.startswith(f"{split}/")]
with open(os.path.join(dst, index_name), "w") as f:
    f.write("\n".join("val/" + l.split("/", 1)[1] for l in lines) + "\n")
for name in os.listdir(src):
    if name.endswith(".json"):
        with open(os.path.join(src, name)) as a, open(os.path.join(dst, name), "w") as b:
            b.write(a.read())
print(dst, len(lines), "scans")
