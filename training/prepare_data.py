"""Make the data folder used by training/ssl.sh and training/probe.sh from the lab shards.

Usage:  python training/prepare_data.py <src_root> <dst_root> <stride>
  src_root: lab folder, e.g. /mnt/ws-frb/projects/arc_proj_142/selfdriving/wildscenes_sam3_anyup_s0.5
  stride:   keep every <stride>-th validation scan (we used 1 for WildScenes, 10 for SemanticKITTI)

What it does:
  - train/ (and test/ if present) and the .json files are symbolic links to src_root (nothing copied)
  - val/ is a real copy, re-split into 8 shards of (almost) equal size: multi-GPU validation needs
    every GPU to get the same number of shards, otherwise training freezes at the first validation
  - writes a new <dataset>_processed_index.txt with the new val/ entries
"""

import io
import os
import sys
import tarfile

N_SHARDS = 8
src, dst, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
index_name = next(f for f in os.listdir(src) if f.endswith("_processed_index.txt"))

os.makedirs(os.path.join(dst, "val"), exist_ok=True)
for name in os.listdir(src):
    if name in ("train", "test") or name.endswith(".json"):
        if not os.path.exists(os.path.join(dst, name)):
            os.symlink(os.path.join(src, name), os.path.join(dst, name))

# index lines look like "val/<scene>_<NNNNN>.tar/<sample key>"
lines = [l.strip() for l in open(os.path.join(src, index_name)) if l.strip()]
val = [l for l in lines if l.startswith("val/")][::stride]
keys = [l.split("/")[-1] for l in val]
scene = val[0].split("/")[1].rsplit("_", 1)[0]  # validation is one scene: K-01 (WildScenes), 08 (KITTI)

# shard i gets sizes[i] scans, in the original order
sizes = [len(keys) // N_SHARDS + (1 if i < len(keys) % N_SHARDS else 0) for i in range(N_SHARDS)]
shard_of = {}
for i, size in enumerate(sizes):
    for k in keys[sum(sizes[:i]) : sum(sizes[: i + 1])]:
        shard_of[k] = i

outs = [tarfile.open(os.path.join(dst, "val", f"{scene}_{i:05d}.tar"), "w") for i in range(N_SHARDS)]
for tar_name in sorted({l.split("/")[1] for l in val}):
    with tarfile.open(os.path.join(src, "val", tar_name)) as tf:
        for member in tf:
            key = member.name.split(".", 1)[0]
            if key in shard_of:
                outs[shard_of[key]].addfile(member, io.BytesIO(tf.extractfile(member).read()))
for out in outs:
    out.close()

new_val = [f"val/{scene}_{shard_of[k]:05d}.tar/{k}" for k in keys]
with open(os.path.join(dst, index_name), "w") as f:
    f.write("\n".join([l for l in lines if not l.startswith("val/")] + new_val) + "\n")
print(dst, "val scans per shard:", sizes, "total", len(keys))
