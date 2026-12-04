"""Make a smaller copy of a test-data folder, so evaluation fits in a free Colab session.

Usage:  python evaluation/make_subset.py <test_data_root> <dst_root> <every>
  Keeps every <every>-th shard (.tar) of <test_data_root>/val/, the matching lines of the index file,
  and the .json files. Copying to the local disk (e.g. /content) also makes reading much faster than Drive.

Example (WildScenes, about 1/10 of the scans):
  python evaluation/make_subset.py "/content/drive/MyDrive/.../test_data/wildscenes_test" /content/data/wildscenes_test 10
The folder name (wildscenes_test) does not matter; evaluate.sh takes the path.
"""

import os
import shutil
import sys

src, dst, every = sys.argv[1], sys.argv[2], int(sys.argv[3])
index_name = next(f for f in os.listdir(src) if f.endswith("_processed_index.txt"))

shards = sorted(f for f in os.listdir(os.path.join(src, "val")) if f.endswith(".tar"))
keep = set(shards[::every])
os.makedirs(os.path.join(dst, "val"), exist_ok=True)
for name in sorted(keep):
    shutil.copy(os.path.join(src, "val", name), os.path.join(dst, "val", name))

# index lines look like "val/<shard>.tar/<sample key>"
lines = [l.strip() for l in open(os.path.join(src, index_name)) if l.strip()]
lines = [l for l in lines if l.split("/")[1] in keep]
with open(os.path.join(dst, index_name), "w") as f:
    f.write("\n".join(lines) + "\n")
for name in os.listdir(src):
    if name.endswith(".json"):
        shutil.copy(os.path.join(src, name), os.path.join(dst, name))
print(f"{dst}: {len(keep)}/{len(shards)} shards, {len(lines)} scans")
