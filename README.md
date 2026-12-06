# SamVer
This project integrates SAM 3 with Vernata to perform open-vocabulary semantic segmentation.

Current code: 3D self-supervised pre-training with [Vernata](https://github.com/rai-opensource/vernata), where the 2D teacher
(DINOv2 + LoftUp) is replaced by **SAM3 or SAM2 + AnyUp** features (256-d per point, computed offline).
The pre-trained 3D backbone (Point Transformer V3) is then evaluated with a **linear probe** on
**WildScenes** and **SemanticKITTI**.

This repository contains the code needed to **train** and **test**. Data preprocessing (generating the shards
with SAM features) is maintained in the [`Prepro3D`](https://github.com/dmenacho/Prepro3D) submodule.

## Folder layout

```
SamVer/
├── Prepro3D/                 submodule: offline data preprocessing (making shards with SAM features)
├── training/                 everything to train
│   ├── prepare_data.py       make the training data folder (links + equal val shards)
│   ├── ssl.sh                stage 1: self-supervised pre-training
│   ├── run_supervised.sh     runs ssl.sh and restarts it after a crash/hang
│   └── probe.sh              stage 2: linear probe (frozen backbone + linear layer)
├── evaluation/               everything to test
│   ├── make_test_data.py     make the small test-data folder (the one on Drive)
│   ├── evaluate.sh           run a probe checkpoint on the test data (1 GPU)
│   └── compute_metrics.py    per-class IoU / accuracy, mIoU, mAcc, overall accuracy
├── results/                  our per-class results (CSV, one file per experiment)
├── vernata/                  Vernata code, reduced to what the scripts above use
│   ├── source/               model, data loading, training loop, metrics
│   └── resources/configs/    Hydra configs (WildScenes and SemanticKITTI only)
├── install/                  conda + pip requirements
└── outputs/                  (created when you run; not in git)
```

## How the code is used

```
raw datasets ──Prepro3D/──► lab shards ──prepare_data.py──► data folder ──ssl.sh──► SSL checkpoint ──probe.sh──► probe checkpoint
                                                                                                                      │
                            lab shards ──make_test_data.py──► test-data folder ─────────────────────── evaluate.sh ◄─┘
                                                                                                                      │
                                                                                                   metrics.csv ──compute_metrics.py──► per_class.csv
```

| Step | Script | Input | Output | GPUs | Time (V100) |
|---|---|---|---|---|---|
| – | `Prepro3D/` (submodule) | raw datasets | lab shards with SAM features | – | see `Prepro3D/README.md` |
| 0. Data | `training/prepare_data.py` | lab shards | data folder | – | ~10 min |
| 1. Pre-training | `training/run_supervised.sh` (calls `ssl.sh`) | data folder | SSL checkpoint every 500 steps | 8 | WildScenes ~28 h, KITTI ~45 h |
| 2. Linear probe | `training/probe.sh` | SSL checkpoint + data folder | probe checkpoint every 2000 steps | 2 | ~5–6 h |
| 3. Test | `evaluation/evaluate.sh` | probe checkpoint + test-data folder | `metrics.csv`, `per_class.csv` | 1 | ~15 min |

SAM3 or SAM2 is chosen **only by the data folder** you pass; code and settings are the same.

## Install

Clone the repository with `--recurse-submodules` to include `Prepro3D`:

```bash
git clone --recurse-submodules https://github.com/dmenacho/SamVer.git
cd SamVer
```

*(If you already cloned without `--recurse-submodules`, run `git submodule update --init --recursive`.)*

Tested on 8x V100 16 GB, CUDA 12.4, Python 3.12.

```bash
conda env create -f install/environment.yml && conda activate vernata
pip install -r install/requirements-torch.txt
pip install -r install/requirements.txt
# CUDA compiler inside the env + build pointops (V100 = compute capability 7.0)
conda install -y -c nvidia/label/cuda-12.4.1 cuda-nvcc cuda-cudart-dev libcublas-dev libcusparse-dev \
    libcusolver-dev cuda-nvrtc-dev libcurand-dev cuda-profiler-api
cd vernata/source/third_party/pointcept/libs/pointops
CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="7.0" CPATH=$CONDA_PREFIX/targets/x86_64-linux/include \
    LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib pip install --no-build-isolation .
```
`flash-attn` is not installed (it needs newer GPUs); the scripts set `enable_flash=False`.

## Test a checkpoint (for the visualization / analysis group)

1. Download from Drive the `checkpoints/probe/` file you want and the matching `test_data/` folder.
2. Run (one GPU):

```bash
CUDA_VISIBLE_DEVICES=0 NAME=ws_sam3 bash evaluation/evaluate.sh wildscenes    <drive>/checkpoints/probe/wildscenes_sam3_probe.ckpt    <drive>/test_data/wildscenes_test
CUDA_VISIBLE_DEVICES=0 NAME=sk_sam3 bash evaluation/evaluate.sh semantickitti <drive>/checkpoints/probe/semantickitti_sam3_probe.ckpt <drive>/test_data/semantickitti_seq08
```

3. Results go to `outputs/eval/<NAME>/per_class.csv`:

```
class,IoU,accuracy
car,89.41,95.27
...
mIoU,46.40,
mAcc,,58.05
overall_accuracy,,87.77
```

How they are computed (`evaluation/compute_metrics.py`): for each class, the true positives (TP), false positives (FP)
and false negatives (FN) are counted over **all labelled points of all test scans**, then
`IoU = TP / (TP + FP + FN)` and `accuracy = TP / (TP + FN)`. **mIoU** and **mAcc** are the means over the classes,
and **overall accuracy** is correct points / all labelled points. Points labelled `-1` are ignored.

A probe checkpoint (~440 MB) contains the whole model (frozen backbone + linear head), so nothing else is needed.

The `CheckpointTest.ipynb` file is supposed to test the checkpoints. The environment was set up in Google Collab but without Collab Pro there is not enough runtime to execute the entire file. It is supposed to calculate the mAcc and mIoU for each of the SAM2/SAM3 and Semantickitti and Wildscenes dataset.

## Train from scratch

To generate shards from raw datasets, see [`Prepro3D/`](https://github.com/dmenacho/Prepro3D). Pre-computed lab shards are in `/mnt/ws-frb/projects/arc_proj_142/selfdriving/`
(`wildscenes_{sam3,sam2}_anyup_s0.5`, `semantickitti_{sam3,sam2}_anyup_s1.0`). Example for SemanticKITTI + SAM3:

```bash
L=/mnt/ws-frb/projects/arc_proj_142/selfdriving
# 0. data folder (every 10th val scan of seq 08 for validation during training; use 1 for WildScenes)
python training/prepare_data.py $L/semantickitti_sam3_anyup_s1.0 data/semantickitti_sam3 10
# 1. pre-training, 8 GPUs, 10000 steps, validation + checkpoint every 500 steps
NAME=ssl-sk-sam3 bash training/run_supervised.sh semantickitti data/semantickitti_sam3
# 2. linear probe on the SSL checkpoint with the lowest val loss, 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 NAME=probe-sk-sam3 bash training/probe.sh semantickitti \
    "outputs/ssl-sk-sam3/<time>/vernata-step=010000-val/mask/uni/semantickitti_sam3/loss=3.7180.ckpt" data/semantickitti_sam3
# 3. test data + evaluation
python evaluation/make_test_data.py $L/semantickitti_sam3_anyup_s1.0 val data/semantickitti_seq08
CUDA_VISIBLE_DEVICES=0 NAME=eval-sk-sam3 bash evaluation/evaluate.sh semantickitti "outputs/probe-sk-sam3/<time>/last.ckpt" data/semantickitti_seq08
```

Checkpoint paths contain `=` and `/`, so keep them in quotes.
When two multi-GPU jobs run at the same time on one machine, give each its own port, e.g. `MASTER_PORT=29541`
(otherwise both use 29500 and can block each other). Choose the GPUs with `CUDA_VISIBLE_DEVICES`.
In the configs the name `<dataset>_sam3` only means "dataset with point features"; it is used for the SAM2 data too.

Main settings (same for all four experiments):

| | Pre-training | Linear probe |
|---|---|---|
| Steps | 10000 | 10000 |
| Batch | 1 per GPU × 8 GPUs × accumulate 3 = 24 | 12 per GPU × 2 GPUs |
| Points per view | 24576 | whole scan |
| Validation | every 500 steps | every 2000 steps |
| Loss | Vernata losses + cosine distillation of the SAM features | cross-entropy (+ Lovász) |
| Input | coord, color, normal (9 channels) | same |
| Crop | WildScenes ±50 m, SemanticKITTI ±50 m (grid 0.1 m) | test: whole scan |

## Results

Linear probe, frozen backbone. WildScenes: test split (2061 scans, 13 classes). SemanticKITTI: sequence 08 (4071 scans, 19 classes).

| Experiment | mIoU | mAcc | Overall acc. | Per class |
|---|---|---|---|---|
| WildScenes + SAM3 | 31.27 | 40.03 | 87.78 | `results/wildscenes_sam3.csv` |
| WildScenes + SAM2 | 31.08 | 39.68 | 87.93 | `results/wildscenes_sam2.csv` |
| SemanticKITTI + SAM3 | 46.40 | 58.05 | 87.77 | `results/semantickitti_sam3.csv` |
| SemanticKITTI + SAM2 | 47.05 | 58.41 | 88.56 | `results/semantickitti_sam2.csv` |

## Drive contents

```
SamVer_drive/                                       ~19 GB in total (only ~10 GB needed to test)
├── checkpoints/
│   ├── probe/                                      needed to TEST (one per experiment, ~440 MB each)
│   │   ├── wildscenes_sam3_probe.ckpt              -> 31.27 mIoU
│   │   ├── wildscenes_sam2_probe.ckpt              -> 31.08 mIoU
│   │   ├── semantickitti_sam3_probe.ckpt           -> 46.40 mIoU
│   │   └── semantickitti_sam2_probe.ckpt           -> 47.05 mIoU
│   └── ssl/                                        only to re-train a probe (~2.1 GB each)
│       └── {wildscenes,semantickitti}_{sam3,sam2}_ssl.ckpt
└── test_data/                                      needed to TEST (made with evaluation/make_test_data.py)
    ├── wildscenes_test/                            2061 scans, 2.9 GB
    └── semantickitti_seq08/                        4071 scans, 5.9 GB
```

The test data has no SAM features, so the same folder is used for the SAM3 and the SAM2 checkpoints.

## Changes with respect to Vernata

- New data loaders: `vernata/source/dataset_manager/{wildscenes,semantickitti}_dataset.py` and their configs.
- V100 support: attention without flash-attn (PyTorch SDPA), optional activation checkpointing, and an option to
  keep the memory bank in CPU RAM in fp16 (`sk_queue_cpu_offload`, `sk_queue_dtype`).
- Local `metrics.csv` logging (no Weights & Biases needed), resume with `RESUME_CKPT`.
- Removed: Waymo / GrandTour / TartanGround loaders and configs, LoftUp/DINO feature extraction; offline SAM feature preprocessing lives in the `Prepro3D` submodule.

License: MIT (see `LICENSE`, from Vernata). Pointcept code under `vernata/source/third_party/pointcept` keeps its own license.