#!/usr/bin/env bash
# Stage 1: self-supervised pre-training (Vernata: PTv3 student/teacher + distillation of the SAM features).
#
# Usage:  bash training/ssl.sh <wildscenes|semantickitti> <data_root> [extra hydra overrides]
#   data_root = folder made by training/prepare_data.py (train/ + val/ shards with point_features).
#   SAM3 or SAM2 is decided only by which data_root you pass (same code, same settings).
#
# Optional env: NAME, OUT_ROOT (default SamVer/outputs), DEVICES (8), MAX_STEPS (10000),
#               VAL_EVERY (500), RESUME_CKPT (a last.ckpt to continue an interrupted run)
# Output: $OUT_ROOT/$NAME/<time>/  -> last.ckpt, metrics.csv, one checkpoint per validation
#
# Settings used for the paper runs (8x V100 16GB): batch 1 per GPU x 8 GPUs x accumulate 3 = 24,
# 24576 points per view, memory bank 50000 kept in CPU RAM (fp16), no flash-attention.
# Note: the dataset name "<dataset>_sam3" only means "with point_features"; it is also used for SAM2.
DATASET="$1"; DATA_ROOT="$2"; shift 2
SAMVER="$(cd "$(dirname "$0")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-$SAMVER/outputs}"
NAME="${NAME:-ssl-$DATASET}"
D="${DATASET}_sam3"
K=stage_configs.finetuning.kwargs

cd "$SAMVER/vernata" || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python source/main.py \
  orchestrate.stages.0='"${stage_configs.finetuning}"' \
  name="$NAME" \
  paths.outputs="$OUT_ROOT/\${name}/\${now}" \
  paths.wandb_save_dir="$OUT_ROOT/wandb" \
  model_configs.vernata.base.backbone.enable_flash=False \
  model_configs.vernata.base.backbone.enable_checkpoint=True \
  $K.paths.resources="$(dirname "$DATA_ROOT")" \
  $K.dataset._registry_name_="['$D']" \
  $K.dataset.$D.data_root="$DATA_ROOT" \
  $K.dataset.$D.shuffle_buffer_size=50 \
  dataset_configs.$D.constants.max_view_size=24576 \
  $K.trainer.max_steps="${MAX_STEPS:-10000}" \
  $K.trainer.strategy=ddp \
  $K.trainer.devices="${DEVICES:-8}" \
  $K.trainer.accumulate_grad_batches=3 \
  $K.trainer.__val_check_interval_in_steps="${VAL_EVERY:-500}" \
  $K.dataloader.batch_size=1 \
  $K.dataloader.num_workers=3 \
  $K.model.vernata.misc.sk_queue_size=50000 \
  ++$K.model.vernata.misc.sk_queue_cpu_offload=True \
  ++$K.model.vernata.misc.sk_queue_dtype=float16 \
  $K.model.vernata.feature_distillation.mode=cos \
  $K.curriculum.global.sparsity.max.start=1.0 \
  $K.curriculum.global.sparsity.max.base=0.7 \
  $K.curriculum.global.sparsity.max.final=0.7 \
  $K.curriculum.global.sparsity.max.warmup_ratio=0.5 \
  $K.curriculum.global.sparsity.min.start=0.9 \
  $K.curriculum.global.sparsity.min.base=0.5 \
  $K.curriculum.global.sparsity.min.final=0.5 \
  $K.curriculum.global.sparsity.min.warmup_ratio=0.5 \
  $K.loss="{mask_weight:0.16666,roll_mask_weight:0.16666,unmask_weight:0.33336,global_sparsity_weight:0.16666,roll_global_sparsity_weight:0.16666}" \
  $K.callbacks._registry_name_="['lr_monitor', 'checkpoint', 'training_progress', 'milestones', 'milestones_print']" \
  ++$K.callbacks.checkpoint.monitor="val/mask/uni/$D/loss" \
  ++$K.callbacks.checkpoint.mode=min \
  ++$K.callbacks.checkpoint.filename="\"vernata-{step:06d}-{val/mask/uni/$D/loss:.4f}\"" \
  $K.logging.wandb.mode=disabled \
  logging.wandb.entity=null \
  logging.csv.enabled=true \
  $K.logging.wandb.tags="['$DATASET', 'finetuning']" \
  "$@"
