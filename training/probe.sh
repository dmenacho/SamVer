#!/usr/bin/env bash
# Stage 2: linear probe. The pre-trained backbone is frozen; only a linear layer (per-point class) is trained.
#
# Usage:  bash training/probe.sh <wildscenes|semantickitti> <ssl_checkpoint.ckpt> <data_root> [extra hydra overrides]
#   ssl_checkpoint = a checkpoint written by training/ssl.sh (we used the one with the lowest val loss)
#   data_root      = same folder as for ssl.sh (only coord/color/normal/segment are read here)
#
# Optional env: NAME, OUT_ROOT (default SamVer/outputs), DEVICES (2), MAX_STEPS (10000), VAL_EVERY (2000)
# Output: $OUT_ROOT/$NAME/<time>/  -> last.ckpt, metrics.csv, one checkpoint per validation
#         (file name ends with the val mIoU; this probe checkpoint is what evaluation/evaluate.sh needs)
DATASET="$1"; CKPT="$2"; DATA_ROOT="$3"; shift 3
SAMVER="$(cd "$(dirname "$0")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-$SAMVER/outputs}"
NAME="${NAME:-probe-$DATASET}"
K=stage_configs.downstream.kwargs

cd "$SAMVER/vernata" || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python source/main.py \
  orchestrate.stages.0='"${stage_configs.downstream}"' \
  name="$NAME" \
  $K.name="$NAME" \
  paths.outputs="$OUT_ROOT/\${name}/\${now}" \
  paths.wandb_save_dir="$OUT_ROOT/wandb" \
  model_configs.vernata.base.backbone.enable_flash=False \
  $K.model.inference.load_from=local \
  $K.model.inference.wandb.run_id=null \
  $K.model.inference.wandb.artifact_path=null \
  $K.model.inference.local.model_path="'$CKPT'" \
  $K.model.inference.local.config_path=null \
  $K.model.inference.load_pretrained_head=False \
  $K.model.vernata.__model_type='${model_configs.vernata.base}' \
  $K.paths.resources="$(dirname "$DATA_ROOT")" \
  $K.dataset._registry_name_="['$DATASET']" \
  $K.dataset.$DATASET.data_root="$DATA_ROOT" \
  $K.dataset.$DATASET.shuffle_buffer_size=200 \
  $K.trainer.max_steps="${MAX_STEPS:-10000}" \
  $K.trainer.__val_check_interval_in_steps="${VAL_EVERY:-2000}" \
  $K.trainer.devices="${DEVICES:-2}" \
  $K.trainer.strategy=ddp \
  $K.trainer.accumulate_grad_batches=1 \
  $K.dataloader.batch_size=12 \
  $K.callbacks._registry_name_="['lr_monitor', 'computation_graph', 'delayed_summary', 'log_gradient_status', 'segment', 'detailed_timer', 'checkpoint', 'training_progress', 'milestones_print']" \
  ++$K.callbacks.checkpoint.monitor="val/seg/$DATASET/max/original/linear/mIoU" \
  ++$K.callbacks.checkpoint.mode=max \
  ++$K.callbacks.checkpoint.filename="\"vernata-{step:06d}-{val/seg/$DATASET/max/original/linear/mIoU:.4f}\"" \
  $K.logging.wandb.mode=disabled \
  logging.wandb.entity=null \
  logging.csv.enabled=true \
  $K.logging.wandb.tags="['$DATASET', 'downstream']" \
  "$@"
