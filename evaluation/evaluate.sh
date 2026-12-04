#!/usr/bin/env bash
# Evaluate a probe checkpoint on the test data (WildScenes test split / SemanticKITTI seq 08), 1 GPU,
# then write the per-class table with evaluation/compute_metrics.py.
#
# Usage:  CUDA_VISIBLE_DEVICES=0 bash evaluation/evaluate.sh <wildscenes|semantickitti> <probe_checkpoint.ckpt> <test_data_root>
#   probe_checkpoint = checkpoint written by training/probe.sh (frozen backbone + linear head)
#   test_data_root   = folder whose val/ holds the scans to evaluate (see README: "Test data")
#
# Optional env: NAME, OUT_ROOT (default SamVer/outputs/eval)
#               SAVE_PREDS=1   also save per-point predictions to $OUT_ROOT/preds/$NAME/<scan>.npz
#               PRED_EVERY=N   with SAVE_PREDS, keep only every N-th scan (default 1 = all)
#               BATCH (default 4), WORKERS (default 3): lower BATCH if the GPU runs out of memory
# Output: $OUT_ROOT/$NAME/<time>/metrics.csv  and  $OUT_ROOT/$NAME/per_class.csv
# Metrics are logged under "val/..." because Lightning runs the validation loop, but they are computed
# on every scan of test_data_root (the full test split).
DATASET="$1"; CKPT="$2"; DATA_ROOT="$3"; shift 3
SAMVER="$(cd "$(dirname "$0")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-$SAMVER/outputs/eval}"
NAME="${NAME:-eval-$DATASET}"
K=stage_configs.downstream.kwargs
if [ "${SAVE_PREDS:-0}" = "1" ]; then
  export SAMVER_PRED_DIR="$OUT_ROOT/preds/$NAME" SAMVER_PRED_EVERY="${PRED_EVERY:-1}"
  echo "Saving per-point predictions to $SAMVER_PRED_DIR (every ${PRED_EVERY:-1} scan)"
fi

cd "$SAMVER/vernata" || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python source/main.py \
  orchestrate.stages.0='"${stage_configs.downstream}"' \
  stage_configs.downstream.type=validation \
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
  $K.model.inference.load_pretrained_head=True \
  $K.model.vernata.__model_type='${model_configs.vernata.base}' \
  $K.paths.resources="$(dirname "$DATA_ROOT")" \
  $K.dataset._registry_name_="['$DATASET']" \
  $K.dataset.$DATASET.data_root="$DATA_ROOT" \
  $K.trainer.devices=1 \
  $K.trainer.strategy=auto \
  $K.dataloader.batch_size="${BATCH:-4}" \
  $K.dataloader.num_workers="${WORKERS:-3}" \
  $K.callbacks._registry_name_="['training_progress', 'milestones_print']" \
  $K.logging.wandb.mode=disabled \
  logging.wandb.entity=null \
  logging.csv.enabled=true \
  "$@" || exit 1

python "$SAMVER/evaluation/compute_metrics.py" "$DATASET" "$(ls -d "$OUT_ROOT/$NAME"/*/ | tail -1)metrics.csv" \
  > "$OUT_ROOT/$NAME/per_class.csv"
cat "$OUT_ROOT/$NAME/per_class.csv"
