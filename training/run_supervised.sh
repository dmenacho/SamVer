#!/usr/bin/env bash
# Runs training/ssl.sh and restarts it from the last checkpoint when it crashes or hangs.
# (On our 8-GPU node a crash on one GPU leaves the other GPUs waiting forever; the SemanticKITTI
#  runs needed 5-9 restarts, so we always launched pre-training through this script.)
#
# Usage:  NAME=<run name> bash training/run_supervised.sh <wildscenes|semantickitti> <data_root> [extra hydra overrides]
# Optional env: OUT_ROOT (default SamVer/outputs), MAX_RETRIES (20), IDLE_LIMIT (600 s a GPU may stay idle)
# Logs: $OUT_ROOT/$NAME.supervisor.log (restart history) and $OUT_ROOT/$NAME.attempt<k>.log
SAMVER="$(cd "$(dirname "$0")/.." && pwd)"
export OUT_ROOT="${OUT_ROOT:-$SAMVER/outputs}"
export NAME="${NAME:?set NAME}"
MAX_RETRIES="${MAX_RETRIES:-20}"; IDLE_LIMIT="${IDLE_LIMIT:-600}"
mkdir -p "$OUT_ROOT"
SUP="$OUT_ROOT/$NAME.supervisor.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$SUP"; }

stop_run() {  # kill all ranks of this run and their dataloader workers
  pkill -f "source/main.py.*name=$NAME " ; sleep 20
  pkill -9 -f "source/main.py.*name=$NAME "; sleep 5
  ps -eo pid,ppid,args | grep -E "multiprocessing.spawn|resource_tracker" | grep -v grep | awk '$2==1 {print $1}' | xargs -r kill -9
  sleep 5
}

attempt=0; resume="${RESUME_CKPT:-}"
while :; do
  attempt=$((attempt + 1)); LOG="$OUT_ROOT/$NAME.attempt$attempt.log"
  say "attempt $attempt: start ${resume:+(resume from $resume)} log=$LOG"
  RESUME_CKPT="$resume" bash "$SAMVER/training/ssl.sh" "$@" > "$LOG" 2>&1 &
  launcher=$!
  declare -A idle=(); reason=""
  sleep 120
  while kill -0 $launcher 2>/dev/null; do
    # crash: an error in the log
    if grep -a -q -E "OutOfMemoryError|CUDA error|NCCL error|Traceback \(most recent call last\)" "$LOG"; then
      sleep 60
      kill -0 $launcher 2>/dev/null && reason="error: $(grep -a -m1 -E 'OutOfMemoryError|CUDA error|NCCL error|Error' "$LOG" | cut -c1-160)"
      break
    fi
    # hang: a GPU with memory allocated but 0% use for IDLE_LIMIT seconds
    hang=""
    while IFS=, read -r i u m; do
      i=${i// /}; u=${u//[^0-9]/}; m=${m//[^0-9]/}
      if [ "${m:-0}" -gt 8000 ] && [ "${u:-0}" -lt 5 ]; then idle[$i]=$(( ${idle[$i]:-0} + 30 )); else idle[$i]=0; fi
      [ "${idle[$i]}" -ge "$IDLE_LIMIT" ] && hang="$hang $i"
    done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits)
    [ -n "$hang" ] && { reason="hang: GPU(s)$hang idle >= ${IDLE_LIMIT}s"; break; }
    sleep 30
  done
  if [ -z "$reason" ]; then
    wait $launcher
    if grep -q "max_steps=.* reached" "$LOG"; then say "FINISHED: max_steps reached (attempt $attempt)"; exit 0; fi
    reason="exited without reaching max_steps"
  fi
  say "attempt $attempt FAILED: $reason"
  stop_run; wait $launcher 2>/dev/null
  if [ $attempt -gt "$MAX_RETRIES" ]; then say "GIVING UP after $attempt attempts"; exit 1; fi
  resume=$(ls -t "$OUT_ROOT/$NAME"/*/last.ckpt 2>/dev/null | head -1)
  say "restarting from ${resume:-scratch (no last.ckpt yet)}"
done
