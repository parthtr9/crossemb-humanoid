#!/usr/bin/env bash
# Launch one Phase 1 training run in a detached tmux session inside the Antioch `sim` service.
# Usage: bash scripts/antioch_train.sh RUN_ID ROBOTS SEED ITERS [extra train_velocity args...]
# Output: /workspace/project/outputs/RUN_ID/ (train.log, run.json, checkpoints, tensorboard, policy.onnx)
set -euo pipefail
RUN_ID=$1; ROBOTS=$2; SEED=$3; ITERS=$4; shift 4
OUT=/workspace/project/outputs/$RUN_ID
mkdir -p "$OUT"
tmux new -d -s "$RUN_ID" "cd /workspace/project && python -m xembody.training.train_velocity \
  --run-id $RUN_ID --robots $ROBOTS --seed $SEED --iters $ITERS --device cuda:0 $* \
  > $OUT/train.log 2>&1; echo EXIT=\$? >> $OUT/train.log"
echo "started tmux session $RUN_ID -> $OUT/train.log"
