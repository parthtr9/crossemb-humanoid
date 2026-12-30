#!/bin/bash
# Pull small Phase 2 outputs (eval summaries/CSVs, logs, QA reports, run configs; no motion data, no weights)
# from the GPU session into experiments/p2_sync/ every 15 min. Usage: SESSION=ses-... bash scripts/p2_sync.sh
set -u
: "${SESSION:?}"
D=experiments/p2_sync; mkdir -p $D
while true; do
  .venv/bin/antioch service exec --session $SESSION -- bash -c 'cd /workspace/project/outputs && tar czf /workspace/project/outputs/p2_small.tgz \
    $(find p2_eval p2_data p2_smoke p2_runs -maxdepth 3 \( -name "*.json" -o -name "*.log" -o -name "*.csv" -o -name "config.yaml" -o -name "*.txt" -o -name "*.sh" \) -size -20M ! -name "umr_*.log" 2>/dev/null)' >/dev/null 2>&1 \
  && .venv/bin/antioch service cp --session $SESSION sonic_train:/workspace/project/outputs/p2_small.tgz $D/p2_small.tgz >/dev/null 2>&1 \
  && tar xzf $D/p2_small.tgz -C $D && echo "$(date -u +%FT%TZ) synced" >> $D/sync.log
  sleep 900
done
