#!/bin/bash
# Phase 2 MuJoCo (test sim) eval chain on a GPU session. SIMULATION ONLY.
# Conditions: nominal; real-robot = Booster deploy torque caps + action latency 20 / 40 ms. Obs noise only where the
# policy supports it (T1 reproduction of SONIC-K1's published table); translated policies run without it.
# 10 s clips (--max-steps 500 default), --no-terminate, all clips of the given motion_lib.
# Usage: POLICY=sonic_k1 TAG=t1 CKPT=... MOTION=... OUT=... NOISE=0|1 bash scripts/p2_eval_mujoco.sh
set -uo pipefail
: "${POLICY:?}" "${TAG:?}" "${CKPT:?}" "${MOTION:?}" "${OUT:?}" "${NOISE:=0}" "${WORKERS:=22}"
cd /workspace/project
run() {  # name, extra args
  local d=$OUT/${TAG}_$1; shift
  [ -f $d/summary.json ] && { echo "skip $d"; return; }
  PYTHONPATH=src /opt/isaac/bin/python -m xembody.sonic.k1_mujoco_eval --policy $POLICY -- \
    --checkpoint $CKPT --motion-dir $MOTION --out $d --clips all --workers $WORKERS --no-terminate "$@" \
    > $d.log 2>&1
  echo "$TAG $(basename $d) EXIT=$?"
}
mkdir -p $OUT
run nominal
run rr20 --booster-effort-caps --latency-ms 20
run rr40 --booster-effort-caps --latency-ms 40
if [ "$NOISE" = 1 ]; then
  run rr20n --booster-effort-caps --latency-ms 20 --obs-noise
  run rr40n --booster-effort-caps --latency-ms 40 --obs-noise
fi
echo "CHAIN_DONE $TAG"
