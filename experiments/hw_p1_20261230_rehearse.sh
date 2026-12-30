#!/usr/bin/env bash
# Sim rehearsal of tonight's 4 hardware policies through deploy/velocity/run_velocity.py (MuJoCo, fixed gantry).
cd "$(dirname "$0")/.."
OUT=experiments/hw_p1_20261230/sim
mkdir -p $OUT
export PYTHONPATH=src:deploy/velocity
run() { .venv/bin/python deploy/velocity/run_velocity.py --sim --yes --start-tilt-deg 25 --out $OUT "$@" 2>&1 | tr '\r' '\n' | grep -E "^end:" ; }
for rel in "" "--sim-release-belt"; do
  run --robot k1 --policy experiments/p1_v1_k1_s2/policy.onnx --tag k1native_v1k1s2${rel:+_free} $rel &
  run --robot k1 --policy experiments/p1_x2_k1_s0/policy_src_s2.onnx --tag k1from_g1_v1g1s2_x2${rel:+_free} $rel &
  run --robot g1 --policy experiments/p1_v1_g1_s2/policy.onnx --tag g1native_v1g1s2${rel:+_free} $rel &
  run --robot g1 --policy experiments/p1_x2rg_g1_s0/policy_src_s2.onnx --tag g1from_k1_v1k1s2_x2r${rel:+_free} $rel &
done
wait
