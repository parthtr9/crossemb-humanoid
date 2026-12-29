#!/bin/bash
# B2 MuJoCo test-sim evals (CPU, 64 episodes) on the composite ONNX exported by b2_chain.sh.
cd /Users/parth/Desktop/crossemb-humanoid
for run in p1_b1_k1_s0 p1_b1_k1_s1 p1_b1_k1_s2 p1_x2_k1_s0 p1_x2_k1_s1 p1_x2_k1_s2; do
  PYTHONPATH=src .venv/bin/python scripts/eval_velocity_mujoco.py --run-dir experiments/$run --robots k1 \
    --onnx policy_src_stock1.onnx --out eval_mujoco_src_stock1.json > experiments/$run/eval_mujoco_src_stock1.log 2>&1
  echo "EXIT=$?" >> experiments/$run/eval_mujoco_src_stock1.log; echo "$run $(tail -1 experiments/$run/eval_mujoco_src_stock1.log)"
done
