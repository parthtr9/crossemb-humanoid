#!/bin/bash
# B0 (BYOP, sim only): X2 G1->K1 translators (trained on V1-G1 s0+s1) zero-shot on the stock mjlab G1 policy.
# CPU, mjlab 256 envs at 20 ms (eval seed 10000 + translator seed), then CPU MuJoCo 64 episodes on the exported ONNX.
R=/Users/parth/Desktop/crossemb-humanoid; cd $R
SPEC=$R/configs/policies/mjlab_stock_g1.yaml
CK=$R/experiments/p1_stock_g1_s0/logs/rsl_rl/g1_velocity/2026-12-22_18-49-03/model_29999.pt
O=$R/experiments/byop_b0
PYTHONPATH=src .venv/bin/python $O/export_stock_slot_onnx.py $SPEC $CK $O/stock_g1_slot.onnx
mkdir -p $O/stock_ref; cp $O/stock_g1_slot.onnx $O/stock_ref/policy.onnx
PYTHONPATH=src .venv/bin/python scripts/eval_velocity_mujoco.py --run-dir $O/stock_ref --robots g1 --delays-ms 20 \
  --out eval_mujoco_g1.json > $O/stock_ref/eval_mujoco_g1.log 2>&1; echo "stock_ref mujoco EXIT=$?"
T=$(mktemp -d); ln -s $R/experiments $T/outputs; cd $T
for N in 0 1 2; do run=p1_x2_k1_s$N
  PYTHONPATH=$R/src $R/.venv/bin/python $R/scripts/eval_velocity.py --run-dir outputs/$run --robots k1 --device cpu \
    --num-envs 256 --delays-ms 20 --source-ckpt "$SPEC:$CK" --export-onnx policy_src_stock.onnx \
    --out eval_src_stock_cpu.json > $R/experiments/$run/eval_src_stock_cpu.log 2>&1; echo "$run mjlab EXIT=$?"
  cd $R; PYTHONPATH=src .venv/bin/python scripts/eval_velocity_mujoco.py --run-dir experiments/$run --robots k1 \
    --delays-ms 20 --onnx policy_src_stock.onnx --out eval_mujoco_src_stock.json > experiments/$run/eval_mujoco_src_stock.log 2>&1
  echo "$run mujoco EXIT=$?"; cd $T
done
