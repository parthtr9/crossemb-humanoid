#!/bin/bash
# B1 second-sim and too-good checks (CPU, local). MuJoCo: 64 episodes, delays 0/20/40, all 6 sources x 3 seeds.
# Ablation: held-out V1-G1 s2, source output zeroed / shuffled, mjlab CPU 128 envs, 20 ms.
R=/Users/parth/Desktop/crossemb-humanoid; cd $R
T=$(mktemp -d); ln -s $R/experiments $T/outputs
( cd $T; for N in 0 1 2; do PYTHONPATH=$R/src:$R/scripts $R/.venv/bin/python $R/scripts/diag_translator_ablate.py \
    --run-dir outputs/p1_b1_k1_s$N --robot k1 --num-envs 128 --source-ckpt outputs/p1_v1_g1_s2/model_29999.pt \
    --out diag_translator_ablate_src_s2.json > $R/experiments/p1_b1_k1_s$N/diag_translator_ablate.log 2>&1
  echo "EXIT=$?" >> $R/experiments/p1_b1_k1_s$N/diag_translator_ablate.log; done ) &
for N in 0 1 2; do run=p1_b1_k1_s$N
  for tag in s0 stock s1 s2 s0i10k s0i20k; do
    PYTHONPATH=src .venv/bin/python scripts/eval_velocity_mujoco.py --run-dir experiments/$run --robots k1 \
      --onnx policy_src_$tag.onnx --out eval_mujoco_src_$tag.json > experiments/$run/eval_mujoco_src_$tag.log 2>&1
    echo "EXIT=$?" >> experiments/$run/eval_mujoco_src_$tag.log; echo "$run $tag $(tail -1 experiments/$run/eval_mujoco_src_$tag.log)"
  done
done
wait; for N in 0 1 2; do tail -1 experiments/p1_b1_k1_s$N/diag_translator_ablate.log; done
