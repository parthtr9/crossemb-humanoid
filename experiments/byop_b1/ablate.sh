#!/bin/bash
# B1 too-good check: held-out V1-G1 s2, source output zeroed / shuffled (CPU mjlab, 128 envs, 20 ms).
R=/Users/parth/Desktop/crossemb-humanoid
T=$(mktemp -d); ln -s $R/experiments $T/outputs; ln -s $R/configs $T/configs; cd $T
for N in 0 1 2; do PYTHONPATH=$R/src:$R/scripts $R/.venv/bin/python $R/scripts/diag_translator_ablate.py \
    --run-dir outputs/p1_b1_k1_s$N --robot k1 --num-envs 128 --source-ckpt outputs/p1_v1_g1_s2/model_29999.pt \
    --out diag_translator_ablate_src_s2.json > $R/experiments/p1_b1_k1_s$N/diag_translator_ablate.log 2>&1
  echo "s$N EXIT=$?"; done
