#!/bin/bash
# Phase 2 K1 reference motions on a GPU session (SIMULATION DATA ONLY; Bones-SEED stays on the session).
# Bones-SEED SOMA uniform BVH (120 fps) -> UMR retarget to the official K1_22dof (SONIC-K1's UMR config, stride 2
# = 60 fps) -> sonic-k1 convert_k1_npz_to_motion_lib.py. Clips: SONIC-K1's bones_seed_splits.csv (9,991 train,
# 1,985 test) with the 7 mirror-leak test clips removed (1,978 test).
# Usage: bash scripts/p2_k1_data.sh [LIMIT]   (LIMIT > 0: smoke on that many test clips only)
set -uo pipefail
LIMIT=${1:-0}
DATA=/workspace/data
BS=$DATA/bones_seed
OUT=$DATA/k1_umr
LOG=/workspace/project/outputs/p2_data
mkdir -p $OUT $LOG
cd /workspace/project

# 1. clip lists and BVH links (train/test kept in separate folders)
/opt/isaac/bin/python - <<EOF
import csv, os, glob
rows = list(csv.DictReader(open("$SONIC_K1_DIR/docs/k1/bones_seed_splits.csv")))
train = {r["clip"] for r in rows if r["split"] == "train"}
partner = lambda c: c[:-2] if c.endswith("_M") else c + "_M"
test = [r["clip"] for r in rows if r["split"] == "test" and partner(r["clip"]) not in train]
bvh = {os.path.basename(p)[:-4]: p for p in glob.glob("$BS/soma_uniform/**/*.bvh", recursive=True)}
lim = int("$LIMIT")
splits = {"test": sorted(test)[:lim] if lim else sorted(test), "train": [] if lim else sorted(train)}
for name, clips in splits.items():
    d = "$OUT/in_" + name
    os.makedirs(d, exist_ok=True)
    miss = [c for c in clips if c not in bvh]
    for c in clips:
        if c in bvh and not os.path.exists(f"{d}/{c}.bvh"):
            os.symlink(bvh[c], f"{d}/{c}.bvh")
    open(f"$LOG/clips_{name}.txt", "w").write("\n".join(clips) + "\n")
    print(name, len(clips), "clips,", len(miss), "missing BVH", miss[:5])
EOF

# 2. UMR layout: Bones-SEED shapes and SOMA-X assets where UMR expects them
U=/opt/UMR/sample_data/bones-seed
mkdir -p $U/shapes
mkdir -p $U/shapes/soma_uniform_fit_mhr_params          # Bones-SEED ships this one file at soma_shapes/ top level
ln -sfn $BS/soma_shapes/soma_base_fit_mhr_params.npz $U/shapes/soma_uniform_fit_mhr_params/soma_base_fit_mhr_params.npz
ln -sfn $BS/soma_shapes/soma_proportion_fit_mhr_params $U/shapes/soma_proportion_fit_mhr_params
ln -sfn $BS/soma_shapes/soma_base_rig $U/shapes/soma_base_rig
ln -sfn $DATA/soma_assets $U/soma_assets
export UMR_SOMA_ASSETS_PATH=$DATA/soma_assets

# 3. retarget (CPU workers; skip existing) and 4. convert to motion_lib
for name in test train; do
  [ -n "$(ls -A $OUT/in_$name 2>/dev/null)" ] || continue
  (cd /opt/UMR && /opt/umr/bin/python scripts/humanoid_retarget_pipeline_batch.py \
      --config robot_configs/humanoid_retarget_k1_official.json \
      --batch-config humanoid_retarget_defaults_batch_bones_seed.json \
      --motion-folder $OUT/in_$name --recursive --stride 2 --workers ${WORKERS:-20} \
      --output-root $OUT/umr_$name) > $LOG/umr_$name.log 2>&1
  echo "umr $name EXIT=$?" | tee -a $LOG/umr_$name.log
  find $OUT/umr_$name -name "*.npz" | wc -l | sed "s/^/npz $name: /"
  mkdir -p $OUT/npz_$name && find $OUT/umr_$name -name "*.npz" -exec ln -sf {} $OUT/npz_$name/ \;
  /opt/isaac/bin/python $SONIC_K1_DIR/gear_sonic/data_process/convert_k1_npz_to_motion_lib.py \
      --input $OUT/npz_$name --output $OUT/motion_lib_$name > $LOG/convert_$name.log 2>&1
  echo "convert $name EXIT=$?" | tee -a $LOG/convert_$name.log
done
echo P2_DATA_DONE
