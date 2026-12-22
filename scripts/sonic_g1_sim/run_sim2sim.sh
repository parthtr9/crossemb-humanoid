#!/usr/bin/env bash
# Official G1 SONIC sim2sim, headless, inside the sonic_g1 image. SIMULATION ONLY (loopback DDS).
# Drives g1_deploy_onnx_ref with the documented keys (quickstart.md "Sim2Sim in MuJoCo"):
#   ]  start control   -> release elastic band (viewer key 9)   -> T play motion, N next motion ... -> O stop
# Usage: bash scripts/sonic_g1_sim/run_sim2sim.sh OUT_DIR [instant|lower]
set -euo pipefail
OUT=${1:?out dir}
DROP=${2:-instant}
G=/opt/gr00t/gear_sonic_deploy
mkdir -p "$OUT"
# Weights: HF nvidia/GEAR-SONIC at a pinned revision (NVIDIA Open Model License). Fetched, never baked or committed.
if [ ! -f $G/policy/release/model_decoder.onnx ]; then
  uvx --from huggingface_hub hf download nvidia/GEAR-SONIC --revision 6733128a3d8a523b1418b06bca3cdf61c8b0987f \
    model_encoder.onnx model_decoder.onnx observation_config.yaml planner_sonic.onnx --local-dir /tmp/hf
  mkdir -p $G/policy/release $G/planner/target_vel/V2
  cp /tmp/hf/model_encoder.onnx /tmp/hf/model_decoder.onnx /tmp/hf/observation_config.yaml $G/policy/release/
  cp /tmp/hf/planner_sonic.onnx $G/planner/target_vel/V2/
fi
ev() { echo "$(date +%s.%N | cut -c1-14),$1,$2" >> "$OUT/events.csv"; echo "[run_sim2sim] $1 $2"; }
echo "epoch_s,event,arg" > "$OUT/events.csv"
tmux kill-server 2>/dev/null || true
rm -f /tmp/sonic_release_band /tmp/sonic_stop_sim

tmux new -d -s sim "env -u PYTHONPATH /opt/gr00t/.venv_sim/bin/python /workspace/project/scripts/sonic_g1_sim/headless_sim.py --out $OUT --max-seconds 1200 --band-drop $DROP > $OUT/sim.log 2>&1"
sleep 8
cat > /tmp/run_deploy.sh <<EOS
cd $G
export TensorRT_ROOT=/opt/TensorRT CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:\$PATH
source scripts/setup_env.sh > /dev/null 2>&1
just run g1_deploy_onnx_ref lo policy/release/model_decoder.onnx reference/example/ \
  --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type manager --output-type all \
  --zmq-host localhost --disable-crc-check
EOS
tmux new -d -s dep -x 220 -y 50 "bash /tmp/run_deploy.sh 2>&1 | tee $OUT/deploy.log"
for i in $(seq 1 120); do grep -q "Init Done" "$OUT/deploy.log" 2>/dev/null && break; sleep 5; done
grep -q "Init Done" "$OUT/deploy.log" || { echo "deploy did not initialise"; exit 1; }
ev deploy_ready ""
key() { tmux send-keys -t dep -l "$1"; ev key "$1"; }

sleep 3; key "]"; sleep 3
touch /tmp/sonic_release_band; ev band_release "$DROP"; sleep 8
# Play order = the order g1_deploy loaded them (filesystem order, printed as "✓ Loaded NAME (N timesteps)").
mapfile -t MOTIONS < <(grep -oP "✓ Loaded \K\S+(?= \(\d+ timesteps\))" "$OUT/deploy.log")
[ "${#MOTIONS[@]}" -eq 13 ] || { echo "expected 13 motions, got ${#MOTIONS[@]}"; exit 1; }
for m in "${MOTIONS[@]}"; do
  n=$(( $(wc -l < "$G/reference/example/$m/joint_pos.csv") - 1 ))
  ev motion_start "$m"; key "T"
  sleep $(python3 -c "print($n/50 + 2.5)")
  ev motion_end "$m"; key "N"; sleep 2
done
key "O"; sleep 3
touch /tmp/sonic_stop_sim; ev stop ""
for i in $(seq 1 120); do tmux has-session -t sim 2>/dev/null || break; sleep 2; done
echo "[run_sim2sim] done -> $OUT"
