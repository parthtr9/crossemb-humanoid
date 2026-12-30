#!/bin/bash
# T5f: frozen translator (xembody.sonic.translator.T5fBackbone) around frozen G1 SONIC (sonic_release/last.pt),
# trained on SONIC-K1's v1.0 K1 task unchanged (sonic_k1_legs: k1_real plant with Booster torque caps, 0-40 ms delay
# ramp, kp/kd randomization, same rewards, terminations and events). Only the actor changes: same gear_sonic Actor,
# backbone = T5f, g1 encoder only, no aux losses, action std starts at 0.3 (Phase 1 translator choice). Fresh critic.
# SIMULATION ONLY. Runs on a GPU session.
# Usage: SEED=0 ITERS=50 NUM_ENVS=16384 MOTION=<motion_lib dir> OUT=<run dir> bash scripts/p2_t5f_train.sh
set -uo pipefail
: "${SEED:=0}" "${ITERS:=50}" "${NUM_ENVS:=16384}" "${MOTION:?}" "${OUT:?}"
: "${SOURCE:=/workspace/ckpt/gear-sonic/sonic_release/last.pt}"
mkdir -p "$OUT"
cd /opt/sonic-k1
export WANDB_MODE=${WANDB_MODE:-disabled} OMNI_KIT_ACCEPT_EULA=YES TRL_EXPERIMENTAL_SILENCE=1
export PYTHONPATH=/workspace/project/src${PYTHONPATH:+:$PYTHONPATH}
git -C /workspace/project rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || true
/opt/isaac/bin/python gear_sonic/train_agent_trl.py +exp=manager/universal_token/all_modes/sonic_k1_legs \
  num_envs=$NUM_ENVS headless=True seed=$SEED \
  ++experiment_dir=$OUT \
  ++algo.config.num_learning_iterations=$ITERS \
  ++manager_env.commands.motion.motion_lib_cfg.motion_file=$MOTION \
  ++manager_env.commands.motion.encoder_sample_probs.g1=1.0 \
  ++manager_env.commands.motion.encoder_sample_probs.teleop=0.0 \
  ++manager_env.commands.motion.encoder_sample_probs.smpl=0.0 \
  ++algo.config.actor.backbone._target_=xembody.sonic.translator.T5fBackbone \
  ++algo.config.actor.backbone.source_ckpt=$SOURCE \
  ++algo.config.actor.has_aux_loss=false \
  ++algo.config.compute_aux_loss=false \
  ++algo.config.init_noise_std=0.3 \
  "$@"
echo "T5F_EXIT=$?"
