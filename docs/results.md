# Results

Every number lists its command, commit and seed. Commit "none" means the repo had no commits yet; the working tree is described in the run notes.

## Phase 0: GPU simulator smoke test (2026-12-21)

**What ran.** MuJoCo-Warp stepped G1 and K1 on one GPU per session:
- 4096 worlds, 500 steps, zero torque (passive fall).
- Checks: CUDA device present, torch matmul finite, state finite, contacts present for each robot.

**Setup.**
- Command: `uv run antioch scenario run gpu_smoke --set replica=0,1,2 --parallel 3 --timeout 30m --detach`
- Commit: none (uncommitted).
- Revision: rev-0cef6ee7….
- Seed: not applicable; the simulation is deterministic and has no randomisation.

| Run | Session | GPU UUID | Checks | Duration | G1 / K1 world-steps/s |
|---|---|---|---|---|---|
| 116c0d32ffc8460b9c64f1e8f75401eb | ses-8018BZGHQX201VA4246M8N6311 | GPU-15437c36… | 6/6 pass | 11m 01s | 165.7k / 214.9k |
| d3aadec032664c1abd6abb5cef440d61 | ses-GNBWJCC1X3F4C9Q393SP2QQMHE | GPU-f518a4a5… | 6/6 pass | 10m 57s | 165.9k / 205.7k |
| 719cb7616f124af89e5cea9b6555b12f | ses-AKF9MPQXC25QTF932Z6Y4CBM00 | GPU-bd87759f… | 6/6 pass | 9m 17s | 175.1k / 207.3k |

**Notes.**
- **Throughput is not a benchmark.** The robots have no controller and fall passively, so the world-steps/s numbers say nothing about training speed.
- **Most of the ~10 min is Warp compile.** Mesh-collision (CCD) kernels take 40–50 s each on a fresh session, and the kernel cache is lost when the session is released.
- **The first attempt failed** (runs ff88658e…, 6a115e22…, 64b75591…). It raised `RuntimeError: Failed to allocate 21474836480 bytes on device 'cuda:0'`. Cause: I passed per-world contact and constraint buffer sizes multiplied by nworld. Fixed in `src/xembody/smoke.py`.

## Phase 0: joint map (2026-12-21)

### Run details
- **Commit:** none (uncommitted working tree).
- **Commands:**
  - `uv run python scripts/derive_joint_map.py` (seed 0, n=2000)
  - `uv run pytest -q -s`
  - `uv run python scripts/render_poses.py`
- **Models:**
  - G1: `unitree_mujoco@1eb6642` `g1_29dof.xml`
  - K1: `booster_assets@12a9751` `K1_22dof.xml`
- **Raw outputs:**
  - `experiments/phase0_jointmap/derivation.json`
  - `experiments/phase0_jointmap/pytest_output.txt`
  - `experiments/phase0_renders/pose_metrics.json`

### Robot facts (re-verified from the models)
| | G1 | K1 |
|---|---|---|
| Hinge joints | 29 (waist roll and pitch present; wrist pitch and yaw present) | 22 |
| Mass | 35.112 kg | 19.666 kg |
| Hip-pitch to ankle-pitch length | 0.636 m | 0.437 m |

Full per-joint table: `docs/joint_table.md`.

### Axis misalignment, shared joints (at the matched pose)
| Joint | Axis error |
|---|---|
| hip roll, hip yaw | 10.0° |
| shoulder pitch | 16.0° |
| elbow | 6.6° |
| upper-arm twist | 1.9° |
| shoulder roll | 0.0° |
| hip pitch, knee, ankle | 0.0° |

### Mapping error on random poses (seed 0, n=2000 per mode, per side, degrees)
**Mode: intersection.** Shared slots are sampled uniformly over the range both robots can reach, and G1-only joints are held at 0. No clipping occurs. This mode measures the error of the joint-by-joint map alone.

| Measure | Mean | p95 | Max |
|---|---|---|---|
| upper-arm direction | 15.6 | 33.4 | 36.7 |
| forearm direction | 16.0 | 33.8 | 40.4 |
| shoulder→hand* | 20.5 | 40.2 | 62.8 |
| foot forward axis | 6.3 | 11.9 | 13.9 |
| foot up axis | 6.5 | 12.4 | 14.0 |
| hip→sole* | 9.2 | 19.3 | 25.2 |

\* These also depend on limb proportions, so they are not pure map error.

**Mode: full G1 range.** G1 poses are sampled uniformly over the G1 limits and K1 is clipped. 99.9% of samples clip at least one K1 joint, and the mean errors are 35–41°. This mostly measures the limit mismatch and is not a realistic pose distribution.

### Five reference poses (degrees; worst of the two sides)
| Pose | Upper arm | Forearm | Foot forward | Foot up | Shoulder→hand* | Hip→sole* |
|---|---|---|---|---|---|---|
| p1 neutral stand (SONIC G1 default) | 4.6 | 0.2 | 0.0 | 0.0 | 9.2 | 6.4 |
| p2 T-pose | 4.9 | 8.2 | 0.0 | 0.0 | 3.7 | 4.6 |
| p3 reach forward, half squat | 11.7 | 18.2 | 0.0 | 0.0 | 27.0 | 8.5 |
| p4 deep squat, arms overhead | 31.7 | 38.7 | 0.0 | 0.0 | 40.8 | 18.5 |
| p5 asymmetric lunge and twist | 27.5 | 30.8 | 1.9 | 4.6 | 33.5 | 8.8 |

### +0.1 rad per shared slot
Every shared joint moves its limb the same way on both robots. Cosines are measured at q=0 and at the SONIC default pose.
- Tip-displacement cosine: ≥ 0.953 at q=0 and ≥ 0.988 at the default pose.
- Distal-body rotation cosine: ≥ 0.961.
- The lowest values are on shoulder pitch, from its 16° axis tilt.

### Tests
21 passed (`uv run pytest -q -s`, 1.6 s, macOS CPU, torch 2.16.0). Left/right mirror error: G1 0.01 mm, K1 0.00 mm over 64 poses.

### Limitations
- **Arms far from the default pose map poorly.** The joint-by-joint map has up to about 32° upper-arm error with the arms raised high forward or overhead. The cause is G1's 16°-tilted shoulder pitch axis: G1 hands converge toward the midline and K1's do not (visible in renders p3 and p4). A fixed per-joint sign and offset cannot remove this. Motion data should be retargeted with IK (GMR) rather than mapped joint by joint.
- **Hip roll and yaw differ by 10°.** Foot-axis error stays under 14°.
- **Bounds in `test_reference_pose_directions` are loose.** Each bound is 2 × the sum of axis errors along the chain + 2°, e.g. 42° for the foot axes against an observed maximum of 4.6°. The test catches sign or offset bugs, not small regressions; the printed numbers are the real result.
- **Clipping is common.** Uniform slot vectors in (−4, 4) always clip on both robots. Clipping is applied silently in `from_slots(clip=True)`; callers that care must compare with `clip=False`.
- **Joint-map tests run on CPU MuJoCo 3.11.0 only.** The Isaac Lab orders are checked against upstream index arrays, not against a live Isaac Lab articulation.

### Re-run on G1 rev_1_0 (2026-12-22)
The canonical G1 changed from the deprecated unitree_mujoco `g1_29dof.xml` to unitree_ros `g1_29dof_rev_1_0.xml`@743b282, because our unit reports mode_machine 5.
- `scripts/derive_joint_map.py`: axis errors and random-pose errors are unchanged (upper arm 15.6/33.4/36.7°, forearm 16.0/33.8/40.4°, foot 6.3/11.9/13.9°).
- `uv run pytest -q`: 21 passed.
- `scripts/render_poses.py`: renders re-made and inspected; the poses match the approved set.
- **rev_1_0 vs mjlab `g1.xml`:** identical body masses, poses and inertias, and identical joint axes, ranges, armature, damping and friction (all within 1e-5). They differ only in sites, sensors and collision geometry (mjlab: capsule foot pads and primitive shapes; Unitree: 4 sphere points per foot and mesh links).

## Phase 0: stock policies in simulation (2026-12-21)

### K1: SONIC-K1 v1.0, released ONNX
- **Weights:** HF `Kyry10/sonic-k1` @2464d19a531e9de2937477790552a415ff6c09bb, files `onnx/policy_g1.onnx` and `k1_plant.json`. CC BY-NC 4.0. Stored in `checkpoints/` (git-ignored).
- **Command:**
  ```
  uv run --no-project --with mujoco==3.11.0 --with onnxruntime --with "imageio[ffmpeg]" --with numpy --with pillow \
      python third_party/sonic-k1/gear_sonic/scripts/play_k1.py --checkpoint $PWD/checkpoints/sonic-k1 \
      --record experiments/phase0_stock_k1/sonic_k1_samples.mp4 --size 640x360
  ```
- **Setup:** sonic-k1 @c586416, macOS CPU, onnxruntime. 5 ms physics, 50 Hz policy, deterministic, no seed.
- **Result:** 10/10 sample clips finished with no fall (82.3 s of motion in total).
- **Outputs:** video `experiments/phase0_stock_k1/sonic_k1_samples.mp4`; one frame per clip in `experiments/phase0_stock_k1/frames.png`, all inspected.
- **Limitations:**
  - "No fall" only means the root stayed above 0.25 m. Tracking error was not measured.
  - The sample clips are SONIC-K1's own recorded output on held-out clips, so they are easy references for it. This shows the policy runs; it is not a benchmark.
  - Sim is MuJoCo with the sonic-k1 `k1.xml` (booster_assets minus the cameras) and nominal conditions: no added latency or noise.

### G1: SONIC, official sim2sim stack
- **Weights:** HF `nvidia/GEAR-SONIC` @6733128a3d8a523b1418b06bca3cdf61c8b0987f: `model_encoder.onnx`, `model_decoder.onnx`, `observation_config.yaml`, `planner_sonic.onnx`. NVIDIA Open Model License. Not stored in the repo.
- **Stack:** GR00T-WholeBodyControl @1e1ec4f. The C++ `g1_deploy_onnx_ref` (TensorRT 10.13.3.9, CUDA 12.9, onnxruntime 1.16.3) talks over loopback DDS to `run_sim_loop`'s MuJoCo sim (`.venv_sim`, mujoco 4.2.0). Sim mode only; no robot interface.
- **Where:** Antioch session ses-52W725XFRY3NA9YWXDY4FV1KBW, service `sonic_g1`, 1× RTX PRO 6000 Blackwell. Runs g1run2 and g1run3 used a toolchain built interactively in that session. **Reproduction check, g1run4:** `Dockerfile.sonic_g1` was rebuilt from scratch (revision rev-3c34b1ce…, session ses-634A1QMPTENF3HHPQAEV79F8MH, GPU-22f6b3a0) and the `lower` run repeated.
- **Command** (in the session):
  ```
  bash scripts/sonic_g1_sim/run_sim2sim.sh /tmp/g1run2 instant   # run2
  bash scripts/sonic_g1_sim/run_sim2sim.sh /tmp/g1run3 lower     # run3
  /opt/gr00t/.venv_sim/bin/python scripts/sonic_g1_sim/analyze_run.py experiments/phase0_stock_g1/g1runN
  ```
  This follows the documented quickstart flow:
  1. `]` starts control.
  2. The elastic band is released (viewer key 9).
  3. Each of the 13 bundled reference clips is played with `T` and advanced with `N`.
  4. `O` stops control.

  The keys are sent with `tmux send-keys`, and the sim runs headless (`headless_sim.py`, which wraps upstream `run_sim_loop`).
- **Setup:** 200 Hz sim and 50 Hz policy. Deterministic, no seed. Policy inference took about 0.08 ms, and LowState age was 1–6 ms.

| Run | Band release | Fall at release | Clips without fall | Pelvis z range during clips |
|---|---|---|---|---|
| g1run2 | instant (documented key 9) | yes: 1 reset, min z 0.266 m | 13/13 | 0.449–0.743 m |
| g1run3 | lowered 0.25 m over 2.5 s, then released | no: min z 0.762 m | 13/13 | 0.448–0.743 m |
| g1run4 (rebuilt image) | lowered, as in g1run3 | no: min z 0.770 m | 13/13 | 0.449–0.744 m |

- **Instant release.** The band holds G1 slightly above the floor. On instant release, the pelvis was below 0.5 m within 0.4 s and G1 fell, and the sim auto-reset it. Once it was standing, all clips ran with no fall. g1run1 (harness bugs, discarded) showed the same fall on release.
- **Rebuilt image reproduces g1run3.** Every clip's min and mean pelvis z is within 8 mm of g1run3, and the frames look the same. The residual differences come from wall-clock timing between the two processes.
- **After stop.** Each run had 1 reset after `O` (stop). This is expected: the policy goes passive and the robot drops.
- **Visual check.** One mid-clip frame per clip is in `experiments/phase0_stock_g1/g1run{2,3}/clip_frames.png`, and I inspected them. The one-leg hop, lunges, squat, kick and macarena arms are all visible and the robot is upright. The two runs' frames look the same, as expected from a deterministic policy on the same clips.
- **Outputs:** `experiments/phase0_stock_g1/g1run{2,3,4}/`, containing `sim.mp4`, `sim_log.csv`, `events.csv`, `deploy.log` and `summary.json`.
- **Limitations:**
  - "No fall" means upstream's sim did not fire its fall reset (pelvis z < 0.2 m). Clip minimum pelvis heights are above 0.44 m. Tracking error was not measured.
  - The sim ran at 0.965× real time against a wall-clock policy, which is upstream `run_sim_loop`'s own rate with or without rendering. The policy therefore saw slightly slow physics.
  - The "lower" band mode deviates from the documented flow. I added it to separate a release artefact from the policy itself.
  - mujoco 4.2.0 in `.venv_sim` comes from upstream's install script and is unpinned. It differs from the project's 3.11.0.
  - `headless_sim.py`, `run_sim2sim.sh` and `analyze_run.py` are my harness, not upstream code.
  - The 13 clips are the upstream example references, which are not held out.

## Hardware: G1 passive sensor capture (2026-12-22)
This is a read-only `rt/lowstate` subscription that Parth ran on the robot PC. No commands were sent. The robot was lying down in damping. Raw summary: `experiments/hw_g1_lowstate_20261222/summary.txt`.
- **Identity:** `mode_machine` 5 (`g1_29dof_rev_1_0`), `mode_pr` 0. 29 motor slots report (0–28), which confirms 29 DoF.
- **IMU conventions:**
  - The quaternion is ordered w,x,y,z. Lying down it reads [0.707, 0.013, 0.708, −0.005], a 90° pitch.
  - The accelerometer reports specific force: +g along body-up (here −x, −9.81). This is consistent with the quaternion.
  - The `rpy` field is gimbal-locked at 90° pitch, so deploy code must use the quaternion.
- **Noise at rest:**

  | Signal | Measured at rest | Training noise |
  |---|---|---|
  | Gyro | std 0.004 rad/s, bias ≈ 0.003 rad/s | U(±0.2) |
  | Encoder q | std 1e-5 rad | U(±0.01) |
  | dq | std 0.003–0.019 rad/s | U(±1.5) |

  The training noise is kept unchanged. It is identical for both robots, and these numbers are at rest only.
- **Timing:** 1042 Hz, with arrival interval median 0.94 ms and p99 1.9 ms. One gap reached 40.4 ms in 10 s, which is the top of the 0–40 ms delay range used in training.
- **Motor temperatures:** 32–42 °C.
- **Limitations:** this was one 10 s capture at rest. Noise under load or while walking was not measured, and gyro sign conventions could not be checked at rest.


## Phase 1: velocity policies, first wave (seed 0) — 2026-12-22
Training code `aff3716` (verified by `src_sha256` 48c4dc6d… in each `run.json`). Image revision rev-6e84e6e6…, 1× RTX PRO 6000 per run. 30,000 PPO iterations, 4096 envs per robot, seed 0. Checkpoint: the last one (`model_29999.pt` / `policy.onnx`); no checkpoint selection.

Eval code `9f00cf2`. Held-out commands: 56 uniform plus 8 standing (seed 7), 2 s settle and 10 s hold. lin_err = mean |v_xy − cmd_xy| / speed scale (m/s, G1 units). A fall scores |cmd| for the rest of the window.
- mjlab (train sim): 1024 envs, eval seed 10000. `PYTHONPATH=src python scripts/eval_velocity.py --run-dir outputs/<run> --robots <r>` (on the session).
- CPU MuJoCo (test sim, canonical files): 64 episodes. `PYTHONPATH=src uv run python scripts/eval_velocity_mujoco.py --run-dir experiments/<run> --robots <r>`.

| Method | Run | Robot | Sim | lin_err 0 / 20 / 40 ms | yaw_err 20 ms | Fall rate 0 / 20 / 40 ms | Torque sat 20 ms |
|---|---|---|---|---|---|---|---|
| V1 | p1_v1_g1_s0 | G1 | mjlab | 0.107 / 0.102 / 0.112 | 0.197 | 0 / 0 / 0.001 | 0.000 |
| V1 | p1_v1_g1_s0 | G1 | MuJoCo | 0.115 / 0.102 / 0.108 | 0.181 | 0 / 0 / 0 | 0.000 |
| V1 | p1_v1_k1_s0 | K1 | mjlab | 0.105 / 0.118 / 0.144 | 0.093 | 0 / 0 / 0.001 | 0.003 |
| V1 | p1_v1_k1_s0 | K1 | MuJoCo | 0.098 / 0.117 / 0.146 | 0.085 | 0 / 0 / 0 | 0.003 |
| V2 | p1_v1_g1_s0 on K1 | K1 | mjlab | 0.547 / 0.547 / 0.547 | 0.462 | 0.996 / 1.0 / 0.999 | — |
| V2 | p1_v1_g1_s0 on K1 | K1 | MuJoCo | 0.547 / 0.547 / 0.547 | 0.462 | 0 / 1.0 / 0 | — |

- **Training time:** V1-G1 0.79 s/iter (6.6 h), V1-K1 0.74 s/iter (6.2 h), plus 1–10 min env build. Each run is 2.95e9 env steps.
- **V2 fails zero-shot.** In mjlab it falls in nearly every episode. In MuJoCo it either freezes in place without falling (0 and 40 ms) or falls within 2 s (20 ms). Either way lin_err equals |cmd|, so it never tracks.
- **The two sims agree on V1 within 0.01 m/s**, and standing error is at most 0.004 m/s in both. For K1 the two sims share the official geometry; only contacts, solver and timestep differ.
- **Limitations:**
  - One seed only.
  - The MuJoCo test sim uses no domain randomization and starts every episode from the same state, so it has no between-episode randomness apart from the command.
  - The stock-task baseline sanity check (mjlab G1, booster K1) has not run yet.

### V3 (one shared MLP), seed 0
Run `p1_v3_joint_s0`. Training code `aff3716` (src_sha256 48c4dc6d…), 30,000 iterations, 4096 envs per robot (8192 total), 1.26 s/iter (10.5 h). Same eval commands as above.

| Robot | Sim | lin_err 0 / 20 / 40 ms | yaw_err 20 ms | Fall rate 0 / 20 / 40 ms | Torque sat 20 ms |
|---|---|---|---|---|---|
| G1 | mjlab | 0.119 / 0.109 / 0.112 | 0.224 | 0 / 0 / 0.001 | 0.000 |
| G1 | MuJoCo | 0.122 / 0.105 / 0.106 | 0.213 | 0 / 0 / 0 | 0.000 |
| K1 | mjlab | 0.111 / 0.126 / 0.152 | 0.094 | 0 / 0 / 0 | 0.003 |
| K1 | MuJoCo | 0.106 / 0.127 / 0.157 | 0.090 | 0 / 0 / 0 | 0.003 |

**Gate metric (lin_err ratio V3 / V1, seed 0 only):**

| Robot | Sim | 0 ms | 20 ms (gate) | 40 ms |
|---|---|---|---|---|
| G1 | mjlab | 1.115 | **1.067** | 0.998 |
| K1 | mjlab | 1.054 | **1.066** | 1.057 |
| G1 | MuJoCo | 1.063 | 1.023 | 0.981 |
| K1 | MuJoCo | 1.082 | 1.085 | 1.074 |

V3 is within 15% of V1 on both robots, in both sims, at every delay, for seed 0. **This is not a gate result.** The benchmark rules need 3 seeds, and the gate decision is Parth's. V3 costs 10.5 GPU-h for both robots; the two V1 runs together cost 12.8 GPU-h.

### V6 (V1-G1 fine-tuned on K1), seed 0
Run `p1_v6_k1_s0`. Code `8b92e49` (src_sha256 24c8b9db…). Initialized from `p1_v1_g1_s0/model_29999.pt` (actor, critic and normalizer, with the 70 G1-constant normalizer dims aligned; see decisions). 6,000 iterations on K1 at 4096 envs, 0.65 s/iter: **1.09 GPU-h adaptation, plus 6.6 GPU-h of G1 pretraining (stated separately).**

| Robot | Sim | lin_err 0 / 20 / 40 ms | yaw_err 20 ms | Fall rate | Torque sat 20 ms |
|---|---|---|---|---|---|
| K1 | mjlab | 0.114 / 0.124 / 0.147 | 0.097 | 0 / 0 / 0 | 0.003 |
| K1 | MuJoCo | 0.107 / 0.125 / 0.152 | 0.094 | 0 / 0 / 0 | 0.003 |

- V6 / V1-K1 at 20 ms: 1.055 (mjlab), 1.064 (MuJoCo). That compares V6's 6k K1 iterations with V1-K1's 30k.
- **The equal-budget comparison (V1-K1 at 6k iterations) is still pending.** It comes from the learning-curve evals.

### V2 diagnostic: G1 policy on K1 with the V6 normalizer alignment, no training
`PYTHONPATH=src uv run python scripts/eval_velocity.py --run-dir experiments/p1_v1_g1_s0 --robots k1 --num-envs 64 --device cpu --align-normalizer` (CPU, 64 envs, not the 1024-env GPU protocol).

| Delay | lin_err | Fall rate |
|---|---|---|
| 0 ms | 0.542 | 0.33 |
| 20 ms | 0.537 | 0.36 |
| 40 ms | 0.547 | 0.41 |

- Falls drop from about 100% to about 35%, but the policy still does not track: lin_err ≈ |cmd|. The normalizer blow-up explains part of V2's falls, not its failure to transfer.

### Eval refactor check
`apply_eval_overrides` was split out in `8e69846`. Re-running the V1-K1 mjlab eval afterwards reproduces lin_err to 1e-5 at all delays (`experiments/p1_v1_k1_s0/eval_mjlab_recheck.json`).

### Baseline sanity check: stock mjlab G1 velocity task, seed 0
Run `p1_stock_g1_s0`. Task `Mjlab-Velocity-Flat-Unitree-G1` (mjlab 1.6.0, unmodified), 30,000 iterations, 4096 envs, agent and env seed 0. Training started 18:49 UTC and ended about 00:12 UTC, so roughly 5.4 GPU-h. Queued from code `8b92e49`; the stock task does not use our code.
Eval (code `cedca1a`, eval seed 10000, 1024 envs, Phase 1 command set):
`PYTHONPATH=src python scripts/eval_stock_velocity.py --task Mjlab-Velocity-Flat-Unitree-G1 --robot g1 --checkpoint outputs/p1_stock_g1_s0/logs/rsl_rl/g1_velocity/2026-12-22_18-49-03/model_29999.pt --out outputs/p1_stock_g1_s0/eval_mjlab.json`

| Run | lin_err 0 / 20 / 40 ms | Fall rate 0 / 20 / 40 ms |
|---|---|---|
| stock G1 | 0.095 / **0.089** / 0.338 | 0 / 0 / 0.205 |
| V1-G1 (ours) | 0.107 / **0.102** / 0.112 | 0 / 0 / 0.001 |

- **V1-G1 / stock at 20 ms: 1.148.** V1 is about 15% worse at 0 and 20 ms. At 40 ms it is far better, because stock trains without action delay.
- **Untested explanation:** stock's actor observes `base_lin_vel` (`mjlab/tasks/velocity/velocity_env_cfg.py:77`), but ours does not. AGENTS lists the actor inputs, and lin vel is not one of them. Stock also differs in other ways:
  - no delay or gain DR
  - a vx curriculum
  - wz trained only in ±0.5
- Stock yaw error is not comparable, because our command set uses wz up to 1.0.
- The plan says to stop and report if V1 is "clearly worse" than stock. This is reported to Parth for a decision. **Seeds 1 and 2 are on hold until then.**

### V4 (per-robot encoder/decoder, shared trunk) and V5 (V3 + body randomization), seed 0
Runs `p1_v4_joint_s0` and `p1_v5_joint_s0`. Training code `9f00cf2` (src_sha256 f3649a02…). B = 30,000 iterations, 4096 envs per robot.
- V4: 1.27 s/iter, 10.9 GPU-h.
- V5: 1.39 s/iter, 11.0 GPU-h.

Evals use code `cedca1a`:
- mjlab: eval seed 10000, 1024 envs, nominal bodies (V5's body randomization is off at eval).
- MuJoCo: 64 episodes.

Commands:
- `PYTHONPATH=src python scripts/eval_velocity.py --run-dir outputs/<id> --robots g1,k1` (on the session)
- `PYTHONPATH=src uv run python scripts/eval_velocity_mujoco.py --run-dir experiments/<id> --robots g1,k1` (local)
- V4 uses `policy_<robot>.onnx`.

| Run | Robot | Sim | lin_err 0 / 20 / 40 ms | Fall rate | Torque sat 20 ms |
|---|---|---|---|---|---|
| V4 | G1 | mjlab | 0.105 / 0.099 / 0.104 | 0 / 0 / 0 | 0 |
| V4 | K1 | mjlab | 0.104 / 0.114 / 0.137 | 0 / 0 / 0 | 0.003 |
| V4 | G1 | MuJoCo | 0.107 / 0.098 / 0.100 | 0 / 0 / 0 | 0 |
| V4 | K1 | MuJoCo | 0.098 / 0.115 / 0.143 | 0 / 0 / 0 | 0.003 |
| V5 | G1 | mjlab | 0.105 / 0.108 / 0.116 | 0 / 0 / 0.004 | 0 |
| V5 | K1 | mjlab | 0.106 / 0.118 / 0.142 | 0 / 0 / 0 | 0.002 |
| V5 | G1 | MuJoCo | 0.112 / 0.112 / 0.110 | 0 / 0 / 0 | 0 |
| V5 | K1 | MuJoCo | 0.098 / 0.118 / 0.147 | 0 / 0 / 0 | 0.002 |

Ratio to V1 at 20 ms (seed 0):

| Run | G1 mjlab | K1 mjlab | G1 MuJoCo | K1 MuJoCo |
|---|---|---|---|---|
| V3 | 1.067 | 1.066 | 1.023 | 1.085 |
| V4 | 0.970 | 0.966 | 0.961 | 0.983 |
| V5 | 1.059 | 1.000 | 1.098 | 1.009 |

- All three joint methods are within 15% of V1 on both robots, for seed 0. **This is not a gate result**: there is one seed, and the gate decision is Parth's.
- V4 is one checkpoint, but its encoder and decoder are per-robot (trunk shared). Whether that counts as "one shared checkpoint" for the gate is for Parth to decide.

### Equal-budget comparison: V6 (G1 fine-tuned on K1) vs V1-K1 (scratch), seed 0, mjlab 20 ms
Fixed-budget checkpoints, not best-on-eval. Same eval protocol as above (eval seed 10000, 1024 envs):
`PYTHONPATH=src python scripts/eval_velocity.py --run-dir outputs/<id> --robots k1 --checkpoint model_N.pt --delays-ms 20 --out eval_curve_N.json`

| K1 iterations | V1-K1 scratch lin_err | V6 fine-tune lin_err |
|---|---|---|
| 2,000 | 0.133 | 0.125 |
| 4,000 | — | 0.120 |
| 6,000 | **0.116** | **0.124** (model_5999, the final V6 checkpoint) |
| 10,000 | 0.121 | — |
| 20,000 | 0.118 | — |
| 30,000 | 0.118 | — |

- Fine-tuning is ahead at 2k iterations. **Scratch catches up by 6k and is better there**: 0.116 vs 0.124, V6/V1 = 1.07.
- V1-K1 is converged by about 6k iterations, which is about 1.2 GPU-h at 0.74 s/iter.
- On top of that, V6 carries 6.6 GPU-h of G1 pretraining.
- **For velocity tracking on flat ground, seed 0, G1→K1 transfer gives no benefit at equal budget or at convergence.** One seed only. Eval noise across seeds is not yet measured.

### Learning curves, seed 0, mjlab 20 ms lin_err (fixed checkpoints)
Each cell is lin_err, then cumulative GPU-h in parentheses. For joint runs (V3–V5), the GPU-h covers both robots. Fall rate is 0 at every point.
Eval command: `PYTHONPATH=src python scripts/eval_velocity.py --run-dir outputs/<id> --robots <r> --checkpoint model_N.pt --delays-ms 20 --out eval_curve_N.json` (code `cedca1a`, eval seed 10000, 1024 envs). The 30k column is the final eval.

| Run | Robot | 2k | 6k | 10k | 20k | 30k |
|---|---|---|---|---|---|---|
| V1 | G1 | 0.142 (0.4) | 0.112 (1.3) | 0.107 (2.2) | 0.107 (4.4) | 0.102 (6.6) |
| V1 | K1 | 0.133 (0.4) | 0.116 (1.2) | 0.121 (2.1) | 0.118 (4.1) | 0.118 (6.2) |
| V3 | G1 | 0.163 (0.7) | 0.121 (2.1) | 0.103 (3.5) | 0.099 (7.0) | 0.109 (10.5) |
| V3 | K1 | 0.135 (0.7) | 0.127 (2.1) | 0.122 (3.5) | 0.120 (7.0) | 0.126 (10.5) |
| V4 | G1 | 0.157 (0.7) | 0.133 (2.1) | 0.115 (3.5) | 0.106 (7.1) | 0.099 (10.6) |
| V4 | K1 | 0.158 (0.7) | 0.130 (2.1) | 0.122 (3.5) | 0.117 (7.1) | 0.114 (10.6) |
| V5 | G1 | 0.255 (0.8) | 0.146 (2.3) | 0.131 (3.9) | 0.110 (7.7) | 0.108 (11.6) |
| V5 | K1 | 0.326 (0.8) | 0.125 (2.3) | 0.121 (3.9) | 0.120 (7.7) | 0.118 (11.6) |
| V6 | K1 | 0.125 (0.4) | 0.124 (1.1) | — | — | — |

V6 has a 4k point too: 0.120 at 0.7 GPU-h. Its GPU-h excludes 6.6 GPU-h of G1 pretraining.

- **Checkpoint-to-checkpoint noise is about ±0.01** after 10k. For example, V3 G1 reads 0.099 at 20k and 0.109 at 30k. Seed-0 differences of 5–10% between methods are inside that noise. Seeds 1–2 are needed before drawing conclusions.
- **Per GPU-hour, the separate V1 policies converge fastest.** Joint runs pay for two robots per iteration. V5's body randomization slows early learning a lot (2k: 0.26 / 0.33).

## Phase 1: 3-seed results (seeds 0–2) — 2026-12-23
mjlab, 1024 envs, eval seed 10000 + train seed, final checkpoint. Eval command: `PYTHONPATH=src python scripts/eval_velocity.py --run-dir outputs/<id> --robots <r>`. Seed 0 code `cedca1a`/`9f00cf2` (see seed-0 sections). Seeds 1–2 launched at `cedca1a`; the src hash at train time is in each `run.json` (later source changes were opt-in and off by default). V3 and V5 stay seed-0 only (exploratory, docs/decisions.md).

lin_err at 20 ms, per seed (s0 / s1 / s2), mean and range. Falls are 0% for every row except V2.

| Method | Robot | s0 / s1 / s2 | Mean | Range |
|---|---|---|---|---|
| V1 | G1 | 0.102 / 0.091 / 0.099 | 0.097 | 0.011 |
| V1 | K1 | 0.118 / 0.120 / 0.115 | 0.118 | 0.005 |
| V2 (V1-G1 mapped to K1) | K1 | 0.547 / 0.547 / 0.547, falls 100 / 97.8 / 100% | 0.547 | — |
| V4 | G1 | 0.099 / 0.089 / 0.101 | 0.097 | 0.012 |
| V4 | K1 | 0.114 / 0.118 / 0.116 | 0.116 | 0.004 |
| V6 (6k) | K1 | 0.124 / 0.125 / 0.116 | 0.122 | 0.009 |
| V1 at 6k (`--checkpoint model_6000.pt`) | K1 | 0.116 / 0.123 / 0.114 | 0.118 | 0.009 |

0 ms / 40 ms means: V1-G1 0.103 / 0.105, V1-K1 0.106 / 0.142, V4-G1 0.103 / 0.104, V4-K1 0.105 / 0.140, V6 0.110 / 0.146.

- **V4 / V1 at 20 ms: G1 1.00, K1 0.98** (3 seeds, mjlab). Within the 15% gate threshold. MuJoCo cross-check for V4 is seed 0 only. Gate decision is Parth's.
- **Equal budget (6k): V6 0.122 vs V1-K1 0.118.** Fine-tuning the G1 policy gives no gain over K1 scratch, now over 3 seeds. Seed-0 conclusion holds.
- V2 fails on every seed.

## Translator (X1, X2, X1r) — 2026-12-23
Design: docs/decisions.md 2026-12-23. Frozen source policy; learned obs and action residual adapters (zero-init); source-constant obs dims pinned. 6k iterations of PPO on the target's Phase 1 task (same rewards, DR, delay). Sources are V1 policies; "held out" means a V1 seed the translator never saw.

Eval: `PYTHONPATH=src python scripts/eval_velocity.py --run-dir outputs/<id> --robots <target> --source-ckpt outputs/<src>/model_<it>.pt --export-onnx policy_src_<tag>.onnx --out eval_src_<tag>.json` (mjlab, 1024 envs, eval seed 10000 + translator seed). MuJoCo: `PYTHONPATH=src python scripts/eval_velocity_mujoco.py --run-dir experiments/<id> --robots k1 --onnx policy_src_<tag>.onnx --out eval_mujoco_src_<tag>.json` (CPU, 64 episodes; eval seed not recorded in the JSON). Code: X1, T0, X2 s0 at `2bd7aba`; X2 s1–s2 and X1r at `2bd7aba` + the NaN fix (uncommitted at time of writing; inert for runs without NaN).

### G1 → K1, K1 lin_err at 20 ms (falls)
Baselines: V1-K1 0.118 mjlab (3 seeds), 0.117 MuJoCo (seed 0 only).

| Source fed in | V2 | T0 (`p1_x1t0_k1_s0`, untrained) | X1 (`p1_x1_k1_s0`, trained on s0) | X2 s0 / s1 / s2 (`p1_x2_k1_s*`, trained on s0+s1) mjlab | X2 mean mjlab / MuJoCo | × V1-K1 mjlab / MuJoCo |
|---|---|---|---|---|---|---|
| V1-G1 s0 | 0.547 (100%) | 0.538 (34%) | 0.125 (0%) | 0.126 / 0.133 / 0.131 | 0.130 / 0.132 | 1.10 / 1.13 |
| V1-G1 s1 | 0.547 (98%) | 0.536 (34%) | 0.237 (6.8%) held out | 0.128 / 0.125 / 0.124 | 0.126 / 0.128 | 1.07 / 1.09 |
| **V1-G1 s2 (held out)** | 0.547 (100%) | 0.536 (31%) | 0.168 (0.2%) | **0.147 / 0.142 / 0.163** (falls 0.2 / 0.1 / 0.9%) | **0.151 / 0.155** | **1.28 / 1.33** |
| V1-G1 s0 @10k | — | 0.529 (29%) | 0.141 (0.1%) | 0.123 / 0.136 / 0.137 | 0.132 / 0.137 | 1.12 / 1.17 |
| V1-G1 s0 @20k | — | 0.533 (31%) | 0.149 (0%) | 0.132 / 0.144 / 0.134 | 0.137 / 0.140 | 1.16 / 1.20 |

MuJoCo per seed, held-out s2: 0.148 / 0.153 / 0.165, falls 0 / 1.6 / 0%. T0 MuJoCo: 0.549 (45%) on s0, 0.546 (44%) on s2. X1 MuJoCo: s0 0.126 (0%), s1 0.246 (7.8%), s2 0.168 (0%).
40 ms, X2 on held-out s2, mjlab: 0.166 / 0.170 / 0.194, falls 0.2 / 1.0 / 2.5%.

- **The translator transfers G1 policies it never saw to K1.** Fixed mapping (V2) falls ~100%; the untrained translator (T0) falls ~30–45% and does not track. Trained adapters do the work.
- **Two training sources beat one.** Held-out s2: X1 1.42×, X2 1.28× (mjlab). X1 on held-out s1 was 2.0× with 6.8% falls.
- **Against the proposed bar (≤1.3× V1-K1 and <5% falls at 20 ms, both sims; not yet confirmed by Parth): borderline.** Mean 1.28× mjlab, 1.33× MuJoCo; seed 2 alone is 1.38× / 1.41×. Falls are under 2% everywhere at 20 ms.
- On its training sources X2 is within 7–13% of scratch. V6 (per-policy fine-tuning) is 1.04×.

### K1 → G1 (X1r): failed
`p1_x1rb_g1_s0` (trained on V1-K1 s0), G1 falls at 20 ms: s0 100%, s1 100%, s2 100%, s0@10k 71%, s0@20k 100%; lin_err 0.547–0.549. T0r (`p1_x1rbt0_g1_s0`) falls 99–100%. V1-G1 from scratch at 6k: 0.112, 0% falls. Training ended at mean episode length 75 steps.
The first attempt (`p1_x1r_g1_s0`) crashed on NaN after a constraint-buffer overflow; it and its T0 (`p1_x1rt0_g1_s0`) are invalid (see INVALID.txt in each folder).
Likely cause (untested): T0r starts from ~100% falls (vs ~30% for G1→K1), and the zero-init residuals plus std 0.3 cannot escape within 6k iterations. Action scale and PD gains differ between robots.

### Limitations
- One held-out source (V1-G1 s2). All sources share the V1 recipe and architecture, so "unseen policy" is a weak test.
- MuJoCo: 64 episodes (one fall = 1.6%); V1-K1 MuJoCo baseline is seed 0 only.
- One direction works. K1 → G1 does not, at this budget.
- Sim only.

### K1 → G1 diagnostic: fixed corrections (no training) — 2026-12-23
`PYTHONPATH=src python scripts/diag_x1r_scale.py --run-dir outputs/p1_x1rbt0_g1_s0 --num-envs 64` (CPU, mjlab, 20 ms, eval seed 10000, source V1-K1 s0, T0r model_0, code `e4b31e1` + this script). Output: `experiments/p1_x1rbt0_g1_s0/diag_x1r_scale.{json,log}`.

Action scale (rad per unit action), G1 vs K1: hip pitch 0.548 vs 0.094 (K1/G1 0.17), hip roll 0.351 vs 0.109 (0.31), hip yaw 0.548 vs 0.062 (0.11), knee 0.351 vs 0.125 (0.36), ankles 0.439 vs 0.100 (0.23), shoulders 0.439 vs 0.350 (0.80). Default angles differ slightly (hip pitch −0.31 vs −0.40, knee 0.67 vs 0.80).

| Variant | lin_err | Falls | Torque sat |
|---|---|---|---|
| base (T0r) | 0.547 | 98.4% | 0.52 |
| zero: G1-only slots (waist, wrists) held at default | 0.547 | 100% | — |
| gain: zero + per-slot gain s_K1/s_G1 (same radians per action) | 0.551 | 100% | 0.014 |
| abs: zero + absolute-angle matching | 0.552 | 100% | 0.021 |

Pipeline sanity: the same translator with its K1 source evaluated on K1 gives 0.1170 lin_err, 0% falls; V1-K1 s0 directly gives 0.1171. The translator path is not the cause.

- The K1 policy's leg actions move G1's joints 3–9× further than on K1. That explains base torque saturation (0.52), but fixing it (gain, abs) does not stop the falls.
- The untrained waist/wrist outputs are not the cause either (zero ≈ base).
- Conclusion: no fixed joint-wise correction makes the K1 policy balance G1. The residual adapters would have to learn a large change from a ~100%-fall start.

### K1 → G1, option 2: gain init, std 1.0, 12k iterations — 2026-12-23
`p1_x1rg_g1_s0`: translator trained on V1-K1 s0, `--translator-gain scale --translator-init-std 1.0`, 12k iterations (2.5 GPU-h, 0.75 s/iter, GPU 2), seed 0. T0g `p1_x1rgt0_g1_s0` = same, untrained. Code: `e4b31e1` + gain code (src_sha256 `7153624d…` in run.json; committed after the run). Eval commands as above, `--robots g1`; mjlab 1024 envs, eval seed 10000; MuJoCo 64 episodes.

G1 lin_err (falls), 20 ms. Baseline V1-G1 0.097 (3 seeds, mjlab); 0.112 at 6k.

| Source fed in | T0g mjlab | X1rg mjlab | X1rg MuJoCo | × V1-G1 mjlab |
|---|---|---|---|---|
| V1-K1 s0 (trained on) | 0.550 (100%) | 0.095 (0%) | 0.098 (0%) | 0.98 |
| V1-K1 s0 @10k | 0.549 (99.7%) | 0.142 (0.3%) | 0.139 (0%) | 1.46 |
| V1-K1 s0 @20k | 0.549 (100%) | 0.140 (0%) | 0.132 (0%) | 1.44 |
| V1-K1 s1 (held out) | 0.551 (100%) | 0.147 (0.2%) | 0.136 (0%) | 1.52 |
| V1-K1 s2 (held out) | 0.553 (100%) | 0.403 (16.5%) | 0.430 (4.7%) | 4.2 |

0 / 40 ms mjlab: s0 0.104 / 0.101 (0 / 0.1%); s1 0.162 / 0.194 (2.1 / 4.0%); s2 0.371 / 0.505 (14.9 / 40.5%). MuJoCo 40 ms: s2 0.554 (46.9%), others ≤ 4.7%.

- The gain init plus more exploration and budget makes K1 → G1 trainable (X1rb: 100% falls). Untrained, it still falls 100%: the training does the work.
- Held-out reuse: two of three unseen K1 policies (s0 checkpoints, s1) transfer at 1.4–1.5×, under 1% falls at 20 ms. s2 does not. Same pattern as X1 in the G1 → K1 direction.
- Against the proposed bar (≤1.3×, <5% falls, both sims): fails on held-out sources.

Too-good check (`cd <tmp with outputs -> experiments>; PYTHONPATH=src:scripts python scripts/diag_translator_ablate.py --run-dir outputs/p1_x1rg_g1_s0 --robot g1 --num-envs 128 --source-ckpt outputs/p1_v1_k1_<tag>/model_29999.pt --out diag_translator_ablate_src_<tag>.json`; CPU mjlab, 128 envs, 20 ms, eval seed 10000; output `experiments/p1_x1rg_g1_s0/diag_translator_ablate_src_{s0,s1}.json`):

| Source | base | source output zeroed | source output shuffled across envs |
|---|---|---|---|
| V1-K1 s0 | 0.097 (0%) | 0.574 (100%) | 0.559 (100%) |
| V1-K1 s1 (held out) | 0.147 (0%) | 0.574 (100%) | 0.562 (100%) |

- Without a meaningful source action the translated policy falls every episode. The adapters do not control G1 on their own; the K1 policy's actions carry the control. The check does not rule out the adapter doing a large share of the work on top of the source.

### K1 → G1, X2r: two training sources — 2026-12-23
`p1_x2rg_g1_s0`: translator trained on V1-K1 s0 + s1 (s2 held out), same recipe as X1rg (`--translator-gain scale --translator-init-std 1.0`, 12k iterations), seed 0. 2.7 GPU-h (0.82 s/iter, GPU 2). Code: src_sha256 `7153624d…` (= `src/` at `1c293e2`). Eval commands as above, `--robots g1`; mjlab 1024 envs, eval seed 10000; MuJoCo 64 episodes. Baselines at 20 ms: V1-G1 0.097 mjlab (3 seeds), 0.102 MuJoCo (seed 0 only).

G1 lin_err (falls), 20 ms:

| Source fed in | X2rg mjlab | X2rg MuJoCo | × V1-G1 mjlab / MuJoCo | X1rg mjlab (one source) |
|---|---|---|---|---|
| V1-K1 s0 (trained on) | 0.101 (0%) | 0.099 (0%) | 1.04 / 0.97 | 0.095 (0%) |
| V1-K1 s1 (trained on) | 0.101 (0%) | 0.099 (0%) | 1.04 / 0.97 | 0.147 (0.2%), held out |
| **V1-K1 s2 (held out)** | **0.113 (0%)** | **0.107 (0%)** | **1.16 / 1.05** | 0.403 (16.5%) |
| V1-K1 s0 @10k (held out) | 0.109 (0%) | 0.110 (0%) | 1.12 / 1.08 | 0.142 (0.3%) |
| V1-K1 s0 @20k (held out) | 0.115 (0%) | 0.112 (0%) | 1.19 / 1.10 | 0.140 (0%) |

40 ms, held-out s2: mjlab 0.129 (0.1%), MuJoCo 0.120 (0%). All sources at 40 ms: ≤ 0.5% falls mjlab, 0% MuJoCo.

Too-good check, held-out s2 (`diag_translator_ablate.py`, CPU mjlab, 128 envs, 20 ms, eval seed 10000; `experiments/p1_x2rg_g1_s0/diag_translator_ablate_src_s2.json`): base 0.116 (0%), source output zeroed 0.565 (94.5%), shuffled 0.569 (100%). The K1 policy's actions carry the control.

- **Meets the proposed bar (≤1.3× V1, <5% falls, both sims; not yet confirmed by Parth) on every held-out source**, at 20 and 40 ms.
- Two training sources fix the held-out failure seen with one (s2: 0.403 → 0.113). Same direction as G1 → K1 (X1 → X2), larger effect here.
- Limitations: one translator seed; one held-out final policy (s2) plus two s0 checkpoints; all sources share the V1 recipe and architecture; MuJoCo baseline is seed 0 only; sim only.

### K1 → G1, X2r: 3 seeds — 2026-12-25
`p1_x2rg_g1_s{0,1,2}`, same recipe (V1-K1 s0 + s1 sources, s2 held out; gain scale, std 1.0, 12k iterations). src_sha256 `7153624d…` (= `src/` at `1c293e2`) for all three. Train 2.7 / 3.1 / 3.0 GPU-h (GPU 2). mjlab 1024 envs, eval seed 10000 + seed; MuJoCo 64 episodes per seed (eval seed not recorded). Commands as above. Baselines at 20 ms: V1-G1 0.097 mjlab (3 seeds), 0.102 MuJoCo (seed 0 only).

G1 lin_err at 20 ms, seeds 0 / 1 / 2 (mean). Falls 0% in every cell.

| Source fed in | mjlab | MuJoCo | × V1-G1 mjlab / MuJoCo |
|---|---|---|---|
| V1-K1 s0 (trained on) | 0.101 / 0.096 / 0.094 (0.097) | 0.099 / 0.097 / 0.094 (0.097) | 1.00 / 0.95 |
| V1-K1 s1 (trained on) | 0.101 / 0.098 / 0.098 (0.099) | 0.099 / 0.094 / 0.095 (0.096) | 1.02 / 0.94 |
| **V1-K1 s2 (held out)** | **0.113 / 0.112 / 0.110 (0.112)** | **0.107 / 0.111 / 0.104 (0.107)** | **1.15 / 1.05** |
| V1-K1 s0 @10k (held out) | 0.109 / 0.104 / 0.113 (0.109) | 0.110 / 0.100 / 0.122 (0.111) | 1.12 / 1.09 |
| V1-K1 s0 @20k (held out) | 0.115 / 0.115 / 0.116 (0.115) | 0.112 / 0.119 / 0.119 (0.117) | 1.19 / 1.14 |

40 ms, held-out s2: mjlab 0.129 / 0.123 / 0.123 (falls 0.1 / 0 / 0.5%), MuJoCo 0.120 / 0.114 / 0.103 (0%). 0 ms mjlab falls ≤ 0.6% everywhere.

Too-good check on held-out s2, per seed (CPU mjlab, 128 envs, 20 ms; `diag_translator_ablate_src_s2.json` in each run dir): base 0.116 / 0.112 / 0.110 (0%); source zeroed 0.565 / 0.566 / 0.574 (94.5 / 100 / 100% falls); shuffled 0.569 / 0.563 / 0.560 (100%).

- **All three seeds meet the proposed bar (≤1.3× V1, <5% falls, both sims) on every held-out source, at 20 and 40 ms.** Spread across seeds ≤ 0.009 mjlab, ≤ 0.022 MuJoCo.
- The source policy is essential in every seed.
- Limitations: one fully held-out final policy (V1-K1 s2) plus two s0 checkpoints; all sources share the V1 recipe and architecture, so "unseen policy" is still a weak test; the G1 → K1 direction (X2) is 1.28× / 1.33× and borderline; MuJoCo baseline seed 0 only; sim only.

## Bring your own policy (BYOP) — 2026-12-26
Foreign source: stock mjlab G1 velocity policy (`p1_stock_g1_s0`, model_29999.pt), plugged in through `configs/policies/mjlab_stock_g1.yaml` + `policies/foreign.py` (code `842f458`). It reads the true base linear velocity, given as sim-only extra obs.

Wrapper check (CPU mjlab, 256 envs, 20 ms, eval seed 10000): stock natively in its own task 0.0885 (0% falls); through ForeignSource on our G1 env with our eval's PD-gain randomization removed 0.0891 (0%). With our eval protocol unchanged (PD gains x0.8–1.2 at startup, which stock never trained with): 0.112 (0.4%). MuJoCo (nominal, 64 episodes): 0.090 (0%).
Side finding: the earlier "V1-G1 is 1.148x stock" compared V1 under our eval (with PD-gain DR) against stock under its own (without). Not apples to apples; our internal comparisons are unaffected.

### B0: X2 G1 → K1 translators zero-shot on the stock G1 policy
`experiments/byop_b0/run_b0.sh`: `eval_velocity.py --run-dir outputs/p1_x2_k1_s<N> --robots k1 --device cpu --num-envs 256 --delays-ms 20 --source-ckpt configs/policies/mjlab_stock_g1.yaml:<stock ckpt> --export-onnx policy_src_stock.onnx --out eval_src_stock_cpu.json`, then `eval_velocity_mujoco.py ... --onnx policy_src_stock.onnx` (64 episodes). Eval seed 10000 + seed.

| K1 lin_err at 20 ms (falls) | s0 | s1 | s2 | Mean | × V1-K1 |
|---|---|---|---|---|---|
| mjlab (CPU, 256 envs) | 0.346 (37.1%) | 0.311 (16.4%) | 0.395 (32.4%) | 0.351 (28.6%) | 2.97 |
| MuJoCo | 0.342 (42.2%) | 0.294 (18.8%) | 0.393 (37.5%) | 0.343 (32.8%) | 2.93 |

For comparison, the same translators on held-out V1-G1 s2: 0.151 mjlab, under 1% falls.
- **Zero-shot to a foreign policy fails.** Translators trained only on V1-family sources do not generalize to a policy from a different recipe and obs layout. Expected: B1 trains with the stock policy among the sources.
- Video: `experiments/videos/stock_g1_to_k1_x2s1_zeroshot.mp4` (not tracked).

### B1: G1 → K1 translator trained with V1-G1 s0 + stock mjlab G1 — 2026-12-27
`p1_b1_k1_s{0,1,2}` (`experiments/byop_b1/b1_chain.sh`): `--source-ckpt outputs/p1_v1_g1_s0/model_29999.pt --source-ckpt configs/policies/mjlab_stock_g1.yaml:outputs/p1_stock_g1_s0/model_29999.pt --translator-gain scale --translator-init-std 1.0`, 12k iterations. Actor obs include the sim-only lin vel (run.json `actor_lin_vel_sim_only: true`). src_sha256 `707f75dd…` (= `src/` at `842f458`). Train 2.50 / 2.62 / 2.66 GPU-h (session ses-7J1F…). Eval: mjlab 1024 envs, eval seed 10000 + seed; MuJoCo 64 episodes (`experiments/byop_b1/checks.sh`). Baselines at 20 ms: V1-K1 0.118 mjlab (3 seeds), 0.117 MuJoCo (seed 0).

K1 lin_err at 20 ms, seeds 0 / 1 / 2 (mean). Falls ≤ 0.6% in every cell at 20 ms.

| Source fed in | mjlab | MuJoCo | × V1-K1 mjlab / MuJoCo | X2 mjlab (V1 s0+s1 sources) |
|---|---|---|---|---|
| V1-G1 s0 (trained on) | 0.122 / 0.114 / 0.118 (0.118) | 0.118 / 0.111 / 0.118 (0.116) | 1.00 / 0.99 | 0.130 |
| stock mjlab G1 (trained on, foreign) | 0.124 / 0.122 / 0.123 (0.123) | 0.124 / 0.117 / 0.122 (0.121) | 1.04 / 1.03 | 0.351 zero-shot (28.6% falls) |
| **V1-G1 s1 (held out)** | 0.137 / 0.136 / 0.145 (0.139) | 0.139 / 0.134 / 0.148 (0.140) | **1.18 / 1.20** | trained on |
| **V1-G1 s2 (held out)** | 0.132 / 0.123 / 0.140 (0.132) | 0.127 / 0.122 / 0.142 (0.130) | **1.12 / 1.11** | 0.151 (1.28×) |
| V1-G1 s0 @10k (held out) | 0.133 / 0.133 / 0.133 (0.133) | 0.135 / 0.130 / 0.135 (0.133) | 1.13 / 1.14 | 0.132 |
| V1-G1 s0 @20k (held out) | 0.146 / 0.140 / 0.144 (0.143) | 0.145 / 0.140 / 0.146 (0.143) | 1.21 / 1.22 | 0.137 |

0 / 40 ms: falls ≤ 2.0% everywhere (max: s2 seed 0 at 0 ms, mjlab); 40 ms held-out s2 0.148 mjlab, 0.150 MuJoCo.

Too-good check, held-out s2 (`experiments/byop_b1/ablate.sh`, CPU mjlab, 128 envs, 20 ms): base 0.134 / 0.122 / 0.143 (0%); source output zeroed 0.550 / 0.552 / 0.550 (46 / 52 / 48% falls: K1 can partly stand, cannot walk); shuffled 0.570 / 0.567 / 0.562 (100%). The source carries the walking.

- **The stock (foreign) policy now runs on K1 at 1.04× scratch, 0% falls, in both sims** (zero-shot X2: 2.97×, 29% falls). It was in the training set, so this is not yet a held-out foreign policy.
- **Held-out V1 policies transfer better than with X2** (s2: 1.12× vs 1.28×) although B1 saw only one V1 policy. A second, different training source seems to help more than a second V1 seed. One comparison, X2 used the older recipe (6k, std 0.3, no gain), so the recipe is confounded.
- Against the proposed bar (≤1.3×, <5% falls, both sims; not confirmed by Parth): every held-out source passes.
- Limitations: no held-out foreign policy yet (only one foreign policy exists); the stock source gets the true lin vel (sim-only); MuJoCo baseline seed 0 only; sim only.
- Video: `experiments/videos/stock_g1_to_k1_b1s0.mp4` (stock on G1 | K1 via B1 | K1 zero-shot via X2; not tracked).

### B2: held-out foreign policy (stock mjlab G1 seed 1) through B1 and X2 — 2026-12-28
Source `p1_stock_g1_s1`: `python -m mjlab.scripts.train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096 --agent.max-iterations 30000 --agent.seed 1 --env.seed 1 --agent.logger tensorboard --agent.upload-model False` (same as `p1_stock_g1_s0` except the seed), 5.45 GPU-h (5:27:18), session ses-6YEF…; checkpoint `model_29999.pt` copied to `model_last.pt`; no checkpoint selection. Never seen by any translator. Chain `experiments/byop_b2/b2_chain.sh`. Eval: `scripts/eval_velocity.py --run-dir outputs/<run> --robots k1 --source-ckpt configs/policies/mjlab_stock_g1.yaml:outputs/p1_stock_g1_s1/model_last.pt --export-onnx policy_src_stock1.onnx --out eval_src_stock1.json` (mjlab 1024 envs, eval seed 10000 + translator seed; code src_sha256 `707f75dd…` = `src/` at `842f458`). MuJoCo: `experiments/byop_b2/mujoco_b2.sh` (CPU, 64 episodes, eval code at `f338a7e`, eval seed not recorded). Baselines at 20 ms: V1-K1 0.118 mjlab (3 seeds), 0.117 MuJoCo (seed 0).

Source on G1, native stock eval (`scripts/eval_stock_velocity.py`, 1024 envs): 0.090 / 0.085 / 0.290 at 0 / 20 / 40 ms, falls 0 / 0 / 15.8%. Stock s0: 0.095 / 0.089 / 0.338, falls 0 / 0 / 20.5%. Both stock policies fail at 40 ms on their own robot.

K1 lin_err at 20 ms, translator seeds 0 / 1 / 2 (mean), falls in brackets:

| Translator | mjlab | MuJoCo | × V1-K1 mjlab / MuJoCo |
|---|---|---|---|
| **B1** (V1-G1 s0 + stock s0 in training) | 0.141 / 0.141 / 0.140 (**0.141**), 0 / 0 / 0% | 0.139 / 0.134 / 0.142 (**0.138**), 0 / 0 / 0% | **1.19 / 1.18** |
| X2 (V1-G1 s0 + s1, no stock policy) | 0.301 / 0.288 / 0.258 (0.282), 34.2 / 21.9 / 14.8% (23.6%) | 0.342 / 0.281 / 0.308 (0.310), 46.9 / 20.3 / 28.1% (31.8%) | 2.39 / 2.65 |

B1 at 0 / 40 ms: mjlab 0.133–0.139 / 0.151–0.158, falls ≤ 0.6% / ≤ 0.2%; MuJoCo 0.130–0.136 / 0.154–0.178, falls 0 / ≤ 1.6%. X2 at 40 ms: 32–46% falls (mjlab), 41–58% (MuJoCo).

- **A held-out foreign policy runs on K1 at 1.19× / 1.18× scratch with 0% falls, in both sims**, when one other policy from the same foreign recipe was in training. Without one (X2) it fails like B0 (2.4–2.7×, 24–32% falls).
- Passes the proposed bar (≤1.3×, <5% falls at 20 ms, both sims; not confirmed by Parth).
- B1 on K1 stays up at 40 ms although the stock source itself falls 16% at 40 ms on G1.
- Limitations: the held-out policy is a second seed of the same foreign recipe (same codebase, architecture, obs layout and training setup), so this shows coverage of a foreign recipe's seeds, not of an unrelated policy. The stock source gets the true lin vel (sim-only). MuJoCo baseline seed 0 only. Sim only. No too-good ablation run on this source (B1's ablation on held-out s2 stands).

## Phase 2 pre-checks (not a benchmark) — 2026-12-29

### Harness check on SONIC-K1's 10 sample clips (MuJoCo, macOS CPU)
- **Clips:** `third_party/sonic-k1/examples/k1/motions/*.npz` (sonic-k1 @c586416), converted with `convert_k1_npz_to_motion_lib.py` after renaming the npz key `joint_names` -> `robot_joint_names`. These are SONIC-K1's own recorded rollouts, so they are easy, feasible references for K1. Not Bones-SEED test clips.
- **Command (T1):** `python third_party/sonic-k1/gear_sonic/scripts/eval_k1_mujoco.py --checkpoint checkpoints/sonic-k1/sonic_k1_v1_actor.pt --onnx checkpoints/sonic-k1/onnx --motion-dir <samples motion_lib> --out <dir> --clips all --workers 4 --no-terminate`.
- **Command (T2, replay):** `PYTHONPATH=src python -m xembody.sonic.k1_mujoco_eval --policy t2:<variant> | replay -- <same flags>`.
- **Setup:** Python 3.11, torch 2.7.0, mujoco 3.3.7, onnxruntime; nominal (no noise, no latency, training torque limits); deterministic, so no seed. Code: uncommitted working tree on top of `cff7210`. Weights: SONIC-K1 HF Kyry10/sonic-k1 @2464d19a; G1 SONIC HF nvidia/GEAR-SONIC @6733128a.

| Policy on K1 | "sonic" rule success (0.25 m) | MPJPE-L (mm, successful clips) | "official" success |
|---|---|---|---|
| T1: SONIC-K1 v1.0 (ONNX) | 10/10 | 20.3 | 8/10 |
| T2: G1 SONIC release, joint map only | 10/10 | 33.9 | 7/10 |
| T2: G1 SONIC sonic_v1_1 | 9/10 | 31.4 | 7/10 |
| T2: G1 SONIC low_latency | 9/10 | 30.8 | 9/10 |
| Reference replay (PD to the next reference frame, no policy) | 0/10 | n/a | 0/10 |

- **Surprise, checked:** the G1 policy through the joint map alone keeps K1 up on these clips. Replaying the reference with PD falls on every clip, so the G1 policy's feedback does the balancing. These clips are easy (SONIC-K1's own feasible output); T2 on the 1,978 Bones-SEED test clips is the real number.
- Only 10 clips; no 0.18 m rule yet; no delay sweep.
- Note (later, 2026-12-30): these T2 rows used the stateful T2 (G1's own previous action in its history) and the deploy ONNX. The benchmark T2 is now `t2pt` (torch `sonic_release/last.pt`, last action rebuilt from the K1 action; equals T5f at init). See decisions 2026-12-29.

### Bones-SEED test set, MuJoCo (test sim) — T1 reproduction check, 2026-12-30
- **Data:** Bones-SEED @2f59b207 SOMA uniform BVH -> UMR @d1cdaeda (SONIC-K1 config, stride 2 = 60 fps) -> `convert_k1_npz_to_motion_lib.py`. Test = SONIC-K1's 1,985 test clips minus 7 mirror leaks = 1,978 (all retargeted, UMR status ok). QA (`motion_qa.py`): 1,970 pass; fails = 2 joint-speed glitches (85-92 rad/s), 6 float (standing on a 50 cm box, swimming). Train: 9,991, 9,879 pass QA (90 of the 112 fails are `come_down_50cm_box`); training keeps all 9,991, the list T1 trained on.
- **Command:** `POLICY=sonic_k1 TAG=t1 CKPT=/workspace/ckpt/sonic-k1/sonic_k1_v1_actor.pt MOTION=/workspace/data/k1_umr/motion_lib_test OUT=outputs/p2_eval NOISE=1 bash scripts/p2_eval_mujoco.sh` (wraps `eval_k1_mujoco.py --clips all --no-terminate`, 10 s clips). Session ses-0DMFRMS8M9WYDQ2RK1ZAEXPDJ9, /opt/isaac venv (mujoco 4.2.0). Deterministic policy; eval seeds are the script's per-clip defaults. Code: uncommitted working tree on top of `cff7210`. Run IDs: `outputs/p2_eval/t1_{nominal,rr20,rr40}` (copies in `experiments/p2_sync/p2_eval/`).
- **All 1,978 clips** (QA-filtered 1,970 numbers to follow with the 0.18 m rule):

| T1 (SONIC-K1 v1.0) | SONIC rule (0.25 m) | official-like | MPJPE-L, SONIC-rule successes (mm) | Published (1,985 clips) |
|---|---|---|---|---|
| Nominal | 97.4% | 91.4% | 17.9 | 97.4% / 91.5%, 17.1 |
| Booster caps + 20 ms, no obs noise | 97.0% | 90.1% | 17.7 | with noise: 97.1% / 90.6%, 17.6 |
| Booster caps + 40 ms, no obs noise | 96.1% | 88.5% | 18.3 | with noise: 96.6% / 89.1%, 18.2 |

| Booster caps + 20 ms + obs noise | 96.5% | 89.4% | 18.2 | 97.1% / 90.6%, 17.6 |
| Booster caps + 40 ms + obs noise | 95.8% | 87.6% | 18.9 | 96.6% / 89.1%, 18.2 |

- Nominal reproduces SONIC-K1's published v1.0 numbers (97.4% / 91.4% vs 97.4% / 91.5%). Under the like-for-like real-robot condition (with obs noise) ours is 0.6-0.8 points lower on the SONIC rule and 1.2-1.5 points lower on official-like, with MPJPE-L 0.6-0.7 mm higher. Likely causes, not checked: our retarget is a re-run of UMR (not their files), 1,978 vs 1,985 clips, mujoco 4.2.0 here vs their unknown version, obs-noise sampling. Close enough to trust the harness for comparisons that all run through it; not an exact reproduction. Run IDs also `t1_rr20n`, `t1_rr40n`. Commit of the code: `bd4d805` (local).

## Hardware, K1 on the floor, held up by hand: G1 velocity policies through the translator (2026-12-30)

First real-robot runs of Phase 1 policies. Deploy check, **not a benchmark**: one run per policy, K1 standing on the floor
with Parth holding it up by hand (correction, Parth: not a gantry), no ground-truth body velocity (turn rate is the K1 IMU gyro). Parth ran each live run
(per-run go-ahead = his ENTER in the app).

- Robot: Booster K1 (firmware 1.9.0.6), policy on the robot CPU at 50 Hz (loop 3–4 ms mean).
- Code: `deploy/velocity/` (kit `deploy/kits/velocity_kit`, built by `deploy/velocity/make_kit.sh`), on commit `bd4d805`
  plus the then-uncommitted deploy code (kit `COMMIT` file: `bd4d805+uncommitted-deploy`). Policy md5s below.
- Command: `./run_k1.sh --policy policies/<file> --tag <tag>` on the K1 (in `script` for a transcript).
  Schedule (`runtime.SCHEDULE`): stand 4 s, turn in place wz +1.0 rad/s 3 s, stand 3 s, wz −1.0 3 s, stand 3 s.
  Small commands (|v| ≤ 0.15 m/s, |wz| ≤ 0.3) make none of these policies step in the test sim, so turning was used.
- Logs: `experiments/hw_p1_20261230/hw/<run>/` (log.npz, meta.json, terminal logs); summary
  `experiments/hw_p1_20261230/summarize.py`; plots `scripts/compare_hw_runs.py` → `hw/compare_native_vs_*/`.
- Sim reference: same app on the MuJoCo test sim (`experiments/hw_p1_20261230_rehearse.sh`, `sim/`).

| Run | Policy on K1 (md5) | Turn + / − (cmd ±1.0, rad/s) | Max tilt | Peak torque / cap | Step rate | End |
|---|---|---|---|---|---|---|
| `20261230T080716Z_k1_hw_live1_k1native` | V1-K1 s2, native (a294c82a) | +0.92 / −0.87 | 8.2° | 1.01 (2% of ticks capped, last stand) | 2.0 Hz | finished |
| `20261230T081026Z_k1_hw_live2_g1s2_x2` | V1-G1 s2 via X2 s0, **held out** (cb522a32) | +0.88 / −0.86 | 10.9° (right turn) | 0.66 | 2.06 Hz | finished |
| `20261230T081206Z_k1_hw_live3_g1s0_x2` | V1-G1 s0 via X2 s0, trained on (2b33c839) | +0.84 / −0.88 | 3.2° | 0.59 | 2.06 Hz | finished |
| `20261230T081317Z_k1_hw_live4_g1s1_x2` | V1-G1 s1 via X2 s0, trained on (7d03d22e) | +0.87 / −0.84 | 3.5° | 0.61 | 2.0 Hz | finished |

Sim references (MuJoCo, same app): V1-K1 s2 on K1 turns ~1.07 rad/s at wz 1.0; V1-G1 s2 via X2 on K1 +1.08 / −0.30;
**V1-G1 s2 on its own G1 (sim) only 0.16 / −0.18** (it barely steps at wz 1.0).

Similarity to the K1's own policy (`compare_hw_runs.py`, correlation of which joints move how much, per segment):
turns 0.62–0.96, step rate equal (2.0 vs 2.0–2.33 Hz), torque use equal (mean 0.09 of cap). The held-out s2 policy's
right turn was less clean: hips twisted (left hip pitch +0.35 rad), tilt up to 11°.

Limitations: one trial each; held up by hand (Parth: the hand gave no help with balance or motion); no walking in these runs; turn rate from the gyro, not ground
truth; the G1 itself was not run (G1 SONIC and native G1 policies are Parth's earlier runs / sim only); the translated
policies turn on the real K1 although the same G1 policy hardly turns on its own simulated G1, so this shows the
adapter makes the K1 do what the command asks, not that it reproduces the G1 policy's own motion.

### Walking, same setup (K1 on the floor, held up by hand), 2026-12-30

Walking forward with the same 4 policies (one run each), then the stop. Deploy check, **not a benchmark**.

- Command: `./run_k1.sh --policy policies/<file> --tag <tag> --schedule walk` on the K1. Schedule `walk`
  (`runtime.SCHEDULES`): stand 3 s, vx 0.5 m/s G1 units (0.41 m/s on the K1 after the sqrt-leg-length scale) for 4 s,
  stand 3 s. Runs 1–4 damp at the end (old ending); runs 5–6 use `--end stand` (new default: the policy keeps balancing
  at zero command until ENTER = hand over to Booster's stand controller, or SPACE / remote = damp).
- Kit commit: `d38bf48+uncommitted-deploy` (runs 1–6). Uncommitted changes vs `d38bf48`: walk schedule, odometry log,
  Booster remote buttons damp, remote armed only after the first ENTER (from run 2b), `--end stand` (from run 5).
- Distance: K1 `/odom` (the robot's own estimate, not ground truth). One tape check (Parth, run 2b): about 2.3 m in
  total vs odom 2.4 m (walk 1.40 + stand 1.00).
- Logs: `experiments/hw_p1_20261230/hw_walk/<run>/`; per-segment summary `experiments/hw_p1_20261230/summarize.py`;
  similarity `scripts/compare_hw_runs.py` → `hw_walk/compare_*`.
- Sim reference (MuJoCo test sim, same app, no support): walk 1.38 / 0.96 / 1.34 / 1.28 m (native / s2 / s0 / s1), and
  every policy stops dead within 0.2 s of the zero command (`scripts/sim_stop_probe.py`, `nominal`).

| Run | Policy on K1 (md5) | Walk 4 s (odom) | Next 3 s (odom) | Max tilt walk / after | Torque at cap after | Joint-motion corr. vs native (walk) |
|---|---|---|---|---|---|---|
| `20261230T082825Z_k1_hw_walk1_k1native` | V1-K1 s2, native (a294c82a) | 1.81 m (0.45 m/s) | 0.76 m | 8.7° / 8.1° | 5% of ticks | — |
| `20261230T083104Z_k1_hw_walk2b_g1s2_x2` | V1-G1 s2 via X2, **held out** (cb522a32) | 1.40 m (0.35 m/s) | 1.00 m | 5.0° / 8.7° | 5% | 0.99 |
| `20261230T083236Z_k1_hw_walk3_g1s0_x2` | V1-G1 s0 via X2 (2b33c839) | 2.05 m (0.51 m/s) | **2.06 m, speeding up to 0.69 m/s** | 9.7° / 11.4° | **30%** | 0.99 |
| `20261230T083451Z_k1_hw_walk4_g1s1_x2` | V1-G1 s1 via X2 (7d03d22e) | 2.30 m (0.57 m/s) | 1.56 m (0.52 m/s) | 9.8° / 11.0° | 26% | 0.97 |
| `20261230T083844Z_k1_hw_walk5_k1native_stand` | V1-K1 s2, native, `--end stand` | 2.17 m (0.54 m/s) | 0.81 m, then 0.10 m in 3–10 s, still after 10 s | 9.9° / 9.8° | 4% | — |
| `20261230T084036Z_k1_hw_walk6_g1s0_x2_stand` | V1-G1 s0 via X2, `--end stand` | 1.42 m (0.36 m/s) | 1.16 m, then 2.23 m in 3–10 s, 2.01 m in 10–20 s, still after ~20 s | 5.3° / 10.6° | 27% (0–3 s) | 0.97 (vs run 5) |

All runs finished their schedule with no guard trip and no fall (runs 5 and 6 ended when Parth pressed the remote B
after 43 s / 52 s of standing). Not run: `walk2_g1s2_x2` (`20261230T082920Z`) ended before any command, see below.

What it shows:
- **Walking transfers.** All three G1 policies walked the real K1 through the adapter, including the held-out s2, with
  the same step rate (2.0–2.25 Hz) and the same joint pattern as the K1's own policy (correlation 0.97–0.99).
  The real K1 walked farther than the sim for every policy (e.g. native 1.81–2.17 m vs 1.38 m in sim).
- **Stopping does not transfer well.** After the zero command, the K1's own policy settles in ~3–6 s. The adapted G1
  policies keep walking: s0 kept going ~20 s and ~5.4 m (run 6), with the ankles at the torque cap 17–30% of the time.
  In the nominal test sim all of them stop dead, so this is a sim-to-real gap (cause being probed in sim, below).
- **Variance is large.** The same s0 policy walked 2.05 m (run 3) and 1.42 m (run 6).
- **Measured ankle torque exceeds the 20 Nm cap briefly** (up to 37.7 Nm, run 3; 30 Nm, run 1). The cap limits the 50 Hz
  target; the motor's faster PD loop can exceed it between ticks, likely at foot impact.

Safety note (run `20261230T082920Z_k1_hw_walk2_g1s2_x2`): the Booster remote damp was armed from launch, so a remote press
while Parth stood the robot up, before his first ENTER, made the app send a damping command and switch the K1 to DAMPING.
That broke "nothing is sent before the go-ahead". Fixed for run 2b on: remote buttons are ignored until the first ENTER.

Limitations: one trial per policy; held up by hand (Parth: the hand gave no help with balance or motion); distance from the robot's
own odometry (one tape check); no K1 → G1 direction (G1 not connected); the hand-over to Booster's stand controller
(`--end stand`, ENTER) has not been tried on the robot yet.

### Sim probe: what makes a policy keep walking after the stop command? (2026-12-30)

`scripts/sim_stop_probe.py` (MuJoCo test sim, K1, no support): stand 3 s, vx 0.5 G1 units 4 s, then 25 s at zero
command; one change at a time. Measures distance after the stop command and the time until the 1 s mean speed stays
under 0.05 m/s. Same 4 ONNX files as the K1 kit. Deterministic (1 run) except obs noise (3 seeds).
Command: `PYTHONPATH=src .venv/bin/python scripts/sim_stop_probe.py --out experiments/hw_p1_20261230/sim_stop_probe`
(round 2: `--conds obs_noise imu_pitch+3deg imu_pitch-3deg imu_pitch+6deg ankle_pitch_bias+0.05 ankle_pitch_bias-0.05
--out .../sim_stop_probe/round2`). Results: `experiments/hw_p1_20261230/sim_stop_probe/{run.log,results.json,round2*}`.
Code: commit `d38bf48` + uncommitted `scripts/sim_stop_probe.py`.

| Condition | After stop, all 4 policies | Stops within |
|---|---|---|
| nominal; delay 20 / 40 / 60 ms; foot friction ×0.5 / ×0.3; kp ×0.7 / ×1.3; no torque cap; training obs noise; IMU pitch bias +3 / −3 / +6°; ankle-pitch encoder bias ±0.05 rad | 0.01–0.09 m | 0.8 s |
| constant forward push 10 N on the trunk | native 11.7 m, s0 9.2 m, s1 15.3 m; s2 0.16 m | never (native too) |
| constant forward push 20 N | 6–26 m; native and s2 fall at ~12 s | never |

Result: **none of the tested sim changes reproduces the hardware pattern** (native stops, translated G1 policies keep
stepping). A constant forward push makes every policy keep walking, the K1's own included, so an external push does not
explain why the translated policies stop worse. Not yet tested: actuator dynamics (motor bandwidth, the firmware PD
exceeding the 20 Nm cap between ticks), mass / inertia mismatch, and repeat
hardware runs (one run per policy; s0 walked 2.05 m once and 1.42 m once). The first round's obs-noise row was invalid
(the probe put noise on masked slots); it was fixed and rerun in round 2.
Also seen: kp ×1.3 is the only change that lengthens the walk (native 1.42 → 1.63 m), in the direction of the hardware
(1.81–2.17 m), but it does not stop the policies from stopping.

### Walking repeats and the stop: all 16 walking runs (2026-12-30)

Same setup (K1 on the floor, held up by hand; Parth: the hand gave no help). After the 4 s walk runs, more runs in random
order (`experiments/hw_p1_20261230/hw_repeat/order.txt`): 4 with schedule `walk` (`rep01–04`), then 6 with the
shorter `walk_short` (stand 2 s, vx 0.5 G1 units 2 s, stand 2 s; Parth asked for shorter runs; `s01–06`). The
planned `s07–s12` were not run (they would repeat settled results). All with `--end stand`, except runs 1–4 of the
previous section (old ending: damp 3 s after the walk). Distances from the K1's own odometry only.
Stats: `experiments/hw_p1_20261230/hw_repeat/stopstats.py <run dirs>`; logs in `hw_walk/` and `hw_repeat/`.
Kit commits: `d38bf48+uncommitted-deploy` (first section), `b382559` (rep01–03), `b382559+uncommitted-deploy`
(rep04 on: end-reason fix after a hand-over; `walk_short` from s01; from s06, `--stand-max 5` and no hand-over while
moving). Those changes are in the commit that adds this section.

"Lean" = forward tilt from the IMU gravity vector, mean over the first 4 s after the zero command. "Speed" = mean
|odom vx| over the same 4 s.

| Policy on K1 | Run | Walk cmd | Walk distance | After the stop command | Lean | Speed (m/s) |
|---|---|---|---|---|---|---|
| K1 native | `20261230T082825Z_k1_hw_walk1_k1native` | 4 s | 1.81 m | 0.76 m in 3.0 s | +5.2° | 0.27 |
| K1 native | `20261230T083844Z_k1_hw_walk5_k1native_stand` | 4 s | 2.17 m | 0.97 m in 36.3 s | +5.1° | 0.25 |
| K1 native | `20261230T085519Z_k1_hw_rep02_k1native` | 4 s | 2.03 m | 0.58 m in 25.3 s | +3.9° | 0.17 |
| K1 native | `20261230T085721Z_k1_hw_rep03_k1native` | 4 s | 2.12 m | 0.99 m in 6.7 s | +6.0° | 0.26 |
| K1 native | `20261230T090230Z_k1_hw_s01_k1native` | 2 s | 0.85 m | 1.92 m in 12.0 s | +6.0° | 0.31 |
| K1 native | `20261230T091106Z_k1_hw_s04_k1native` | 2 s | 0.84 m | 1.48 m in 12.0 s | +5.4° | 0.27 |
| G1 s2 via X2, held out | `20261230T083104Z_k1_hw_walk2b_g1s2_x2` | 4 s | 1.40 m | 1.00 m in 3.0 s | +7.4° | 0.35 |
| G1 s2 via X2, held out | `20261230T085038Z_k1_hw_rep01_g1s2` | 4 s | 1.19 m | 0.92 m in 14.2 s | +6.2° | 0.22 |
| G1 s2 via X2, held out | `20261230T090514Z_k1_hw_s02_g1s2` | 2 s | 0.44 m | 0.43 m in 12.0 s | +4.9° | 0.15 |
| G1 s0 via X2 | `20261230T083236Z_k1_hw_walk3_g1s0_x2` | 4 s | 2.05 m | 2.06 m in 3.0 s | +9.2° | 0.68 |
| G1 s0 via X2 | `20261230T084036Z_k1_hw_walk6_g1s0_x2_stand` | 4 s | 1.42 m | 5.84 m in 44.7 s | +7.9° | 0.38 |
| G1 s0 via X2 | `20261230T085919Z_k1_hw_rep04_g1s0` | 4 s | 2.16 m | 6.94 m in 21.1 s | +9.2° | 0.67 |
| G1 s0 via X2 | `20261230T090721Z_k1_hw_s03_g1s0` | 2 s | 0.85 m | 2.98 m in 12.0 s | +9.1° | 0.70 |
| G1 s1 via X2 | `20261230T083451Z_k1_hw_walk4_g1s1_x2` | 4 s | 2.30 m | 1.56 m in 3.0 s | +9.2° | 0.56 |
| G1 s1 via X2 | `20261230T091207Z_k1_hw_s05_g1s1` | 2 s | 0.90 m | 6.26 m in 12.0 s, still moving | +9.8° | 0.57 |
| G1 s1 via X2 | `20261230T091458Z_k1_hw_s06_g1s1` | 2 s | 0.74 m | 2.98 m in 7.0 s | +10.0° | 0.57 |

Per policy, lean in the first 4 s after the stop: K1 native +3.9 to +6.0° (6 runs); G1 s2 +4.9 to +7.4° (3); G1 s0
+7.9 to +9.2° (4); G1 s1 +9.2 to +10.0° (3). Speed: native 0.17–0.31, s2 0.15–0.35, s0 0.38–0.70, s1 0.56–0.57 m/s.

What it shows:
- **Walking transfers on every run**: 10 of 10 translated runs walked, with no fall and no guard trip.
- **Stopping splits by policy, and it repeats.** The held-out G1 s2 stops like the K1's own policy (lean back to
  ~0–2° within 2–6 s). The two G1 policies the translator was trained with, s0 and s1, stay leaning ~9–10° forward
  after the zero command and keep stepping at 0.4–0.7 m/s in every run (7 of 7), for 3–20 s and 2–7 m, before they
  recover (or are damped). This is the policy chasing its own balance, not ignoring the command: the legs step to
  catch a forward lean that it does not take back.
- The sim does not show it: in the MuJoCo test sim all four stop within 0.4 s, and none of 16 sim changes reproduces
  the split (previous section).
- Odometry drift is unchecked except for one tape check (run 2b: 2.3 m tape vs 2.4 m odom).

Hand-over to Booster's stand controller (`--end stand`): tried on the robot 6 times (rep03 by ENTER; s01–s06 by the
timer), each time the K1 stood under Booster's controller afterwards. In s05 the 10 s timer handed over a robot still
walking at 0.46 m/s (not intended); from s06 the app damps instead of handing over if, over the last 1 s, |odom vx| >
0.1 m/s or the lean is over 5° (that branch has not fired on the robot yet).
