# G1 to K1 Cross-Embodiment Control

## Goal
Transfer whole-body control from a Unitree G1 (29 DoF) to a Booster K1 (22 DoF).

Main goal (Parth, 2026-12-23): a reusable learned translator that runs a
policy trained on one robot (G1 or K1) on the other, including policies it
was not trained with. Sim accuracy is the first target.

Secondary question: does adapting the pretrained G1 SONIC controller to K1
beat training K1 from scratch, per GPU-hour and at convergence?

A negative result is valid. Never tune a baseline down to make transfer win.

Out of scope for now: manipulation, VLAs, world models, GNNs, transformers.
The K1 has no wrists or actuated fingers.

## Current phase
Phase 2 (Phase 1 gate passed, Parth signed off 2026-12-28: V4 counts as one shared checkpoint, 1.00x V1 on G1 and 0.98x on K1). Phase 0 signed off 2026-12-22. Update this line when a gate passes and Parth approves.

## Hard rules
1. Never send commands to a physical robot without Parth's explicit approval
   for that specific run. This includes stand, damping and mode changes.
2. Ask before any run over 4 GPU-hours.
3. Do not start the next phase until its gate passes and Parth signs off.
4. Never report a number without the run ID, commit, seed and eval command.
5. Say when something is untested, failed or guessed. Do not hide failures.
6. Do not delete checkpoints, logs or datasets without asking.
7. Do not commit weights, motion data, secrets or W&B keys.
8. Repos and official robot models beat this file. If they disagree, stop,
   report the difference and update this file.

## Hardware
- 3x RTX PRO 6000 Blackwell, 96 GB each
- Run one experiment per GPU with CUDA_VISIBLE_DEVICES. No multi-GPU by default.
- Isaac Gym does not run on Blackwell. Do not install it.
- Use Isaac Sim 5.1+ with a matching Isaac Lab, or mjlab.
- Pin all versions in docs/versions.md once the smoke test passes.

## External repos (clone into third_party/, pin commits)
| Repo | Use |
|---|---|
| Kyk0/sonic-k1 | SONIC fork with K1. Main K1 baseline |
| NVlabs/GR00T-WholeBodyControl | SONIC code and G1 checkpoints |
| IntelligentRoboticsLab/booster_mjlab | K1 velocity and tracking tasks |
| BoosterRobotics/booster_assets | Official K1 model |
| BoosterRobotics/booster_deploy | K1 deploy config and limits |
| unitreerobotics/unitree_mujoco | G1 model (g1_29dof.xml) |
| YanjieZe/GMR | Retargeting, supports G1 and K1 |

Do not edit third_party/ in place. Wrap it, or keep patches in patches/.

Papers: TRACE 2610.17999, Any2Any 2605.23733, SONIC-K1 2610.39327,
XRetarget 2612.23821, X-WBC 2609.15213, XHugWBC 2602.05791, H-Zero 2512.00971

No released code was found for TRACE, Any2Any or XHugWBC. Check again before
reimplementing.

## Licenses
- SONIC-K1 code is Apache-2.0. Its weights are CC BY-NC 4.0 (non-commercial).
- SONIC weights use the NVIDIA Open Model License.
- BONES-SEED needs its own access. Do not redistribute raw or retargeted data.
- BONES-SEED use here is as an Academic User (Parth, 2026-12-29): non-commercial only. Credit Bones Studio on any
  published result, page or video made with it (exact text in docs/decisions.md). Ask before releasing weights.
- UMR (retargeting) is MIT.

## Robot facts
Computed from official models. Re-verify in Task 1.

| | G1 | K1 |
|---|---|---|
| Mass | 33.3 kg (rev_1_0, no hands) | 19.7 kg |
| Hip to ankle | 0.636 m | 0.437 m |
| Legs / arms / waist / head DoF | 12 / 14 / 3 / 0 | 12 / 8 / 0 / 2 |

Torque limits (Nm). G1 values are the unitree_ros `g1_29dof_rev_1_0.xml` model limits
(its URDF lists ankle 35; the MJCF and mjlab use 50). K1 values are Booster's
lower deployment limits.

| Joint | G1 | K1 |
|---|---|---|
| Hip pitch / roll / yaw | 88 / 139 / 88 | 30 / 35 / 20 |
| Knee | 139 | 40 |
| Ankle pitch / roll | 50 / 50 | 20 / 20 |
| Arms | 25 (wrist pitch and yaw 5) | 14 |
| Head | none | 6 |

Our G1 reports `mode_machine` 5 = `g1_29dof_rev_1_0` (read over rt/lowstate on 2026-12-22).
It is the model SONIC trains on and the one mjlab ships. unitree_mujoco's `g1_29dof.xml`
is Unitree's deprecated mode-2 model (35.1 kg, different torso and waist); do not train on it.
Some EDU units have 23 joints.
A 29 has wrist pitch and yaw, plus waist roll and pitch.

## Joint map
31 slots = 20 shared + 9 G1-only (3 waist, 6 wrist) + 2 K1-only (head).

Legs map 1:1 by role. G1 hip roll and yaw axes are tilted about 10 degrees.

K1's zero pose has the arms straight out sideways. DO NOT map arms by name:

| K1 joint | G1 joint |
|---|---|
| shoulder_pitch | shoulder_pitch |
| shoulder_roll | shoulder_roll, about 90 degree offset |
| elbow_pitch | shoulder_yaw |
| elbow_yaw | elbow |

- Derive signs and offsets from forward kinematics. Never guess them.
- Fixed joint-by-joint mapping is approximate where axes differ. Report error.
- Missing joints are masked in observations, actions, rewards and losses.
- Joint order differs between MuJoCo, Isaac Lab and the SDKs. Convert by name
  in one module only: src/xembody/joint_map.py.

## Policy conventions
- 50 Hz policy. Output is normalized joint offsets from the default pose.
- Actor inputs: angular velocity, projected gravity, joint positions and
  velocities, previous action, command, joint mask, body descriptor.
- Actor never sees sim-only state. The critic may.
- Body descriptor: mass, leg length, torque limits, normalized.
- Scale velocity commands by sqrt(leg length). K1 speed is about 0.83x G1.
- K1 training uses the torque limits above and 0 to 40 ms action delay.

## Phases

### Phase 0: Setup and joint map
1. Smoke test the simulator on each GPU.
2. Load both models. Print joint order, axes, ranges, limits and mass.
3. Write configs/joint_map.yaml with map and unmap functions.
4. Write the unit tests below.
5. Render both robots side by side in 5 matched poses.

Gate: tests pass, Parth approves the renders, and each robot's stock policy
runs in simulation. Hardware checks happen only with Parth present.

### Phase 1: Velocity policies
| ID | Method |
|---|---|
| V1 | Separate G1 and K1 policies |
| V2 | G1 policy mapped directly to K1 |
| V3 | One shared MLP |
| V4 | Shared trunk, per-robot encoder and decoder |
| V5 | V3 plus randomized body size, mass and torque |
| V6 | G1 policy fine-tuned on K1 |
| X1 | Translator (obs + action adapters around a frozen source policy), trained with one source, tested zero-shot on held-out sources |
| X2 | X1 trained with two sources |
| X1r | X1 in the K1 to G1 direction |

Phase 2's T5 and T6 are the translator at SONIC scale.

Gate: one shared checkpoint is within 15% of V1 tracking error on both robots
in simulation. Then Parth decides on hardware.

### Phase 2: Whole-body transfer
| ID | Method |
|---|---|
| T1 | Released SONIC-K1 v1.0 |
| T2 | G1 SONIC with joint mapping only |
| T3 | K1 from scratch, at equal budget and at full budget |
| T4 | Alignment plus full fine-tuning |
| T5 | Alignment plus LoRA (Any2Any style) |
| T5f | Frozen translator: obs + action adapters around frozen G1 SONIC (Phase 1 X method at SONIC scale). Run first, before T5 (Parth, 2026-12-28) |
| T6 | TRACE style: T5 plus joint dynamics matching, encoder distillation,
       and easy-then-hard motions |
| T7 | Joint G1 and K1 training with per-robot encoders and decoders |

Run T2 and T5 first with one seed. Report before launching the rest.

Gate: T5 or T6 vs equal-budget T3 across 3 seeds, reported either way.

### Phase 3: Hardware
Compare T1, best transfer and best scratch. 10 motions x 5 trials per method,
random order, gantry first. Log falls, joint error, torque saturation, leg
vibration above 4 Hz and latency.

## Benchmark rules
- 3 seeds minimum. Report mean, spread and every seed.
- Same held-out clips, rewards, randomization and simulation steps.
- Split by original motion. Mirrored copies stay in the same split.
- Report success at 0.25 m (SONIC rule) and 0.18 m (scaled to K1 height).
- Report tracking error next to success rate. Errors on survivors mislead.
- Plot success against GPU-hours and against environment steps.
- State G1 pretraining cost separately from adaptation cost.
- Train in one simulator and test in a second one.
- Never select checkpoints on the test set.

## Compute estimates
- T4 to T6: roughly 9 GPU-hours per seed
- T3 full budget: about 115 GPU-hours per seed (50k iterations at 8.3 s)
- T7: about 150 GPU-hours per seed, least certain

## Known traps
- The released SONIC-K1 .pt is actor-only. Fine-tuning restarts the critic.
- SONIC-K1 raised initial action std from 0.05 to 0.5 for scratch training.
- Its first version fell to 76.7% success at 40 ms delay. Always test delay.
- booster_mjlab's default velocity task uses AMP. Do not compare it with a
  G1 policy trained without AMP.
- GMR's bundled K1 model may differ from the current booster_assets model.

## Repo layout
```
configs/        robots, joint_map.yaml, experiments
src/xembody/    joint_map, envs, policies, training, evaluation
deploy/         robot interfaces and safety checks
tests/
scripts/
experiments/    one folder per run: config, commit, notes
docs/           versions.md, results.md, decisions.md
third_party/    pinned, git-ignored
patches/
```

## Required tests
- Round trip on shared joints
- Masked slots stay zero and get no gradient
- Left/right symmetry
- Moving each joint by +0.1 rad moves the limb the same way on both robots
- Hand and foot directions match in the 5 reference poses
- Joint order conversion between MuJoCo, Isaac Lab and SDK
- Mapped targets stay inside joint limits

## Definition of done
Tests pass, the exact command is recorded, results are in docs/results.md,
and limitations are stated.