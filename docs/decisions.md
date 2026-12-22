# Decisions

One line of reasoning each. Newest last.

## 2026-12-21 (Phase 0)

- **Canonical G1 model: `unitree_mujoco/unitree_robots/g1/g1_29dof.xml`.** It is the model AGENTS.md names. SONIC trains on its own `main.urdf` and runs sim2sim on `g1_29dof_with_hand.xml`. Phase 2 must check that those agree with this file on joint axes and limits.
- **Canonical K1 model: `booster_assets/robots/K1/K1_22dof.xml` (serial ankles).** booster_deploy uses this file directly. SONIC-K1 trains on the byte-identical URDF. The parallel-ankle variant is used only by booster_mjlab's `-Parallel` tasks.
- **GMR's bundled K1 (`K1_serial.xml`) is not used.** It weighs 18.71 kg versus 19.67 kg and has different joint names and ranges (the AGENTS.md trap is confirmed).
- **Slot values use the G1 joint-angle convention; G1 maps as the identity.** SONIC's native space then is the shared space, and no G1 behaviour changes.
- **K1 signs and offsets come from FK, not from names.**
  - Matched pose: G1 at q=0; the K1 arm (roll, twist, elbow) is posed so its upper arm and forearm directions match G1 in the torso frame.
  - Residuals: forearm about 1e-6 deg; upper arm 4.9 deg. The upper-arm residual is link geometry: G1's elbow joint sits 16 mm forward of its twist axis, while the twist axes align to 1.9 deg. K1 shoulder pitch offset is therefore kept at 0.
  - Sign is the sign of the dot product of the two joint axes in world frame.
  - L/R offsets were symmetrised: they differed by less than 2e-3 rad, which is optimiser noise.
- **K1 elbow_pitch maps to G1 shoulder_yaw (upper-arm twist), and K1 elbow_yaw maps to G1 elbow.** FK confirms AGENTS.md: elbow_pitch sits at the top of the upper arm with its axis along the arm.
- **G1 SDK motor order = MuJoCo order.** The Unitree SDK `G1JointIndex` enum is code and beats the comment in GR00T `policy_parameters.hpp`, which says the SDK uses Isaac Lab order.
- **K1 SDK order = MuJoCo xml order.** Sources: booster_deploy `joint_names` and sonic_k1_deploy.
- **Reference-pose test compares segment directions and foot axes.** The shoulder→hand and hip→sole vectors depend on limb proportions as well as the map: in the squat, the legs differ by 18 deg even though all leg axes match exactly. They are reported but not bounded.
- **Phase 0 simulator smoke test uses MuJoCo-Warp 3.11.0 with torch 2.11.0 (CUDA 13) on Antioch's base image.** The pins follow booster_mjlab's uv.lock. Isaac Lab is not tested yet (see the open item).
- **Antioch provides one GPU per session, so "each GPU" means 3 parallel sessions.** It cannot pin physical GPU identity; the nvidia-smi UUID is recorded instead.

## Open

- **Isaac Lab version for Phase 2.** Antioch ships Isaac Sim 6.0.1 and Isaac Lab 3.0, but SONIC and SONIC-K1 document Isaac Sim 5.1 and Isaac Lab 2.3. Isaac Lab 3 changes conventions (e.g. quaternion order). Options are a custom Isaac Sim 5.1 image or porting SONIC. Decide before Phase 2.
- **booster_mjlab requires Python ≥3.13; the Antioch base image runs 3.12.** Phase 1 needs a separate venv in the image.

## 2026-12-21 (Phase 0 gate)

- **Parth approved the 5 Phase 0 renders** (`experiments/phase0_renders/`) and authorised stock-policy runs in simulation only.
- **G1 stock policy runs through the official SONIC stack on Antioch (Parth's choice, 2026-12-21).** The stack is the C++ g1_deploy plus run_sim_loop, with TensorRT 10.13 exactly as GR00T requires. Parth accepted the TensorRT license implications of storing the image in the org registry. Sim mode only (loopback DDS).
- **G1 sim2sim runs headless with scripted keys.** Antioch has no display. `headless_sim.py` wraps upstream `run_sim_loop` with on-screen rendering off, and tmux send-keys drives `g1_deploy`. Nothing in the control path is changed.
- **Added a "lower" band release mode alongside the documented instant release.** On instant release G1 falls before the policy settles. The lowered release shows that the clips themselves are tracked without a fall. Both are reported.
- **SONIC G1 weights are fetched at run time (pinned HF revision), not baked into the image.** This keeps weights out of the registry and the repo.
- **TensorRT is installed from NVIDIA's CUDA apt repo, pinned to `10.13.3.9-1+cuda12.9`, with `/opt/TensorRT` symlinks.** GR00T's CMake expects a tarball layout under `TensorRT_ROOT`, and the symlinks reproduce it.
- **Phase 0 gate passed; Parth signed off on 2026-12-22.** Tests pass (21/21), the renders were approved, and both stock policies run in sim. The G1 image was reproduced from the Dockerfile (g1run4). Phase 1 started.

## 2026-12-22 (Phase 1)

- **K1 trains with the booster_deploy torque limits (30/35/20/40/20/20, arm 14, head 6 Nm), not booster_mjlab's motor peaks (Parth's choice).** These are the limits the hardware stack enforces.
- **Phase 1 uses flat terrain only (Parth's choice).** This isolates the cross-embodiment question and costs the least compute.
- **The Phase 1 test simulator is CPU MuJoCo on the canonical Phase 0 models (Parth's choice).** It is cheap and also catches model mismatch. It is a weaker sim2sim test than one on a different physics engine.
- **Training runs in mjlab @b517e0c (1.6.0) with rsl-rl-lib 5.5.0, using plain PPO, no AMP and no symmetry augmentation.** This is the pin booster_mjlab uses. AMP would break comparability with the G1 policy (AGENTS trap).
- **One reward, command and randomization recipe for both robots: mjlab's base velocity recipe with G1's weights, with lengths scaled by leg length.** The fair-comparison rules require identical rewards. booster's K1 reward was tuned for AMP.
- **Velocity command ranges and pushes are scaled by sqrt(L/L_G1) = 0.829 for K1; angular rate is unscaled.** This follows AGENTS (Froude scaling).
- **Action delay of 0–40 ms on both robots.** AGENTS requires it for K1. G1 gets the same delay for parity in shared training.
- **G1 model = Unitree `g1_29dof_rev_1_0`. Our unit reports `mode_machine` 5 (passive rt/lowstate read by Parth, 2,084 messages, all 5).** mjlab's `g1.xml` and SONIC's `main.urdf` have this geometry and mass (33.3 kg without hands). The Phase 0 canonical `unitree_mujoco/g1_29dof.xml` is Unitree's deprecated mode-2 model (35.1 kg, torso 9.6 kg, waist 1 cm different). Joint axes and ranges are identical between the two, so the joint map is unaffected. The Phase 0 canonical model will be switched and its artifacts regenerated. AGENTS.md was updated (rule 8).
- **K1 model = official booster_assets `K1_22dof.xml` for both training and test (Parth's choice).** booster_mjlab's `k1.xml` has changed joint ranges and adds 65 g per hand. Sensors and sites are added in our wrapper, and booster_mjlab supplies only gains and armature.
- **Our G1 has no hands and nothing mounted (Parth, 2026-12-22).** The bare `g1_29dof_rev_1_0` mass model applies.
- **G1 trains on mjlab's `g1.xml` and is tested on the official unitree_ros `g1_29dof_rev_1_0.xml`.** Their kinematics and inertia are identical. mjlab's primitive collision shapes are what its G1 recipe is tuned for, and the official file's point-contact feet make the test sim a real contact-model change.
