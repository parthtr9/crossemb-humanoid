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
- **Budget B = 30,000 PPO iterations for every from-scratch method (V1, V3, V4, V5).** This is mjlab's own stock G1 budget (`rl_cfg.py` max_iterations), so the baseline is not cut short by a number we chose. Smoke rate: 0.72–0.84 s/iter per robot at 4096 envs, 1.26–1.41 s/iter joint.
- **Long runs use Antioch sessions with `--idle-timeout never`, released by hand after the outputs are copied back.** A 30-minute idle timeout retired the first smoke session before its outputs were saved, and the V1-K1 and V3 smoke logs were lost. Detached tmux jobs may not count as session activity.
- **A run's code is verified by `src_sha256` in `run.json` against the local commit's hash (`experiments/<id>/launch.json`).** `.git` is not synced to the session, so `git_commit` is null remotely.
- **V4 per-robot path matches the V3 MLP's depth and width: encoder obs→512, shared trunk 512→256→128, decoder 128→31.** The plan said "encoder→256, trunk (256,128)". Matching V3's per-robot capacity keeps the comparison about sharing, not about network size. Routing uses the `robot_id` one-hot, which is known at deploy. The unrouted branch gets exactly zero gradient (tested). The std parameter and obs normalizer are shared.
- **V5 size randomization is one uniform scale s ∈ U(0.9, 1.1) per world on every non-root body's `body_pos`, and the world's default root height is scaled by s.** mjlab's `dr.body_pos` with shared_random draws separate samples per axis, which is not a uniform scale. Geoms and meshes are not resized; only the kinematic chain is.
- **V5 mass randomization uses `dr.pseudo_inertia` (mass and inertia scale together, e^(2α) ∈ (0.8, 1.2)) on bodies with mass > 0 only.** K1's two camera-frame bodies are massless, and pseudo-inertia makes them NaN.
- **V5 torque randomization is mjlab `dr.effort_limits` scale (0.8, 1.2) per actuator. The V5 actor's descriptor reads the sampled per-world mass, leg length and effort limits.** With no randomization it equals the constant descriptor (tested). V5 is evaluated on nominal bodies.
- **The test sim copies kp, kd, effort, armature, damping and frictionloss by joint name from the nominal training model, and computes explicit PD each physics step at the canonical timestep (G1 2 ms, K1 1 ms).** The canonical G1 file has no armature. Rotor inertia is an actuator property the policy was trained with, so leaving it out would test a different robot. The canonical files' geometry, contacts and solver options are kept.
- **Neither robot holds its pose under zero action in either sim (both fall after ~1 s).** The test-sim check is therefore short-horizon agreement with mjlab (root height within 3 cm after 0.4 s), not standing.
- **V6 (fine-tune from V1-G1) resets the obs normalizer on the 70 dims that were constant in G1 training (mask 31, descriptor 33, K1-only head pos/vel/action 6) to std 1, centred on K1. All other dims keep G1's statistics.** G1-only training leaves std = 0 there. rsl_rl normalizes by (x − μ)/(σ + 0.01), so K1's different mask and descriptor become inputs of 40–100 and the first rollout diverges to NaN. With ~3e9 G1 samples in the running count, K1 data could never correct it. This is the minimal change that lets the pretrained weights run. It does not touch V1, V3, V4 or V5.
- **V2 as specified (G1 checkpoint run unchanged on K1) hits the same normalizer blow-up.** That is part of why it fails (0.547 lin_err, i.e. no tracking). A diagnostic V2 with the same alignment as V6 is reported separately, labelled as such.
- 2026-12-23: Seeds 1–2 only for V1 (G1, K1), V4 and V6 (Parth approved). These are the gate pair (V1, best joint method) and the transfer question (V6 vs V1-K1). V3 and V5 stay single-seed and are reported as exploratory, not benchmark results (benchmark rule: 3 seeds minimum). About 50 GPU-h instead of about 100.
- 2026-12-23: V1 keeps the AGENTS actor inputs (no base_lin_vel), although stock mjlab G1 beats it by about 15% at 20 ms. The handicap is the same for every method. The ablation is deferred.
- 2026-12-23: Goal changed (Parth): the main goal is a reusable G1↔K1 policy translator. The SONIC adapt-vs-scratch question is now secondary. AGENTS.md is updated.
- 2026-12-23: Translator design (X1/X2/X1r): `a_tgt = g(π_src(f(o_tgt)), o_tgt)`, with π_src frozen, its normalizer included.
  - f pins every obs dim the source saw as constant (source normalizer std == 0: mask, descriptor, target-only slots) to the source's training mean, and adds a residual MLP (256, 256) elsewhere.
  - g = a_src + a residual MLP (256, 256) on [norm(o), a_src].
  - Both residuals are zero-initialized, so at init the translator is the joint map plus the descriptor spoof ("T0").
  - Why: the pinning removes V2's normalizer blow-up by construction, and the residual parameterization starts from the best non-learned translator.
- 2026-12-23: The plan named a `--source-robot` flag. It was dropped: the pinned values come from the source checkpoint's own normalizer, so no robot lookup is needed.
- 2026-12-23: Translator training: PPO on the target's Phase 1 task, the same rewards, DR, delay and eval, and 6k iterations (equal to V6). Action std starts at 0.3, because the source already gives a sensible mean and std 1.0 would swamp it. The critic is new.
- 2026-12-23: The reuse test uses held-out sources, meaning other seeds of the same V1 recipe plus intermediate checkpoints. This is a weak notion of "any policy" (same task and architecture); it is stated as a limitation.
- 2026-12-23: X1 and X2 are queued after GPU 3's seed chain, not inserted into it. Editing a running bash chain is unsafe. Total completion time is about the same.
- 2026-12-23: Add mjlab `nan_detection` termination to all velocity tasks and set the critic obs group to `nan_policy="sanitize"`. X1r (K1 policy on G1 at init: ~100% falls, 24-step episodes) overflowed njmax/contact buffers; physics NaN crashed PPO, and separately `critic/foot_contact_forces` went NaN with finite qpos. Both are inert when no NaN occurs, so earlier runs are unaffected; the actor stays unsanitized so actor NaN still surfaces. Approved by Parth (option 1). Relaunched as p1_x1rb_g1_s0 / p1_x1rbt0_g1_s0; p1_x1r_g1_s0 and p1_x1rt0_g1_s0 kept but invalid.
- 2026-12-23: X2 translator seeds 1 and 2 launched (p1_x2_k1_s1 on GPU 1, p1_x2_k1_s2 on GPU 3) with the same recipe and sources as p1_x2_k1_s0, to meet the 3-seed rule. They run with the NaN fix; p1_x2_k1_s0 ran without it (it saw no NaN, so the fix would have been inert).
- 2026-12-23: X1r option 2 (Parth): new translator option `--translator-gain scale`. It applies a fixed per-slot gain s_src/s_tgt to the source action, so the same radians move per unit of action. Target-only slots get gain 0, and the previous-action obs is divided by the gain. Run with action std 1.0 and 12k iterations (2x X1r). Why: the diagnostic showed K1 actions move G1 legs 3-9x too far (torque sat 0.52). Gain alone did not stop falls at init, so more exploration and budget are tried too. Default `none` is identical to the original translator (tested). Runs: p1_x1rg_g1_s0, T0 p1_x1rgt0_g1_s0.
- 2026-12-23: Released GPU sessions 1 (ses-5009…) and 3 (ses-4T7W…) after verifying every remote file is local. Files outside `p1_*` (chain scripts, done markers, p1smoke_v4_joint) were saved to experiments/_session_files/<session>/.
- 2026-12-23: Too-good check for trained translators: `scripts/diag_translator_ablate.py` evaluates with the source output zeroed or shuffled across envs. Why: X1rg on its training source (0.095) matched V1-G1 (0.097), and the adapters see target obs, so they could control the robot without the source.
- 2026-12-23: X2r (Parth): K1 → G1 translator trained with V1-K1 s0+s1, held-out s2, same recipe as X1rg (gain scale, std 1.0, 12k iterations, seed 0). Why: X2 beat X1 on held-out sources in the G1 → K1 direction. Run: p1_x2rg_g1_s0, GPU 2.
- 2026-12-24: X2r seeds 1 and 2 (Parth): same recipe as p1_x2rg_g1_s0, run back to back on GPU 2 (about 2.7 GPU-h each). Why: 3-seed minimum before the K1 → G1 translator result counts. Runs: p1_x2rg_g1_s1, p1_x2rg_g1_s2.
- 2026-12-26: Released GPU session 2 (ses-222W…) after verifying all 639 remote files are local (sizes match). 38 files outside run dirs or from smoke runs were saved to experiments/_session_files/ses-222W…/. No GPU sessions are live.
- 2026-12-26: Bring-your-own-policy (Parth): foreign source policies plug into the translator through a YAML interface spec (configs/policies/) and `policies/foreign.py` (slot obs -> native obs -> frozen native actor -> slot actions; reorder and signs by joint name through joint_map). Why: lets any velocity policy with a described obs/action layout be translated, not only ours. First spec: stock mjlab G1 (`mjlab_stock_g1.yaml`).
- 2026-12-26: Foreign sources that read the true base linear velocity (stock mjlab) get it as 3 extra trailing actor obs (/ speed_scale), sim-only, only in those translator runs (run.json `actor_lin_vel_sim_only`). Parth chose the sim-first option; hardware would need a velocity estimator. Translators trained without it pass those dims straight to the source (`adapter_obs_dim`).
- 2026-12-26: Finding, not changed: our mjlab eval keeps the startup PD-gain randomization (kp, kd x0.8-1.2, `pd_gains`); stock mjlab tasks have none. Stock G1 through ForeignSource on our env: 0.112 lin_err at 20 ms with it, 0.0891 without (native stock 0.0885; CPU, 256 envs, eval seed 10000). The earlier V1-G1 vs stock comparison (1.148x) therefore mixed eval protocols. All our methods share the same protocol, so internal comparisons stand. Reported to Parth; eval left unchanged.
