# G1 ↔ K1 cross-embodiment policy translator

A learned translator that runs a control policy trained on one humanoid on another: Unitree G1 (29 DoF,
33 kg) and Booster K1 (22 DoF, 20 kg), in both directions. That includes policies the translator was not
trained with. Results so far are in simulation, for velocity-command walking.

**Status:** Phase 1 (walking) is done and signed off. Phase 2 (whole-body motion tracking with SONIC) is
starting. Nothing in this repo has been run on hardware.

Overview page with results and videos: [`docs/overview/index.html`](docs/overview/index.html) (open it
locally). Every number with its command, commit and seed: [`docs/results.md`](docs/results.md).

## Results (Phase 1, simulation)

The table shows walking error of the translated policy ÷ the target robot's own scratch-trained policy
(lower is better). It is the mean of 3 seeds at 20 ms action delay. mjlab is the training simulator;
MuJoCo is the second test simulator.

| Policy fed to the translator | Seen in training? | mjlab | MuJoCo | Falls |
|---|---|---|---|---|
| G1 policy → K1, our recipe | no | 1.12–1.21× | 1.11–1.22× | ≤ 0.6% |
| K1 policy → G1, our recipe | no | 1.12–1.19× | 1.05× | 0% |
| Stock mjlab G1 policy (foreign codebase) → K1 | yes | 1.04× | 1.03× | 0% |
| Second stock mjlab G1 policy → K1 | no | 1.19× | 1.18× | 0% |
| Stock G1 → K1, no foreign policy in training | no | 2.4–3.0× | 2.6–2.9× | 24–33% |
| Joint-name mapping only, no translator | n/a | 4.6× | n/a | ~100% |

What this does **not** show yet:
- policies from an unrelated codebase (every held-out policy shares a recipe with one in training);
- hardware;
- motion beyond walking.

The stock policy reads the true body velocity, which only a simulator provides.

Videos (MuJoCo, one rollout each; source | translated | joint map only):
[G1 → K1](docs/media/g1s2_to_k1_x2s0.mp4) ·
[K1 → G1](docs/media/k1s2_to_g1_x2rs0.mp4) ·
[stock G1 → K1](docs/media/stock_g1_to_k1_b1s0.mp4)

## How it works

```
target obs ──► obs adapter ──► frozen source policy ──► × per-joint gain ──►(+)──► target joint targets
     └──────────────────────────────────────────────► action adapter ──────┘
```

- **Shared joint space.** Both robots live in one 31-slot joint space: 20 shared joints, 9 G1-only and
  2 K1-only. Missing joints are masked. Signs and offsets come from forward kinematics, not joint names
  (`configs/joint_map.yaml`, `src/xembody/joint_map.py`).
- **Frozen source policy.** It is never updated. Two small residual MLPs (zero-initialized) adapt its
  observations and actions. A fixed per-joint gain matches motor scales.
- **Training.** PPO on the target robot's task, with two or more source policies. Any compatible policy
  can then be swapped in without retraining.
- **Foreign policies.** Policies from other codebases plug in through a YAML spec that gives observation
  order, joint names and action scale (`configs/policies/`, `src/xembody/policies/foreign.py`).

## Repo layout

| Path | Contents |
|---|---|
| `src/xembody/` | joint map, mjlab envs, policies (masked MLP, encoder/decoder, translator, foreign wrapper), training, evaluation |
| `configs/` | joint map, robot and policy specs |
| `scripts/` | eval (mjlab, MuJoCo, stock), video rendering, diagnostics, output sync |
| `tests/` | 75 CPU unit tests |
| `experiments/<run_id>/` | run records (`run.json`, eval JSONs); weights and logs are not committed |
| `docs/` | `results.md`, `decisions.md`, `handoff.md` (full technical state), `versions.md`, `joint_table.md` |
| `deploy/` | robot interfaces and safety checks (not used yet) |
| `third_party/` | external repos, pinned in `docs/versions.md`, git-ignored |

## Setup

Python 3.12, [uv](https://docs.astral.sh/uv/).

```bash
uv sync                       # core: joint map, MuJoCo eval, tests
uv sync --group dev --group train   # + torch, mjlab, rsl-rl, onnxruntime
uv run pytest -q              # 75 tests, CPU
```

Training ran on cloud GPUs (one RTX PRO 6000 Blackwell per run) through Antioch (`antioch.yaml`). A
translator costs about 2.5–3 GPU-hours. Clone the external repos into `third_party/` at the commits in
`docs/versions.md`.

Train a translator, swap in an unseen policy, and test it in the second simulator:

```bash
python -m xembody.training.train_velocity --run-id p1_b1_k1_s0 --robots k1 --seed 0 --iters 12000 \
  --policy translator --source-ckpt outputs/p1_v1_g1_s0/model_29999.pt \
  --source-ckpt configs/policies/mjlab_stock_g1.yaml:outputs/p1_stock_g1_s0/model_29999.pt \
  --translator-gain scale --translator-init-std 1.0
python scripts/eval_velocity.py --run-dir outputs/p1_b1_k1_s0 --robots k1 \
  --source-ckpt outputs/p1_v1_g1_s2/model_29999.pt --export-onnx policy_src_s2.onnx --out eval_src_s2.json
PYTHONPATH=src python scripts/eval_velocity_mujoco.py --run-dir experiments/p1_b1_k1_s0 --robots k1 \
  --onnx policy_src_s2.onnx --out eval_mujoco_src_s2.json
```

## Built on

[mjlab](https://github.com/mujocolab/mjlab), [rsl_rl](https://github.com/leggedrobotics/rsl_rl),
[MuJoCo](https://github.com/google-deepmind/mujoco), robot models from
[booster_assets](https://github.com/BoosterRobotics/booster_assets) and
[unitree_ros](https://github.com/unitreerobotics/unitree_ros), and for Phase 2
[GR00T-WholeBodyControl (SONIC)](https://github.com/NVlabs/GR00T-WholeBodyControl) and
[sonic-k1](https://github.com/Kyk0/sonic-k1).

Third-party weights and data keep their own licenses: SONIC-K1 weights are CC BY-NC 4.0, SONIC weights use
the NVIDIA Open Model License, and BONES-SEED motion data needs its own access and is not redistributed
here. This repo has no license file yet.
