# Handoff: G1 ↔ K1 cross-embodiment translator (state as of 2026-12-28)

Written for an AI coding agent continuing this repo. Read `AGENTS.md` and `CLAUDE.md` first: they hold the hard
rules, which override anything here. `docs/results.md` has every reported number with command, commit and seed.
`docs/decisions.md` has every design choice with one line of reasoning. This file ties them together.

---

## 1. Goal and status

- **Main goal (Parth, 2026-12-23):** a reusable learned *translator* that runs a policy trained on one robot
  (Unitree G1, 29 DoF, or Booster K1, 22 DoF) on the other, including policies it was not trained with. Sim first.
- **Secondary question:** does adapting the pretrained G1 SONIC controller to K1 beat training K1 from scratch
  (Phase 2, not started).
- **Phase:** Phase 1 (velocity policies). Phase 0 gate passed and was signed off 2026-12-22.
- **Phase 1 gate (open, Parth's call):** "one shared checkpoint within 15% of V1 tracking error on both robots".
  V4 / V1 = 1.00 on G1 and 0.98 on K1 (3 seeds). Parth has not ruled yet, including whether V4 (shared trunk,
  per-robot encoder/decoder) counts as "one shared checkpoint".
- **Translator success bar (proposed by the agent, NOT confirmed by Parth):** a held-out source translated to
  the target has lin_err ≤ 1.3× the target's scratch policy (V1) and < 5% falls at 20 ms delay, in both sims.
- **Headline:** both directions work on held-out policies from our own recipe (1.05–1.22× scratch, ≤ 2% falls,
  3 seeds, both sims). A foreign policy (stock mjlab G1) works once it is among the translator's training
  sources (1.04×), but fails zero-shot (2.97×, 29% falls). B2: a held-out second seed of that foreign recipe
  runs through B1 at 1.19× / 1.18× (mjlab / MuJoCo), 0% falls. An unrelated foreign policy is still untested.
- **Nothing has touched hardware** in Phase 1. Only one passive G1 sensor read happened (Phase 0, Parth present).

## 2. Infrastructure

### Compute: Antioch (cloud GPUs)
- CLI: `.venv/bin/antioch` (run from repo root). Project manifest `antioch.yaml`, profile `sim`,
  1× RTX PRO 6000 Blackwell per session, image revision `rev-6e84e6e6…` (unchanged through Phase 1).
- Start: `.venv/bin/antioch session new --profile sim --idle-timeout never`. Always `never`: a timed-out session
  loses its outputs (happened once in Phase 0). Release by hand: `.venv/bin/antioch session release <ID>`.
- Run: `.venv/bin/antioch service exec --session <ID> -- bash -c '...'`. Each exec syncs local source to
  `/workspace/project` (excluding `experiments/**`, `MUJOCO_LOG.TXT`, and git-ignored files such as `outputs/`).
- Copy: `.venv/bin/antioch service cp --session <ID> <local> sim:/workspace/project/outputs/<path>` (and reverse).
  `cp` only reaches `/workspace/project`; `/tmp` is refused. Option order: `--session` before positional args.
- Long runs: launch in tmux on the session (`tmux new -d -s <name> "bash outputs/<chain>.sh"`), log to
  `outputs/<run_id>/train.log` with a trailing `EXIT=<code>` line.
- Remote helper `outputs/seeds_common.sh` (must be uploaded to every new session; copy kept in
  `experiments/_session_files/*/seeds_common.sh`): defines `train RUN_ID ROBOTS SEED ITERS [args]` and
  `ev RUN_ID ROBOTS [args]` (eval log `eval_${EVTAG:-mjlab}.log`).
- Remote sessions do not have our checkpoints: upload sources to `outputs/<run>/` (keep `run.json` next to each
  checkpoint; the translator gain reads the source's `run.json`).
- Local copy of outputs: `scripts/sync_outputs.sh --interval 1200 <session...>` (run with nohup) mirrors
  `outputs/` into `experiments/`. Before releasing a session, list every remote file with size and verify it
  exists locally (method: `experiments/byop_b1/remote_files.txt` + the check in section 8); save non-run files to
  `experiments/_session_files/<session>/`.
- Auth expires: "Not signed in" → Parth runs `uv run antioch auth login` (interactive; the agent cannot).
- **No session is live now.** All sessions, including B2's (ses-6YEF…, 656 files verified, extras in
  `experiments/_session_files/`), were released after verification.

### Local
- macOS, no GPU. `.venv` (uv). Tests: `.venv/bin/python -m pytest -q` (75 pass, CPU, ~15 s).
- CPU evals work (mjlab on CPU with 128–256 envs; MuJoCo CPU test sim with 64 episodes).
- Shell is zsh: `for x in $var` does not word-split. Put loops in `bash -c` or a bash script.
- Claude's scratchpad gets wiped between sessions; keep helper scripts under `experiments/<topic>/`.
- Translator `run.json` stores sources as relative paths (`outputs/p1_v1_..../model_29999.pt`,
  `configs/policies/<spec>.yaml:outputs/...`). To load a translator locally, run from a temp dir with symlinks
  `outputs -> <repo>/experiments` and `configs -> <repo>/configs`, `PYTHONPATH=<repo>/src:<repo>/scripts`.
  `scripts/render_translation.py --export` does this for you.

### Versions
`docs/versions.md`. mjlab 1.6.0, rsl-rl-lib 5.5.0, mujoco / mujoco-warp 3.11.0, torch 2.11.0 (image),
warp 1.15.0 (image) / 1.20.1 (local).

## 3. Conventions (read before touching code)

- **Slot space:** 31 slots = 20 shared + 9 G1-only (3 waist, 6 wrist) + 2 K1-only (head).
  `src/xembody/joint_map.py` is the only place that converts joint orders by name (`slot_index`, `mask`, ...).
  Joint obs: `slot = sign * (q - q_default)`. Actions: `q_target = q_default + scale * sign * a[slot]`.
  `scale = 0.25 * effort / kp` per joint (`envs/robots_mjlab.py: slot_action_scale`).
- **Actor obs (166 dims):** ang_vel 0:3, projected gravity 3:6, joint_pos 6:37, joint_vel 37:68, prev action
  68:99, command 99:102 (linear ÷ speed_scale = sqrt(leg/leg_G1)), joint_mask 102:133, body_descriptor 133:166.
  Optional +3 (166:169): true base linear velocity ÷ speed_scale, **sim-only**, added only for translators whose
  source needs it (`actor_lin_vel`). Critic sees extra privileged terms.
- **50 Hz policy**, 200 Hz physics, action delay DR 0–40 ms in training.
- **Eval protocol** (`evaluation/velocity_eval.py`, mjlab): 1024 envs, eval seed 10000 + train seed, 64 fixed
  commands (same unit draws for both robots, scaled), 2 s settle + 10 s hold, delays 0/20/40 ms, fall = any
  non-timeout termination. Metric `lin_err` = |v_xy − cmd_xy| ÷ speed_scale. **Note:** eval keeps the startup
  PD-gain randomization (kp, kd ×0.8–1.2, `pd_gains`); stock mjlab tasks don't have it (see section 7, F3).
- **Second sim** (`evaluation/mujoco_eval.py`, `scripts/eval_velocity_mujoco.py`): CPU MuJoCo on the canonical
  robot files (G1 unitree_ros `g1_29dof_rev_1_0.xml`, K1 booster_assets `K1_22dof.xml`), ONNX policy, nominal
  (no DR), 64 episodes, explicit PD. Eval seed is not recorded in its JSON.
- Benchmark rules (AGENTS): 3 seeds minimum, report every seed; never select checkpoints on test; train in one
  sim, test in another; report falls next to tracking error.

## 4. Code map

| Path | What |
|---|---|
| `configs/joint_map.yaml`, `src/xembody/joint_map.py` | 31-slot map, signs, offsets, masks, order conversion (Phase 0) |
| `src/xembody/envs/velocity.py` | Phase 1 velocity task (mjlab), `make_cfg(robot, play, body_dr, actor_lin_vel)`, NaN reset |
| `src/xembody/envs/slot_terms.py` | slot-space obs/action terms, `scaled_lin_vel` (sim-only) |
| `src/xembody/envs/robots_mjlab.py` | robot specs, action scale, `slot_action_scale`, `translator_gain(src, tgt)` |
| `src/xembody/envs/wrappers.py` | `MaskedVecEnv` (zeros masked slots; `source_id` one-hot for multi-source translators), `MultiRobotVecEnv` |
| `src/xembody/envs/body_dr.py` | V5 body randomization |
| `src/xembody/policies/masked_mlp.py` | V1/V3 masked MLP actor |
| `src/xembody/policies/encdec.py` | V4 per-robot encoder/decoder + shared trunk |
| `src/xembody/policies/translator.py` | `TranslatorModel` / `TranslatorNet`: frozen sources + obs/action residual adapters |
| `src/xembody/policies/foreign.py` | foreign ("bring your own") source wrapper + YAML spec loader |
| `configs/policies/mjlab_stock_g1.yaml` | interface spec for the stock mjlab G1 velocity policy |
| `src/xembody/training/train_velocity.py` | training entry point (all methods) |
| `scripts/eval_velocity.py` | mjlab eval (`--source-ckpt` swaps a translator's source; `--export-onnx`) |
| `scripts/eval_velocity_mujoco.py` | MuJoCo CPU test-sim eval from ONNX (detects 166 vs 169 inputs) |
| `scripts/eval_stock_velocity.py` | stock mjlab task checkpoint under our eval protocol |
| `scripts/render_translation.py` | export translated ONNX on CPU; side-by-side MuJoCo videos |
| `scripts/diag_translator_ablate.py` | too-good check: source output zeroed / shuffled |
| `scripts/diag_x1r_scale.py` | K1→G1 fixed-correction diagnostic |
| `scripts/sync_outputs.sh` | mirror remote `outputs/` to local `experiments/` |
| `scripts/render_poses.py`, `scripts/derive_joint_map.py` | Phase 0 renders and joint map derivation |
| `tests/` | 75 CPU tests (joint map, slot terms, masking, encdec, translator, foreign source, NaN reset, MuJoCo eval) |
| `experiments/<run_id>/` | local copies of runs; `run.json` + eval JSONs are in git, weights/logs/ONNX are not |
| `docs/media/` | 4 compressed videos + their metadata JSON |

## 5. The translator (method)

```
a_target = act_gain ⊙ π_src(f(o_target)) + g([norm(o_target), act_gain ⊙ π_src(f(o_target))])
```
- `π_src`: frozen source actor with its own obs normalizer; never gets gradient, normalizer never updated.
- `f` (obs adapter): dims the source saw as constant in training (normalizer std == 0: joint mask, body
  descriptor, target-only slots) are **pinned** to the source's training value; other dims get
  `o * in_gain + residual(norm(o))`. Residual MLP (256, 256, ELU), last layer zero-init.
- `g` (action adapter): residual MLP on [norm(o), a_src], zero-init. Produces target-only slots (e.g. K1 head).
- At init the translator = fixed joint map + mask/descriptor spoof ("T0").
- `--translator-gain scale`: fixed per-slot `act_gain = s_src / s_tgt` (same radians per unit action; 0 on
  target-only slots); prev-action obs divided by it (`in_gain`). Needed for K1→G1 (K1 actions move G1 legs 3–9×
  too far otherwise).
- Multiple sources: env i uses source i mod n (one-hot `source_id` obs group); eval uses one source at a time
  (`mlp.fixed = 0`) and `swap_sources` puts any compatible checkpoint in (zero-shot reuse).
- `adapter_obs_dim`: dims the adapters read. Trailing extra dims (lin vel) pass straight to sources, so a
  translator trained without lin vel can still feed a foreign source that needs it.
- Trainable: both residual adapters, action std, a new critic. PPO on the target's Phase 1 task.
- Foreign sources (`policies/foreign.py`): `--source-ckpt <spec.yaml>:<ckpt.pt>`. `ForeignNet` maps slot obs →
  native obs (term order from spec; joints reordered/signed by name via `joint_map.slot_index`, as a
  sign-permutation matrix so it is differentiable and ONNX-exportable) → native rsl-rl MLP + normalizer →
  native actions → slot actions (× `action_scale_ratio`). `default_pose_offset ≠ 0` raises NotImplementedError.
  Foreign sources pin nothing.

## 6. What was done, in order (Phase 1)

Run IDs are folders under `experiments/`. Training: 4096 envs, mjlab G1 PPO config unless noted.

1. **Baselines V1–V6, 3 seeds** (`p1_v1_g1_s*`, `p1_v1_k1_s*`, `p1_v4_joint_s*`, `p1_v6_k1_s*`; V3/V5 seed 0).
   V1 = separate per-robot MLPs (30k iterations). V2 = V1-G1 run on K1 through the joint map. V3 = one shared
   MLP. V4 = shared trunk + per-robot enc/dec. V5 = V3 + body randomization. V6 = V1-G1 fine-tuned on K1 (6k).
2. **Stock mjlab G1** baseline `p1_stock_g1_s0` (task `Mjlab-Velocity-Flat-Unitree-G1`, 30k, ~5.4 GPU-h).
3. **NaN fix** (`e4b31e1`): `nan_detection` termination + critic `nan_policy="sanitize"` (constraint-buffer
   overflow made `foot_contact_forces` NaN). Test `tests/test_nan_reset.py`.
4. **Translator X1/X2 (G1→K1)**, 6k iterations, std 0.3, no gain: `p1_x1_k1_s0` (source V1-G1 s0),
   `p1_x1t0_k1_s0` (untrained T0), `p1_x2_k1_s{0,1,2}` (sources V1-G1 s0 + s1; s2 held out).
5. **X1r (K1→G1)**: `p1_x1r_g1_s0` crashed on NaN (INVALID), `p1_x1rb_g1_s0` failed (100% falls).
   Diagnostic `scripts/diag_x1r_scale.py` → action-scale mismatch; fixed corrections alone do not stop falls.
6. **Gain init** (`1c293e2`) + std 1.0 + 12k: `p1_x1rg_g1_s0` works on its source; T0g `p1_x1rgt0_g1_s0`
   still 100% falls. Too-good check added (`diag_translator_ablate.py`).
7. **X2r (K1→G1, two sources)** `p1_x2rg_g1_s{0,1,2}`: sources V1-K1 s0 + s1, s2 held out, gain/std 1.0/12k.
8. **Video script** `scripts/render_translation.py` (`8208845`).
9. **Bring your own policy** (`842f458`): foreign source wrapper, stock G1 spec, lin vel obs, 9 new tests.
   Wrapper check, then **B0**: X2 translators zero-shot on stock G1 (CPU evals, `experiments/byop_b0/`).
10. **B1** `p1_b1_k1_s{0,1,2}` (G1→K1): sources V1-G1 s0 + stock G1, gain/std 1.0/12k, held out V1-G1 s1, s2,
    s0@10k, s0@20k. Chain `experiments/byop_b1/b1_chain.sh`, checks `checks.sh`, ablation `ablate.sh`.
11. Session sync exclude for `experiments/**` (`ba532b2`); run records + videos added to git (`25f6fd6`,
    `3d35427`).
12. **B2** (held-out foreign policy): stock mjlab G1 retrained at seed 1 (`p1_stock_g1_s1`, 5.45 GPU-h), then fed
    zero-shot to B1 and X2 (3 seeds each). Chain `experiments/byop_b2/b2_chain.sh`, MuJoCo `mujoco_b2.sh`.

## 7. Results (all 3 seeds unless noted; lin_err at 20 ms; full tables in `docs/results.md`)

### Phase 1 baselines (mjlab)
| Method | Mean lin_err | Falls |
|---|---|---|
| V1-G1 | 0.097 (0.102 / 0.091 / 0.099) | 0% |
| V1-K1 | 0.118 (0.118 / 0.120 / 0.115) | 0% |
| V2 (G1 policy on K1, joint map only) | 0.547 | ~98–100% |
| V4 on G1 / on K1 | 0.097 / 0.116 | 0% |
| V6 (6k fine-tune) vs V1-K1 @6k | 0.122 vs 0.118 | 0% |
MuJoCo baselines (seed 0 only): V1-G1 0.102, V1-K1 0.117.

### Translator, G1 → K1 (target K1; ÷ V1-K1 0.118 mjlab / 0.117 MuJoCo)
| Source fed in | X2 (V1 s0+s1, 6k, old recipe) mjlab / MuJoCo | B1 (V1 s0 + stock, 12k, gain) mjlab / MuJoCo |
|---|---|---|
| V1-G1 s0 (trained) | 0.130 / 0.132 | 0.118 / 0.116 |
| V1-G1 s1 | trained on | **0.139 / 0.140 (1.18× / 1.20×), held out** |
| V1-G1 s2 (held out) | 0.151 / 0.155 (1.28× / 1.33×) | **0.132 / 0.130 (1.12× / 1.11×)** |
| V1-G1 s0 @10k / @20k (held out) | 0.132 / 0.137 mjlab | 0.133 / 0.143 mjlab |
| stock mjlab G1 s0 (foreign) | **0.351 / 0.343 zero-shot, 28.6% / 32.8% falls** | 0.123 / 0.121 (trained on) |
| stock mjlab G1 s1 (foreign, held out) | 0.282 / 0.310 zero-shot, 23.6% / 31.8% falls | **0.141 / 0.138 (1.19× / 1.18×), 0% falls** |
X1 (one source) on held-out s1: 0.237, 6.8% falls. Untrained T0: ~0.53, 30–45% falls. B1 falls ≤ 0.6% at 20 ms,
≤ 2% at 0/40 ms.

### Translator, K1 → G1 (target G1; ÷ V1-G1 0.097 mjlab / 0.102 MuJoCo)
| Source fed in | X1rg (one source) mjlab | X2r (V1-K1 s0+s1) mjlab / MuJoCo |
|---|---|---|
| V1-K1 s0 (trained) | 0.095 | 0.097 / 0.097 |
| V1-K1 s1 | 0.147 (held out) | 0.099 / 0.096 (trained) |
| V1-K1 s2 (held out) | 0.403, 16.5% falls | **0.112 / 0.107 (1.15× / 1.05×), 0% falls** |
| V1-K1 s0 @10k / @20k (held out) | 0.142 / 0.140 | 0.109 / 0.115 mjlab |

### Too-good checks (source output zeroed / shuffled, held-out source, CPU mjlab 128 envs)
X1rg: 100% falls both. X2r: 94.5–100%. B1: zeroed 0.55 lin_err with ~50% falls (K1 can partly stand, cannot
walk), shuffled 100%. The source policy carries the control in every case.

### Findings worth knowing
- F1: Joint-name mapping alone fails in both directions (~100% falls).
- F2: One training source generalizes unevenly (one held-out seed fails); two sources fix it. A second,
  *different* source (B1: V1 + stock) generalized better on held-out V1 seeds than two V1 seeds (X2), but X2 used
  the older recipe (6k, std 0.3, no gain), so recipe and source diversity are confounded.
- F3: Our mjlab eval keeps PD-gain DR (×0.8–1.2). Stock G1 through the wrapper on our env: 0.112 with it,
  0.0891 without; natively 0.0885 (CPU, 256 envs). So the earlier "V1-G1 is 1.148× stock" mixed protocols.
  Internal comparisons are unaffected. Eval left unchanged; reported to Parth.
- F4: K1→G1 needs the per-slot gain init: K1 action scale is 0.11–0.36× G1 on the legs.
- F5: V6 (G1 pretraining then K1 fine-tune) shows no gain over K1 scratch at equal budget (seed-level noise).

## 8. Reproduce

```bash
# tests
.venv/bin/python -m pytest -q
# train a translator (on a GPU session; sources uploaded to outputs/ with their run.json)
python -m xembody.training.train_velocity --run-id p1_b1_k1_s0 --robots k1 --seed 0 --iters 12000 --device cuda:0 \
  --policy translator --source-ckpt outputs/p1_v1_g1_s0/model_29999.pt \
  --source-ckpt configs/policies/mjlab_stock_g1.yaml:outputs/p1_stock_g1_s0/model_29999.pt \
  --translator-gain scale --translator-init-std 1.0
# mjlab eval with a swapped-in source (zero-shot reuse) + composite ONNX export
python scripts/eval_velocity.py --run-dir outputs/<run> --robots k1 --source-ckpt <ckpt or spec.yaml:ckpt> \
  --export-onnx policy_src_<tag>.onnx --out eval_src_<tag>.json
# MuJoCo test sim
PYTHONPATH=src python scripts/eval_velocity_mujoco.py --run-dir experiments/<run> --robots k1 \
  --onnx policy_src_<tag>.onnx --out eval_mujoco_src_<tag>.json
# translate any compatible policy on CPU and make a video
PYTHONPATH=src python scripts/render_translation.py --export --translator-run experiments/p1_x2rg_g1_s0 \
  --source-ckpt <k1_policy.pt> --onnx-out out.onnx
PYTHONPATH=src python scripts/render_translation.py --panel "k1:<k1 onnx>:K1 source" --panel "g1:out.onnx:G1 translated" \
  --out experiments/videos/x.mp4
# too-good check (run from a temp dir with outputs/ and configs/ symlinks; see experiments/byop_b1/ablate.sh)
python scripts/diag_translator_ablate.py --run-dir outputs/<run> --robot k1 --source-ckpt outputs/p1_v1_g1_s2/model_29999.pt
```
Weights and ONNX are not in git. They live in `experiments/` on Parth's machine.

Session release check (before `session release`): list remote files with sizes
(`find . -type f -printf "%s %p\n"` in `outputs/`), compare to `experiments/` and
`experiments/_session_files/<session>/`, copy anything missing, verify sizes, then release.

## 9. What can and cannot be claimed

Can (sim, velocity task, 3 seeds, two simulators):
- A learned translator runs policies trained on one robot on the other at ~1.05–1.22× the target's scratch
  error with ≤ 2% falls, including held-out policies from our own recipe, in both directions.
- Translators trained on one source policy generalize unevenly; two sources fix it.
- A foreign policy works once it is among the training sources (stock G1 on K1: 1.04×, 0% falls).
- One foreign policy in training covers a held-out policy of the same foreign recipe (stock G1 seed 1 on K1:
  1.19× / 1.18×, 0% falls, B2). Without one, it fails (2.4–2.7×, 24–32% falls).
- The frozen source carries the control (ablation).

Cannot (yet):
- "Works on any policy": a foreign policy whose recipe is not represented in training fails (2.4–3.0×,
  24–33% falls). Held-out foreign policies tested so far share one recipe; an unrelated one is untested.
- "Unseen" here means other seeds/checkpoints of the V1 recipe; all share architecture and training setup.
- Hardware, whole-body motion (SONIC), K1→G1 with a foreign K1 policy: untested.
- The stock source uses true base linear velocity (sim-only); hardware would need an estimator.
- MuJoCo baselines are seed 0 only. The translator bar is a proposal.

## 10. Open decisions for Parth (ask, do not assume)
1. Phase 1 gate (V4 within 15%?) and whether V4 counts as "one shared checkpoint". Until then, Phase 2 is off.
2. Confirm or change the translator success bar.
3. Eval protocol: keep PD-gain DR in eval or not (F3). Changing it changes the fair-comparison rules → ask.
4. Deferred: base_lin_vel ablation for our policies; stock K1 baseline.

## 11. Suggested next steps
1. **Unrelated foreign policy** (done for same-recipe: B2 passed): a G1 policy from a different codebase or
   recipe (different architecture or obs layout), evaluated zero-shot through B1. Needs a new spec in
   `configs/policies/`.
2. **K1 → G1 with a foreign K1 policy** (booster_mjlab). Its default velocity task uses AMP (known trap: do not
   compare with non-AMP G1 policies); write a spec in `configs/policies/`, check its obs layout first.
3. **Un-confound F2**: X2 with the B1 recipe (gain, std 1.0, 12k), 3 seeds, ~2.7 GPU-h each.
4. Phase 2 (SONIC scale, T5/T6 = translator at SONIC scale) only after the Phase 1 gate and Parth's sign-off.

## 12. Traps hit (avoid repeating)
- Antioch source upload fails if `experiments/` is synced (now excluded in `antioch.yaml`).
- Watchers/sync die when the Claude session ends; restart them (nohup) and re-check.
- `service cp` positional/option order; `/tmp` targets refused.
- zsh word-splitting in for-loops.
- Translator sources need `run.json` beside the checkpoint on the remote (gain lookup), and relative
  `configs/` + `outputs/` paths locally.
- Pulling with "skip existing files" can keep a stale `run.json` copied mid-run by the sync (B1 s2); re-pull
  `run.json` after training.
- The MuJoCo eval does not record its seed; mjlab eval seed is 10000 + train seed.
- Never kill processes you did not start; never release a session before verifying its files.
