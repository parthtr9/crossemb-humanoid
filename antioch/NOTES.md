# Antioch working notes

CLI 0.5.466, org HIM Robotics. Commands run from the repo root, on a Mac with no GPU.

## Setup
`antioch` is not on PATH. It lives in the project venv, so prefix commands with `uv run`.

```bash
uv init --bare --python ">=3.12,<3.13" .
uv python pin 3.12
uv add --compile-bytecode "antioch-sim>=0.5.0"   # no [isaac-sim] extra
uv run antioch auth whoami
uv run antioch init --engine base                # no Isaac: FROM antioch-engine/base
```

## Image
- Non-Isaac scenarios work: `antioch-engine/base` plus `@antioch.scenario(config=None)`. No Isaac image needed.
- `uv` is available in the base image.
- Runtime deps are pinned in `Dockerfile`, not `pyproject.toml`, because torch cu130 has no Mac build. The local venv only holds the CLI, so `src/scenarios.py` must import torch, warp and mjlab inside functions for `scenario collect` to work.
- Pins match both reference repos' `uv.lock`: torch 2.14.1+cu130, warp-lang 1.18.0, mujoco 3.16.0, mujoco-warp 3.16.0, mjlab @ 8bb2bc9.
- Antioch's `outputs/` sync exclusion applies, so write run files there and attach them with `run.add_artifact`.

## Interactive
```bash
uv run antioch session new --idle-timeout 30m
uv run antioch service exec --timeout 10m --no-tty -- python src/bringup.py
uv run antioch session release
```
Session start took about 35 s once the image existed. The first Warp run compiles kernels (29 s for the bring-up loop); the cache is in `/root/.cache/warp` and is lost on release, so each new session pays this again.

## Long runs
```bash
uv run antioch scenario collect
uv run antioch scenario run dummy_long_run --timeout 30m --detach
uv run antioch scenario show RUN_ID            # add --json for all results
uv run antioch scenario download RUN_ID -o DIR
```
- The default scenario limit is 15 min, so every long run must pass `--timeout`.
- Queue to start took about 45 s. The managed session released 5 min after the run ended.
- Mode verified: scenario with `--detach` ran 3h 02m (P1) with periodic `run.add_artifact` checkpoints. Longer runs are untested.
- `--timeout` rejects compound durations: `3h30m` fails, `210m` works.
- Smoke-test a new training scenario first: `uv run antioch scenario run train_base --set max_hours=0.12 --timeout 40m` (about 8 min). Its return check fails by design at that length.
- P1 command: `uv run antioch scenario run train_base --timeout 210m --detach`. Run `2c052c3645d44483a998fab9de4d44cf`, outputs in `runs/2026-11-01_p1_lafan1/`.
- P1 accepted on the second attempt: `uv run antioch scenario run train_base --set reset_noise=false --timeout 210m --detach`. Run `5cd03b02b13a4d9b814e09b86a958b94`, outputs in `runs/2026-11-01_p1_lafan1_no_reset_noise/`. See DEVIATIONS.md D1.
- Account limit: 3 parallel sessions.

## Base repo in the image (P0)
- `/opt/base` = CuboiLeo/SuperMimic-Reproduced at `ba61053`, installed editable. Data in `data/npz/lafan1`, checkpoint in `checkpoints/`.
- Image needs `libegl1` (mjlab selects EGL at import) and `g++` plus `python3.12-dev` (`torch.compile` builds Triton's driver at runtime).
- `torch.compile` costs minutes per fresh session, so count it in wall-clock comparisons.
- Sessions can land in different regions (us-central, uk seen).

```bash
uv run antioch service exec --timeout 30m --no-tty -- bash -c 'cd /opt/base; python -m pytest tests -q'
uv run antioch service exec --timeout 14m --no-tty -- bash -c 'cd /opt/base; python scripts/eval_benchmark.py --ckpt checkpoints/e8_boneseed_ckpt_0100000.pt --npz-dir data/npz/lafan1 --num-envs 40 --out /tmp/e8_lafan.json'
```

P0 accepted (2026-11-01). Base tests: 24 passed. Oracle on 2000 random BONES-SEED clips: return 0.9311 vs reference 0.9310, failures 4 vs 5 (`runs/2026-11-01_p0_oracle/result.json`). e8 checkpoint on LAFAN1, for information only since the reference reports no number for this pairing: mean norm return 0.6191, step-weighted 0.5985, 18/40 failed. Session-hours: about 0.69.

BONES-SEED (`g1.tar.gz`, revision `2f59b20`) is session-only, because the license rules out an org-visible asset. It is not in the image, so a phase that needs it repeats these steps, about 7 min on a new session after the user logs in:
```bash
uv run antioch session new --idle-timeout 2h
uv run antioch service shell                   # user runs `hf auth login` here; never pass the token any other way
uv run antioch service exec --timeout 60m --no-tty -- bash -c 'mkdir -p /opt/base/data/raw/bones_seed /opt/base/reference; cd /opt/base/data/raw; hf download bones-studio/seed g1.tar.gz --repo-type dataset --revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66 --local-dir .; tar -xzf g1.tar.gz -C bones_seed; cd /opt/base; python -c "import urllib.request as u; u.urlretrieve(\"https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/download/e8-boneseed-100k/e8_boneseed_benchmark_full.json.gz\", \"reference/e8_full.json.gz\")"; python scripts/data/csv_to_npz_batch.py --input-dir data/raw/bones_seed/g1/csv --output-dir data/npz/bones_seed --input-fps 120 --workers 44'
uv run antioch service exec --timeout 40m --no-tty -- python src/p0_oracle.py
```

## P-1 evidence (2026-10-31)
- Session `ses-5V7S4PFV2787GBBKZCQA8EDXCC`: NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 580.178.04, 97887 MiB. `torch.cuda.get_device_capability() == (12, 0)`.
- G1 with 4096 worlds stepped 200 x 5 ms substeps on `cuda:0`: finite state, contacts present. The model has no actuators (`nu=0`) and falls passively, so 138k env-steps/s is not a throughput benchmark.
- Scenario run `b44874028e234fe5909a9c42bf253a82`: passed, 20m 01s, 20 results. After session `ses-5KFAGBQ1WE981Q549AJZJP14FP` released, results were readable and `fake_checkpoint.json` downloaded.
- Session-hours: about 0.47 (0.03 interactive, 0.44 managed).

## Large files
- `session new` failed twice with `Upload of source pack ... failed: Server disconnected without sending a response.` while a 215 MB checkpoint sat in the synced tree, and worked once it was moved out. Keep checkpoints out of the project tree; `*.pt` and `outputs/` are in `.gitignore`.
- A session can fetch a saved run's files itself: `antioch service exec -- antioch scenario download RUN_ID -o /tmp/p1 --artifact ckpt_latest.pt`.
