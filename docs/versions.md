# Versions

Pinned after the Phase 0 GPU smoke test passed (2026-12-21).

## External repos (third_party/, git-ignored, shallow clones)

| Repo | Commit | Commit date |
|---|---|---|
| Kyk0/sonic-k1 | c5864160ed476b2d72be88a53c9be02b19fbed9c | 2026-11-11 |
| NVlabs/GR00T-WholeBodyControl | 1e1ec4f5f27e6c3e03048f693bd7c60cce04afda | 2026-11-02 |
| IntelligentRoboticsLab/booster_mjlab | 25b4bf952af4f80526d90053a142d6dd854761b3 | 2026-12-02 |
| BoosterRobotics/booster_assets | 12a97516f57469078707afb587a5f84c1cb110d1 | 2026-09-26 |
| BoosterRobotics/booster_deploy | 7bb1462e2ac742eba5c01659b815e2e99fbe617f | 2026-09-13 |
| unitreerobotics/unitree_mujoco | 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d | 2026-09-07 | (deprecated mode-2 G1 model; no longer canonical)
| unitreerobotics/unitree_ros | 743b282fe037feace1e4a4b7e3439fbbdb16c4b6 (sparse: robots/g1_description) | 2026-12-21 |
| YanjieZe/GMR | 25f56db79ac411258b377b6d4ccba0c8ff3372ac (sparse: assets limited to booster_k1 and unitree_g1) | 2026-10-23 |

The Antioch image clones booster_assets (`robots/K1`) and unitree_ros (`robots/g1_description`) at these same commits; see the `Dockerfile`. The canonical G1 is `g1_29dof_rev_1_0.xml` (our unit reports mode_machine 5).

## Training stack (Phase 1; local `train` dependency group and the `sim` image)

| Component | Version |
|---|---|
| mjlab | 1.6.0 @ b517e0c489139e7fcee95702cfb2b01931264985 (the booster_mjlab pin) |
| rsl-rl-lib | 5.5.0 |
| warp-lang | 1.15.0 in the image; 1.20.1 locally (macOS, CPU tests only) |

## GPU image (Antioch, `antioch-engine/base`)

| Component | Version |
|---|---|
| Python | 3.12 (system) |
| torch | 2.11.0+cu130 |
| warp-lang | 1.15.0 (CUDA Toolkit 12.9 runtime) |
| mujoco | 3.11.0 |
| mujoco-warp | 3.11.0 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB, sm_120 |
| Driver | 615.71.10 |
| Antioch revision | rev-0cef6ee7f1f546b0f14a8cc47f58ee7ce3902a07a407fe661768e6b9b3f36a01 |

## Local (macOS, CPU; joint map, tests, renders)

| Component | Version |
|---|---|
| Python | 3.12 |
| antioch-sim | 0.6.49 (CLI 0.5.466) |
| mujoco | 3.11.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| torch | 2.16.0 (CPU; tests only) |
| pytest | 9.2.0 |
| pyyaml | 6.0.5 |
| pillow | 13.0.0 |

The local torch (2.16.0) differs from the image (2.11.0). The joint-map code uses only basic tensor ops, but training must use the image version.

## G1 SONIC sim2sim image (`Dockerfile.sonic_g1`, Antioch service `sonic_g1`)

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 (antioch-engine/base) |
| GR00T-WholeBodyControl | 1e1ec4f5f27e6c3e03048f693bd7c60cce04afda |
| CUDA (build) | 12.9.86 (`cuda-minimal-build-12-9`) |
| TensorRT | 10.13.3.9-1+cuda12.9 (apt) |
| onnxruntime (C++) | 1.16.3 (upstream `install_deps.sh`) |
| .venv_sim Python | 3.11 |
| .venv_sim mujoco | 4.2.0 (upstream install script; not pinned) |
| SONIC weights | HF nvidia/GEAR-SONIC @6733128a3d8a523b1418b06bca3cdf61c8b0987f |
| SONIC-K1 weights | HF Kyry10/sonic-k1 @2464d19a531e9de2937477790552a415ff6c09bb |

Built from the Dockerfile as Antioch revision rev-3c34b1ce… (2026-12-22), verified by run g1run4. The first rebuild failed because Docker's `/bin/sh` is dash and `setup_env.sh` is bash-only; that step now runs under `bash -c`.
