"""Phase 1 velocity training (V1, V3, V5, V6; V4 pending).

  python -m xembody.training.train_velocity --run-id p1_v1_g1_s0 --robots g1 --seed 0 --iters 50
  python -m xembody.training.train_velocity --run-id p1_v3_joint_s0 --robots g1,k1 --seed 0 --iters 50
  python -m xembody.training.train_velocity --run-id p1_v6_k1_s0 --robots k1 --init-ckpt <V1-G1 model.pt>

Every method uses the same slot-space env (xembody.envs.velocity), the same PPO settings (mjlab
G1 velocity rl_cfg, unchanged) and the masked actor. Multi-robot runs use `--num-envs` worlds per robot,
so each robot sees the same env steps per iteration as in V1.
Outputs go to --out-root/<run-id>/: run.json (args, versions, code fingerprint, timings), rsl_rl
checkpoints model_<it>.pt, tensorboard events, and policy.onnx at the end.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def code_fingerprint() -> dict:
    """git commit if any, plus a sha256 over tracked source files (the repo may have no commits yet)."""
    try:
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = None
    h = hashlib.sha256()
    for p in sorted([*REPO.glob("src/**/*.py"), *REPO.glob("configs/**/*.yaml")]):
        h.update(str(p.relative_to(REPO)).encode())
        h.update(p.read_bytes())
    return {"git_commit": commit, "src_sha256": h.hexdigest()}


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for p in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "torch"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    return out


POLICIES = {"mlp": "xembody.policies.masked_mlp:MaskedMLPModel",  # V1, V3, V5, V6
            "encdec": "xembody.policies.encdec:EncDecModel",  # V4
            "translator": "xembody.policies.translator:TranslatorModel"}  # X1, X2, X1r


def agent_cfg(args) -> dict:
    from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

    cfg = unitree_g1_ppo_runner_cfg()
    cfg.actor.class_name = POLICIES[getattr(args, "policy", "mlp")]  # runs before --policy existed: mlp
    cfg.seed = args.seed
    cfg.max_iterations = args.iters
    cfg.save_interval = args.save_interval
    cfg.experiment_name = args.run_id
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic",)}
    d = dataclasses.asdict(cfg)
    if getattr(args, "policy", "mlp") == "translator":
        from xembody.policies.foreign import ACTOR_DIM, LIN_VEL_DIM, needs_lin_vel

        d["actor"]["source_ckpts"] = list(args.source_ckpt)
        # Adapters read the actor obs the training sources need (166, +3 lin vel for e.g. stock mjlab sources).
        d["actor"]["adapter_obs_dim"] = ACTOR_DIM + (LIN_VEL_DIM if needs_lin_vel(args.source_ckpt) else 0)
        d["actor"]["distribution_cfg"]["init_std"] = args.translator_init_std
        if getattr(args, "translator_gain", "none") == "scale":  # runs before the flag existed: none
            d["actor"]["act_gain"] = rm_translator_gain(args)
    return d


def rm_translator_gain(args) -> list[float]:
    """Per-slot gain from the training sources' robot (read from each source run's run.json) to the target."""
    from xembody.envs import robots_mjlab as rm

    from xembody.policies.foreign import source_robot

    src = {source_robot(c) or json.loads((Path(c).parent / "run.json").read_text())["args"]["robots"]
           for c in args.source_ckpt}
    assert len(src) == 1 and "," not in next(iter(src)), f"translator gain needs one source robot, got {src}"
    return rm.translator_gain(next(iter(src)), args.robots)


def align_constant_normalizer_dims(runner, env) -> dict:
    """Transfer runs (V6): on obs dims the source run saw as constant (normalizer std == 0: joint mask,
    body descriptor, and the target's extra joints, e.g. K1 head pos/vel/action), reset the normalizer
    to its initial scale (std 1) centred on the target batch mean. Target-constant dims (mask,
    descriptor) then normalize to exactly 0, as during source training; target-only joints enter at
    their raw scale. All other dims keep the source statistics. Without this, (x - mean) / (0 + 0.01)
    turns K1's mask and descriptor into inputs of 40-100 and the rollout diverges to NaN."""
    import torch

    obs = env.get_observations()
    report = {}
    for name, model, group in (("actor", runner.alg.actor, "actor"), ("critic", runner.alg.critic, "critic")):
        nrm = getattr(model, "obs_normalizer", None)
        if nrm is None or not hasattr(nrm, "_std"):
            continue
        x = obs[group]
        const = nrm._std[0] == 0
        varying = const & (x.var(0) > 1e-10)
        with torch.no_grad():
            nrm._mean[0, const] = x[:, const].mean(0)
            nrm._std[0, const] = 1.0
            if hasattr(nrm, "_var"):
                nrm._var[0, const] = 1.0
        report[name] = {"source_constant": int(const.sum()), "varying_on_target": int(varying.sum())}
    return report


def export_onnx(runner, out: Path, robots: list[str], policy: str) -> None:
    """policy.onnx for the shared MLP; policy_<robot>.onnx per routed branch for encdec (V4);
    policy_src<i>.onnx per training source for the translator (composite: adapters + frozen source i)."""
    if policy == "translator":
        net = runner.alg.get_policy().mlp
        for i in range(len(net.sources)):
            net.fixed = i
            runner.export_policy_to_onnx(str(out), "policy.onnx" if len(net.sources) == 1 else f"policy_src{i}.onnx")
        net.fixed = None
        return
    if policy != "encdec":
        runner.export_policy_to_onnx(str(out), "policy.onnx")
        return
    from xembody.policies.encdec import ROBOTS

    mlp = runner.alg.get_policy().mlp
    for r in robots:
        mlp.fixed = ROBOTS.index(r)
        runner.export_policy_to_onnx(str(out), f"policy_{r}.onnx")
    mlp.fixed = None


def build_env(robots: list[str], num_envs: int, device: str, seed: int, body_dr: bool = False, n_sources: int = 0,
              actor_lin_vel: bool = False):
    from xembody.envs.velocity import make_env
    from xembody.envs.wrappers import MaskedVecEnv, MultiRobotVecEnv

    envs = [MaskedVecEnv(make_env(r, num_envs, device, seed + 1000 * i, body_dr=body_dr, actor_lin_vel=actor_lin_vel),
                         robot=r, n_sources=n_sources)
            for i, r in enumerate(robots)]
    return envs[0] if len(envs) == 1 else MultiRobotVecEnv(envs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--robots", required=True, help="g1 | k1 | g1,k1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--num-envs", type=int, default=4096, help="worlds per robot")
    ap.add_argument("--save-interval", type=int, default=500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--body-dr", action="store_true", help="V5: randomize body size, mass and torque limits")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="mlp")
    ap.add_argument("--init-ckpt", default=None, help="V6: start actor+critic from this checkpoint")
    ap.add_argument("--source-ckpt", action="append", default=[],
                    help="translator: frozen source policy checkpoint (repeat for several sources); a foreign "
                         "policy as <spec.yaml>:<ckpt> (configs/policies/)")
    ap.add_argument("--translator-init-std", type=float, default=0.3, help="translator: initial action std")
    ap.add_argument("--translator-gain", choices=("none", "scale"), default="none",
                    help="translator: fixed per-slot action gain s_src/s_tgt (target-only slots 0); see robots_mjlab")
    ap.add_argument("--out-root", default=str(REPO / "outputs"))
    args = ap.parse_args(argv)

    import torch
    from mjlab.rl.runner import MjlabOnPolicyRunner

    robots = args.robots.split(",")
    out = Path(args.out_root) / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args), "robots": robots, "code": code_fingerprint(), "versions": versions(),
            "host": platform.node(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    (out / "run.json").write_text(json.dumps(meta, indent=2))

    t0 = time.time()
    if args.policy == "translator":
        assert args.source_ckpt and len(robots) == 1, "translator: one target robot and >= 1 --source-ckpt"
        assert not args.init_ckpt, "translator trains new adapters; --init-ckpt is for V6"
    from xembody.policies.foreign import needs_lin_vel

    lin_vel = args.policy == "translator" and needs_lin_vel(args.source_ckpt)
    meta["actor_lin_vel_sim_only"] = lin_vel
    env = build_env(robots, args.num_envs, args.device, args.seed, body_dr=args.body_dr,
                    n_sources=len(args.source_ckpt) if args.policy == "translator" else 0, actor_lin_vel=lin_vel)
    t_env = time.time() - t0
    runner = MjlabOnPolicyRunner(env, agent_cfg(args), str(out), args.device)
    if args.init_ckpt:
        runner.load(args.init_ckpt, load_cfg={"actor": True, "critic": True}, map_location=args.device)
        runner.current_learning_iteration = 0
        meta["normalizer_aligned_dims"] = align_constant_normalizer_dims(runner, env)
        print("normalizer aligned dims:", meta["normalizer_aligned_dims"])
    t1 = time.time()
    runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True)
    t_train = time.time() - t1
    runner.save(str(out / f"model_{runner.current_learning_iteration}.pt"))
    export_onnx(runner, out, robots, args.policy)
    meta["timing"] = {"env_build_s": t_env, "train_s": t_train, "s_per_iter": t_train / max(args.iters, 1),
                      "env_steps": args.iters * env.num_envs * runner.cfg["num_steps_per_env"]}
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["timing"]))
    env.close()


if __name__ == "__main__":
    main()
