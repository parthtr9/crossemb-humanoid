"""Score a stock mjlab velocity task checkpoint with the Phase 1 protocol (baseline sanity check).

Same held-out commands, settle/hold windows, fixed delays, fall rule and metrics as
scripts/eval_velocity.py; only the task (its own observations, actions, model and DR) differs.
The stock G1 task trains wz in (-0.5, 0.5) and vx with a curriculum; our command set uses wz up to 1.0,
so its yaw error is not comparable. Linear error is the sanity check.

Usage (on the session):
  PYTHONPATH=src python scripts/eval_stock_velocity.py --task Mjlab-Velocity-Flat-Unitree-G1 --robot g1 \
      --checkpoint outputs/p1_stock_g1_s0/logs/rsl_rl/g1_velocity/<date>/model_29999.pt --out outputs/p1_stock_g1_s0/eval_mjlab.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--robot", required=True, choices=["g1", "k1"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--delays-ms", default="0,20,40")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    from xembody.evaluation.velocity_eval import apply_eval_overrides, evaluate
    from xembody.training.train_velocity import code_fingerprint

    agent_cfg = load_rl_cfg(args.task)
    wrap = lambda e: RslRlVecEnvWrapper(e, clip_actions=agent_cfg.clip_actions)  # noqa: E731

    small = load_env_cfg(args.task, play=True)
    small.scene.num_envs = 2
    env = wrap(ManagerBasedRlEnv(cfg=small, device=args.device))
    runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(env, dataclasses.asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    env.close()

    out = {"task": args.task, "checkpoint": args.checkpoint, "eval_code": code_fingerprint(),
           "eval_cmd": "scripts/eval_stock_velocity.py " + " ".join(argv or __import__("sys").argv[1:]), "results": []}
    for d in (float(x) for x in args.delays_ms.split(",")):
        cfg = apply_eval_overrides(load_env_cfg(args.task, play=True), int(round(d / 5.0)))
        r = evaluate(args.robot, policy, args.num_envs, args.device, args.seed, d, cfg=cfg, wrap=wrap)
        r["checkpoint"] = Path(args.checkpoint).name
        print(json.dumps(r))
        out["results"].append(r)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
