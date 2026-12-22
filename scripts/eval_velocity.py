"""Evaluate a Phase 1 checkpoint in mjlab on one or both robots, at 0/20/40 ms action delay.

  python scripts/eval_velocity.py --run-dir outputs/p1_v1_g1_s0 --robots g1,k1 --out eval_mjlab.json

Uses the final checkpoint in --run-dir (never a selected one). Eval seed 10_000 + training seed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def last_ckpt(run_dir: Path) -> Path:
    cks = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    assert cks, f"no checkpoints in {run_dir}"
    return cks[-1]


def load_policy(run_dir: Path, robot: str, device: str):
    """Rebuild the runner on a tiny env of `robot` and load the actor (slot space: any robot works)."""
    from mjlab.rl.runner import MjlabOnPolicyRunner

    from xembody.training.train_velocity import agent_cfg, build_env

    meta = json.loads((run_dir / "run.json").read_text())
    a = argparse.Namespace(**meta["args"])
    env = build_env([robot], 2, device, seed=0)
    runner = MjlabOnPolicyRunner(env, agent_cfg(a), None, device)
    ck = last_ckpt(run_dir)
    runner.load(str(ck), load_cfg={"actor": True}, map_location=device)
    policy = runner.get_inference_policy(device)
    env.close()
    return policy, ck, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--robots", default="g1,k1")
    ap.add_argument("--delays-ms", default="0,20,40")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="eval_mjlab.json")
    args = ap.parse_args()

    from xembody.evaluation.velocity_eval import evaluate

    run_dir = Path(args.run_dir)
    results = []
    for robot in args.robots.split(","):
        policy, ck, meta = load_policy(run_dir, robot, args.device)
        seed = 10_000 + int(meta["args"]["seed"])
        for d in (float(x) for x in args.delays_ms.split(",")):
            r = evaluate(robot, policy, args.num_envs, args.device, seed, d)
            r["checkpoint"] = ck.name
            print(json.dumps(r))
            results.append(r)
    out = {"run_dir": str(run_dir), "train_meta": meta, "eval_cmd": " ".join(__import__("sys").argv), "results": results}
    (run_dir / args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
