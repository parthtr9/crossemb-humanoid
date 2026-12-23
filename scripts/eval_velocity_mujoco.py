"""Evaluate a Phase 1 run in the test simulator (CPU MuJoCo, canonical robot files, ONNX policy).

Usage:
  python scripts/eval_velocity_mujoco.py --run-dir experiments/p1_v1_g1_s0 --robots g1
  python scripts/eval_velocity_mujoco.py --run-dir experiments/p1_v1_g1_s0 --robots k1   # V2 zero-shot
Writes <run-dir>/eval_mujoco.json (or --out). Uses policy.onnx, or policy_<robot>.onnx for V4.
Never used to select checkpoints: the ONNX file is exported once, from the last training iteration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--robots", default="g1,k1")
    ap.add_argument("--delays-ms", default="0,20,40")
    ap.add_argument("--out", default="eval_mujoco.json")
    ap.add_argument("--onnx", default=None, help="policy file in --run-dir (translator composites); default as above")
    args = ap.parse_args(argv)

    from xembody.evaluation import mujoco_eval as me
    from xembody.training.train_velocity import code_fingerprint

    run_dir = Path(args.run_dir)
    out = {"run_dir": str(run_dir), "eval_code": code_fingerprint(), "command": " ".join(
        ["python scripts/eval_velocity_mujoco.py", "--run-dir", args.run_dir, "--robots", args.robots,
         "--delays-ms", args.delays_ms]), "results": []}
    for robot in args.robots.split(","):
        onnx = run_dir / f"policy_{robot}.onnx"
        if not onnx.exists():
            onnx = run_dir / "policy.onnx"
        if args.onnx:
            onnx = run_dir / args.onnx
        policy = me.onnx_policy(str(onnx))
        tp = me.training_params(robot)
        for d in (float(x) for x in args.delays_ms.split(",")):
            t0 = time.time()
            r = me.evaluate(robot, policy, d, tp)
            r["policy"] = onnx.name
            r["wall_s"] = time.time() - t0
            print(json.dumps(r))
            out["results"].append(r)
    (run_dir / args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
