"""Evaluate a Phase 1 checkpoint in mjlab on one or both robots, at 0/20/40 ms action delay.

  python scripts/eval_velocity.py --run-dir outputs/p1_v1_g1_s0 --robots g1,k1 --out eval_mjlab.json

Uses the final checkpoint in --run-dir by default; --checkpoint picks a fixed-budget point (learning curves, equal-budget comparisons), never a best-on-eval one. Eval seed 10_000 + training seed.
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


def load_policy(run_dir: Path, robot: str, device: str, align_normalizer: bool = False, checkpoint: str | None = None,
                source_ckpt: str | None = None, export_onnx: Path | None = None):
    """Rebuild the runner on a tiny env of `robot` and load the actor (slot space: any robot works)."""
    from mjlab.rl.runner import MjlabOnPolicyRunner

    from xembody.training.train_velocity import agent_cfg, build_env

    from xembody.policies.foreign import needs_lin_vel

    meta = json.loads((run_dir / "run.json").read_text())
    a = argparse.Namespace(**meta["args"])
    # Actor obs gets the (sim-only) lin vel dims if a training or swapped-in source policy needs them.
    srcs = list(getattr(a, "source_ckpt", []) or []) + ([source_ckpt] if source_ckpt else [])
    meta["actor_lin_vel"] = getattr(a, "policy", "mlp") == "translator" and needs_lin_vel(srcs)
    env = build_env([robot], 2, device, seed=0, actor_lin_vel=meta["actor_lin_vel"])
    runner = MjlabOnPolicyRunner(env, agent_cfg(a), None, device)
    ck = run_dir / checkpoint if checkpoint else last_ckpt(run_dir)
    runner.load(str(ck), load_cfg={"actor": True}, map_location=device)
    if getattr(a, "policy", "mlp") == "translator":
        # Translator: evaluate with one source at a time (fixed index 0). --source-ckpt swaps in a source the
        # adapters were not trained with (zero-shot reuse); every source slot gets it.
        actor = runner.alg.actor
        if source_ckpt:
            obs = env.get_observations()
            actor.swap_sources([source_ckpt] * len(actor.mlp.sources), obs, runner.cfg["obs_groups"], "actor",
                               env.num_actions)
        actor.mlp.fixed = 0
        meta["eval_source_ckpt"] = source_ckpt or a.source_ckpt[0]
        if export_onnx is not None:
            runner.export_policy_to_onnx(str(export_onnx.parent), export_onnx.name)
    if align_normalizer:  # diagnostic only (V2-aligned): same normalizer fix V6 uses before fine-tuning
        from xembody.training.train_velocity import align_constant_normalizer_dims

        print("normalizer aligned dims:", align_constant_normalizer_dims(runner, env))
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
    ap.add_argument("--checkpoint", default=None,
                    help="fixed-budget point, e.g. model_6000.pt (learning curves / equal budget); default: last")
    ap.add_argument("--source-ckpt", default=None,
                    help="translator: run with this source policy instead of its training source (zero-shot reuse); "
                         "a foreign policy as <spec.yaml>:<ckpt>")
    ap.add_argument("--export-onnx", default=None,
                    help="translator: also write the composite (adapters + source) ONNX to <run-dir>/<this name>")
    ap.add_argument("--align-normalizer", action="store_true",
                    help="diagnostic: reset source-constant normalizer dims on the eval robot (as V6 does)")
    args = ap.parse_args()

    from xembody.evaluation.velocity_eval import evaluate

    run_dir = Path(args.run_dir)
    results = []
    for robot in args.robots.split(","):
        policy, ck, meta = load_policy(run_dir, robot, args.device, args.align_normalizer, args.checkpoint,
                                       args.source_ckpt, run_dir / args.export_onnx if args.export_onnx else None)
        seed = 10_000 + int(meta["args"]["seed"])
        for d in (float(x) for x in args.delays_ms.split(",")):
            r = evaluate(robot, policy, args.num_envs, args.device, seed, d, actor_lin_vel=meta["actor_lin_vel"])
            r["checkpoint"] = ck.name
            print(json.dumps(r))
            results.append(r)
    out = {"run_dir": str(run_dir), "train_meta": meta, "eval_cmd": " ".join(__import__("sys").argv), "results": results}
    (run_dir / args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
