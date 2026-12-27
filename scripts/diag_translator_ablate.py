"""Too-good check for a trained translator: how much does the frozen source policy actually contribute?

The adapters see the target robot's observations, so in principle the action adapter could learn to control the
target by itself and ignore the source. This evaluates the trained translator with the source output replaced:

  base     translator as trained (source output a_src used)
  zero     a_src = 0 (the adapter residual still runs, on [obs, 0])
  shuffle  a_src taken from a random other env in the batch: in-distribution magnitude, but uninformative

If zero/shuffle still track well, the adapter is doing the control and the "translation" claim does not hold.
No training. CPU, small env count; numbers are indicative (noisier than the 1024-env GPU evals).

  PYTHONPATH=src python scripts/diag_translator_ablate.py --run-dir outputs/p1_x1rg_g1_s0 --robot g1 --num-envs 128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="trained translator run")
    ap.add_argument("--robot", required=True, help="target robot of the translator")
    ap.add_argument("--source-ckpt", default=None, help="optional source swap (as in eval_velocity.py)")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--delay-ms", type=float, default=20.0)
    ap.add_argument("--variants", default="base,zero,shuffle")
    ap.add_argument("--out", default="diag_translator_ablate.json")
    args = ap.parse_args()

    from eval_velocity import load_policy

    from xembody.evaluation.velocity_eval import evaluate
    from xembody.policies import translator as tr

    mode = {"v": "base"}
    orig_one = tr.TranslatorNet._one

    def patched_one(self, i, x, z):
        if mode["v"] == "base":
            return orig_one(self, i, x, z)
        pm = self.pin_mask[i]  # mirrors TranslatorNet._one
        xa = x[:, : self.obs_dim]
        src_in = pm * self.pin_val[i] + (1 - pm) * (xa * self.in_gain + self.obs_res(z))
        if x.shape[-1] > self.obs_dim:
            src_in = torch.cat([src_in, x[:, self.obs_dim :]], dim=-1)
        s = self.sources[i]
        a = self.act_gain * s.mlp(s.obs_normalizer(src_in[:, : s.in_dim]))
        if mode["v"] == "zero":
            a = torch.zeros_like(a)
        elif mode["v"] == "shuffle":
            a = a[torch.randperm(a.shape[0], device=a.device)]
        return a + self.act_res(torch.cat([z, a], dim=-1))

    tr.TranslatorNet._one = patched_one

    run_dir = Path(args.run_dir)
    policy, ck, meta = load_policy(run_dir, args.robot, "cpu", source_ckpt=args.source_ckpt)
    seed = 10_000 + int(meta["args"]["seed"])
    results = []
    for v in args.variants.split(","):
        mode["v"] = v
        torch.manual_seed(seed)
        r = evaluate(args.robot, policy, args.num_envs, "cpu", seed, args.delay_ms,
                     actor_lin_vel=meta.get("actor_lin_vel", False))
        r.update(variant=v, checkpoint=ck.name)
        print(json.dumps(r), flush=True)
        results.append(r)
    out = dict(run_dir=str(run_dir), eval_cmd=" ".join(sys.argv), results=results,
               source_ckpt=meta.get("eval_source_ckpt"), eval_seed=seed)
    (run_dir / args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
