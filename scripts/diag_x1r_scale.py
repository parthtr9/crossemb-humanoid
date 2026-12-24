"""Diagnostic for the failed K1 -> G1 translator (X1r): why does a K1 policy collapse on G1?

Prints, per shared slot, each robot's action scale (rad per unit action) and default angle in the slot frame,
then evaluates the untrained translator (T0r, a K1 source policy on G1) under fixed, non-learned corrections:

  base    T0r as trained/evaluated (all 31 slot outputs used, as the translator does)
  zero    G1-only slots (waist, wrists) held at default: the source never trained those outputs (masked on K1)
  gain    zero + per-slot gain s_K1/s_G1 so a unit of K1 action moves the G1 joint by the same radians
  abs     zero + absolute-angle matching on shared slots: the K1 policy sees joint angles relative to the K1
          default and its targets are converted to the same absolute slot angle on G1

No training. CPU, small env count; numbers are indicative (noisier than the 1024-env GPU evals).

  PYTHONPATH=src python scripts/diag_x1r_scale.py --run-dir outputs/p1_x1rbt0_g1_s0 --num-envs 64
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

JPOS, JVEL, PREV = slice(6, 37), slice(37, 68), slice(68, 99)  # actor obs layout (166 dims, slot space)


def slot_frame(robot: str):
    """(scale, default, mask) per slot in the slot frame: slot angle = default + scale * action."""
    from xembody.joint_map import NUM_SLOTS
    from xembody.joint_map import load
    from xembody.training.train_velocity import build_env

    env = build_env([robot], 2, "cpu", seed=0)
    try:
        t = env.unwrapped.action_manager.get_term("joint_pos")
        names = list(t._target_names)
        scale = t._scale if t._scale.dim() == 1 else t._scale[0]
        dflt = t._offset if t._offset.dim() == 1 else t._offset[0]
        slot, sign, off = load().slot_index(robot, names)
        s = torch.ones(NUM_SLOTS)
        d = torch.zeros(NUM_SLOTS)
        jn = [""] * NUM_SLOTS
        for j, n in enumerate(names):
            s[slot[j]] = float(scale[j])
            d[slot[j]] = float(sign[j]) * (float(dflt[j]) - float(off[j]))
            jn[slot[j]] = n
        mask = torch.as_tensor(load().mask(robot), dtype=torch.bool)
        return s, d, mask, jn
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="T0r run (translator, target g1)")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--delay-ms", type=float, default=20.0)
    ap.add_argument("--variants", default="base,zero,gain,abs")
    ap.add_argument("--out", default="diag_x1r_scale.json")
    args = ap.parse_args()

    from eval_velocity import load_policy

    from xembody.evaluation.velocity_eval import evaluate
    from xembody.joint_map import load

    sg, dg, mg, ng = slot_frame("g1")
    sk, dk, mk, nk = slot_frame("k1")
    shared = mg & mk
    g1_only = mg & ~mk
    names = load().slots

    print(f"{'slot':28s} {'G1 joint':28s} {'K1 joint':28s} {'s_G1':>6s} {'s_K1':>6s} {'K1/G1':>6s} {'d_G1':>7s} {'d_K1':>7s}")
    table = []
    for i in range(len(names)):
        if not shared[i]:
            continue
        row = dict(slot=names[i], g1=ng[i], k1=nk[i], s_g1=float(sg[i]), s_k1=float(sk[i]), ratio=float(sk[i] / sg[i]),
                   d_g1=float(dg[i]), d_k1=float(dk[i]))
        table.append(row)
        print(f"{names[i]:28s} {ng[i]:28s} {nk[i]:28s} {sg[i]:6.3f} {sk[i]:6.3f} {sk[i] / sg[i]:6.2f} {dg[i]:7.3f} {dk[i]:7.3f}")
    print("G1-only slots held at default in 'zero':", [names[i] for i in range(len(names)) if g1_only[i]])

    run_dir = Path(args.run_dir)
    policy, ck, meta = load_policy(run_dir, "g1", "cpu")
    seed = 10_000 + int(meta["args"]["seed"])
    sh = shared.float()

    def wrapped(variant: str):
        def pi(obs):
            if variant == "base":
                return policy(obs)
            o = obs.clone()
            a_prev_g1 = o["actor"][:, PREV].clone()
            if variant == "abs":
                o["actor"][:, JPOS] = sh * (o["actor"][:, JPOS] + dg - dk) + (1 - sh) * o["actor"][:, JPOS]
                o["actor"][:, PREV] = sh * ((dg + sg * a_prev_g1 - dk) / sk) + (1 - sh) * a_prev_g1
            elif variant == "gain":
                o["actor"][:, PREV] = sh * (a_prev_g1 * sg / sk) + (1 - sh) * a_prev_g1
            a = policy(o)
            if variant == "abs":
                a = sh * ((dk + sk * a - dg) / sg) + (1 - sh) * a
            elif variant == "gain":
                a = sh * (a * sk / sg) + (1 - sh) * a
            return a * (~g1_only).float()  # zero, gain, abs: G1-only slots at default

        return pi

    results = []
    for v in args.variants.split(","):
        r = evaluate("g1", wrapped(v), args.num_envs, "cpu", seed, args.delay_ms)
        r.update(variant=v, checkpoint=ck.name)
        print(json.dumps(r))
        results.append(r)
    out = dict(run_dir=str(run_dir), eval_cmd=" ".join(sys.argv), table=table, results=results,
               source_ckpt=meta.get("eval_source_ckpt"))
    (run_dir / args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
