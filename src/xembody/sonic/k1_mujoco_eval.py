"""K1 MuJoCo test-sim eval for Phase 2, wrapping sonic-k1's gear_sonic/scripts/eval_k1_mujoco.py unchanged.

The wrapped script owns the plant, reference clips (gear_sonic MotionLibRobot), PD loop, termination rules
and metrics. This wrapper only swaps the policy inside its Evaluator:
  --policy sonic_k1          the script's own actor (T1, from --checkpoint / --onnx), i.e. no change;
  --policy t2:<variant>      a G1 SONIC deploy model (release | sonic_v1_1 | low_latency) through the joint map
                             (ONNX, deploy feature layout);
  --policy t2pt:<g1 ckpt>    T2 for the benchmark: a G1 SONIC training checkpoint (torch) through the T5f code
                             with zero residuals, i.e. exactly T5f at init;
  --policy t5f:<t5f ckpt>@<g1 ckpt>   a trained T5f translator around the given G1 SONIC checkpoint (the one it was
                             trained with, or a held-out one).
t2pt and t5f read the script's own K1 observations, so --obs-noise applies to them as to T1.
Everything after the wrapper's own flags is passed to the script's argparse as is.

  PYTHONPATH=src python -m xembody.sonic.k1_mujoco_eval --policy t2:release -- \
      --checkpoint checkpoints/sonic-k1/sonic_k1_v1_actor.pt --motion-dir <k1 motion_lib> --out <dir> \
      --clips all --workers 16 --no-terminate
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SK = Path(os.environ.get("SONIC_K1_DIR", REPO / "third_party" / "sonic-k1"))


def load_sk_eval():
    for p in (str(SK), str(SK / "gear_sonic" / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("eval_k1_mujoco")


def make_evaluator(mod, actor_state, cfg_dict, opts):
    ev = mod.Evaluator(actor_state, cfg_dict, opts)
    pol = opts.get("xembody_policy", "sonic_k1")
    if pol == "sonic_k1":
        return ev
    if pol == "replay":                               # no policy: PD to the next reference frame (baseline)
        p = ev.plant
        base_observe = ev.observe
        st = {}

        def observe_r(clip, step, hist, last_action, noise=None):
            st["a"] = (clip["dof_pos"][min(step + 1, clip["T"] - 1)] - p.default_pos) / p.action_scale
            return np.zeros(1, np.float32), np.zeros(1, np.float32)

        ev.observe = observe_r
        ev.actor = lambda prop, tok: st["a"][None].astype(np.float32)
        return ev
    kind, variant = pol.split(":", 1)
    if kind in ("t2pt", "t5f"):
        import torch

        from xembody import joint_map as jm
        from xembody.sonic import g1_source as gs
        from xembody.sonic.translator import JointMaps, T5fInference, load_g1_sonic_state

        p = ev.plant
        t5f, src = (None, variant) if kind == "t2pt" else variant.split("@")
        maps = JointMaps(p.default_pos, p.action_scale, *jm.load().limits("k1", "isaaclab"), *gs.g1_joint_constants())
        torch.set_num_threads(1)
        ev.actor = T5fInference(maps, mod.extract_actor_state(src, "g1"), mod.UniversalTokenActor,
                                None if t5f is None else load_g1_sonic_state(t5f), num_future=ev.num_future)
        return ev
    if kind != "t2":
        raise ValueError(f"unknown policy {pol}")
    from xembody.sonic.g1_on_k1 import T2Policy

    p = ev.plant
    t2 = T2Policy(variant, p.il_joints, p.default_pos, p.action_scale)
    ctx = {}
    base_reset, gravity = ev.reset, np.array([0.0, 0.0, -1.0])

    def reset(clip, frame=0):
        base_reset(clip, frame)
        t2.reset(clip)

    def observe(clip, step, hist, last_action, noise=None):
        if noise is not None:
            raise NotImplementedError("obs noise is not wired for translated policies")
        s = ev.sim
        q = s.root_quat()
        ctx["args"] = (step, s.joint_pos(), s.joint_vel(), q, s.root_ang_vel_b(), mod.quat_apply_inv(q, gravity))
        return np.zeros(1, np.float32), np.zeros(1, np.float32)

    ev.reset, ev.observe = reset, observe
    ev.actor = lambda prop, tok: t2.step(*ctx["args"])[None]
    return ev


def _worker_init(actor_path, cfg_dict, opts):
    import torch

    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mod = load_sk_eval()
    mod._W["ev"] = make_evaluator(mod, torch.load(actor_path, weights_only=False), cfg_dict, opts)
    mod._W["opts"] = opts


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[: argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="sonic_k1")
    a = ap.parse_args(own)
    mod = load_sk_eval()
    mod._worker_init = _worker_init
    orig_dict = dict

    def opts_dict(*args, **kw):                      # inject our policy choice into the script's opts dict
        d = orig_dict(*args, **kw)
        if "max_steps" in d and "booster_effort_caps" in d:
            d["xembody_policy"] = a.policy
        return d

    mod.dict = opts_dict
    sys.argv = ["eval_k1_mujoco.py"] + rest
    mod.main()


if __name__ == "__main__":
    main()
