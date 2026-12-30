"""Export the per-robot constants the hardware velocity deploy needs (deploy/velocity/params_<robot>.json).

Everything comes from the training model and the joint map, by joint name, exactly as the MuJoCo test sim
(`evaluation/mujoco_eval.TestSim`) builds them, then reordered to the robot SDK's motor order.

    PYTHONPATH=src python scripts/export_deploy_params.py            # both robots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def export(robot: str) -> dict:
    from xembody.envs import robots_mjlab as rm
    from xembody.envs import slot_terms as st
    from xembody.evaluation.mujoco_eval import training_params
    from xembody.joint_map import NUM_SLOTS, load as load_joint_map

    tp = training_params(robot)
    jm = load_joint_map()
    sdk = jm.joint_names(robot, "sdk")
    idx = [tp.joint_names.index(n) for n in sdk]  # training order -> SDK order, by name
    slot, sign, _ = jm.slot_index(robot, sdk)
    lo, hi = jm.limits(robot, "sdk")
    spec = rm.SPECS[robot]
    eff_slots = np.zeros(NUM_SLOTS)
    eff_slots[np.asarray(slot)] = tp.effort[idx]
    descriptor = np.concatenate([[spec.mass / st.G1_MASS, spec.leg_length / rm.G1_LEG], eff_slots / 100.0])
    f = lambda x: [float(v) for v in np.asarray(x)]  # noqa: E731
    return {
        "robot": robot,
        "joint_order": "sdk",
        "joint_names": list(sdk),
        "kp": f(tp.kp[idx]), "kd": f(tp.kd[idx]), "effort": f(tp.effort[idx]),
        "default_q": f(tp.default_q[idx]), "action_scale": f(tp.action_scale[idx]),
        "slot": [int(s) for s in slot], "sign": f(sign),
        "mask": f(jm.mask(robot)), "descriptor": f(descriptor),
        "speed_scale": float(rm.speed_scale(robot)),
        "q_lo": f(lo), "q_hi": f(hi),
        "num_slots": int(NUM_SLOTS),
        "obs_dim": int(3 + 3 + 3 * NUM_SLOTS + 3 + NUM_SLOTS + len(descriptor)),
        "source": "scripts/export_deploy_params.py: mujoco_eval.training_params + configs/joint_map.yaml",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", default="g1,k1")
    ap.add_argument("--out-dir", default=str(ROOT / "deploy" / "velocity"))
    a = ap.parse_args()
    for r in a.robots.split(","):
        p = export(r)
        assert p["obs_dim"] == 166, p["obs_dim"]
        out = Path(a.out_dir) / f"params_{r}.json"
        out.write_text(json.dumps(p, indent=1))
        print(f"{r}: {len(p['joint_names'])} joints -> {out}")


if __name__ == "__main__":
    main()
