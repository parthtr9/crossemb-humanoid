"""Quality check for UMR-retargeted K1 clips (SONIC-K1 docs/k1/data.md section 2).

SONIC-K1 checks joint-limit violations, joint-velocity jumps, feet below or floating above the floor, and NaNs, but
does not publish thresholds. The thresholds below are ours (docs/decisions.md). A clip that fails is dropped for
every method alike.

Input: UMR npz, qpos [T, 29] = root pos(3) + root quat wxyz(4) + 22 joints in k1.xml MuJoCo order, fps ~60.
Usage: python -m xembody.sonic.motion_qa --input <npz dir> --out <qa.json> [--workers N]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

LIMIT_TOL = 0.02  # rad beyond the joint range
MAX_JOINT_VEL = 30.0  # rad/s, frame-to-frame
MAX_ROOT_VEL = 10.0  # m/s, frame-to-frame
FOOT_BELOW = -0.03  # m, lowest foot-box point below the floor
FLOAT_HEIGHT = 0.10  # m, both feet above this ...
FLOAT_SECONDS = 1.0  # ... for longer than this


def k1_xml() -> str:
    sk = os.environ.get("SONIC_K1_DIR", os.path.join(os.path.dirname(__file__), "../../../third_party/sonic-k1"))
    return os.path.join(sk, "gear_sonic/data/assets/robot_description/mjcf/k1.xml")


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        import mujoco

        m = mujoco.MjModel.from_xml_path(k1_xml())
        feet = []
        for side in ("left", "right"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
            box = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            assert len(box) == 1, (side, box)
            feet.append(box[0])
        names = [m.joint(j).name for j in range(1, m.njnt)]
        _MODEL = (m, mujoco.MjData(m), feet, names)
    return _MODEL


def _corners(half):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    return s * half


def foot_low_z(qpos: np.ndarray) -> np.ndarray:
    """Lowest point of each foot collision box, [T, 2]."""
    import mujoco

    m, d, feet, _ = _model()
    out = np.zeros((len(qpos), 2))
    corners = [_corners(m.geom_size[g]) for g in feet]
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for i, g in enumerate(feet):
            pts = d.geom_xpos[g] + corners[i] @ d.geom_xmat[g].reshape(3, 3).T
            out[t, i] = pts[:, 2].min()
    return out


def check(path: str) -> dict:
    name = os.path.basename(path)[: -len(".npz")]
    d = np.load(path, allow_pickle=True)
    q = np.asarray(d["qpos"], dtype=np.float64)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    m, _, _, names = _model()
    r = {"clip": name, "frames": len(q), "fps": fps, "fail": []}
    if list(d["robot_joint_names"]) != names:
        r["fail"].append("joint_order")
        return r
    if not np.isfinite(q).all():
        r["fail"].append("nan")
        return r
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    j = q[:, 7:]
    r["limit_excess"] = float(np.max(np.maximum(lo - j, j - hi)))
    jv = np.abs(np.diff(j, axis=0)) * fps
    rv = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) * fps
    r["max_joint_vel"] = float(jv.max()) if len(jv) else 0.0
    r["max_root_vel"] = float(rv.max()) if len(rv) else 0.0
    fz = foot_low_z(q)
    low = fz.min(axis=1)
    r["min_foot_z"] = float(fz.min())
    up = low > FLOAT_HEIGHT
    run, best = 0, 0
    for u in up:
        run = run + 1 if u else 0
        best = max(best, run)
    r["max_float_s"] = best / fps
    if r["limit_excess"] > LIMIT_TOL:
        r["fail"].append("joint_limit")
    if r["max_joint_vel"] > MAX_JOINT_VEL:
        r["fail"].append("joint_vel")
    if r["max_root_vel"] > MAX_ROOT_VEL:
        r["fail"].append("root_vel")
    if r["min_foot_z"] < FOOT_BELOW:
        r["fail"].append("foot_below")
    if r["max_float_s"] > FLOAT_SECONDS:
        r["fail"].append("float")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.input, "*.npz")))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(check, files, chunksize=8))
    bad = [r for r in res if r["fail"]]
    summary = {
        "n": len(res),
        "pass": len(res) - len(bad),
        "thresholds": dict(
            limit_tol=LIMIT_TOL,
            max_joint_vel=MAX_JOINT_VEL,
            max_root_vel=MAX_ROOT_VEL,
            foot_below=FOOT_BELOW,
            float_height=FLOAT_HEIGHT,
            float_seconds=FLOAT_SECONDS,
        ),
        "fail_counts": {k: sum(k in r["fail"] for r in res) for k in
                        ("joint_order", "nan", "joint_limit", "joint_vel", "root_vel", "foot_below", "float")},
        "clips": res,
    }
    json.dump(summary, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}))


if __name__ == "__main__":
    main()
