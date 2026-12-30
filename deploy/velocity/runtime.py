"""Phase 1 velocity policy runtime for the real robots (numpy + onnxruntime only; runs on the robot's computer).

Builds the 166-dim slot-space actor observation and maps the policy's 31 slot actions to joint targets, with
the same semantics as the MuJoCo test sim (`src/xembody/evaluation/mujoco_eval.TestSim.obs/step`), from the
constants in params_<robot>.json (scripts/export_deploy_params.py). Joint arrays here are in SDK motor order.

    obs = [gyro 3 | projected gravity 3 | joint pos 31 | joint vel 31 | last action 31 |
           command 3 (linear / speed_scale) | joint mask 31 | body descriptor 33]
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

POLICY_DT = 0.02

# Fixed-gantry schedule (2026-12-30): turn in place only. In the test sim none of the 4 policies steps at
# |v| <= 0.15 m/s or |wz| <= 0.3, and forward stepping would walk out from under a fixed gantry; wz 1.0 makes all
# 4 step (G1 native only reaches 0.32 rad/s). Rows: (seconds, vx, vy, wz) in G1 units; vx, vy scaled per robot by
# sqrt(leg length) by run_velocity.py before obs(), exactly as in training.
SCHEDULE = [
    (4.0, 0.0, 0.0, 0.0),
    (3.0, 0.0, 0.0, 1.0),
    (3.0, 0.0, 0.0, 0.0),
    (3.0, 0.0, 0.0, -1.0),
    (3.0, 0.0, 0.0, 0.0),
]

# Joint-speed guard (rad/s). K1: Booster motor limits as in the SONIC-K1 kit (sonic_k1.py VEL_LIMIT).
# G1: 25 rad/s on every joint is a conservative guess, not a datasheet value.
K1_VEL_LIMIT = {"head": 7.85, "arm": 33.51, "leg": 14.66, "ankle": 17.59}
G1_VEL_LIMIT = 25.0


# Walk (2026-12-30, K1 on the floor, held / spotted by Parth): vx 0.5 G1 units (K1 0.41 m/s), ~1.5 m. In the test sim
# all 4 K1 policies walk at 0.5 (achieved 0.32-0.44 G1 units); at 0.3 the held-out V1-G1 s2 via X2 does not move.
SCHEDULES = {
    "turn": SCHEDULE,
    "walk": [(3.0, 0.0, 0.0, 0.0), (4.0, 0.5, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0)],
    # shorter floor run (Parth, 2026-12-30): ~0.8 m commanded on the K1
    "walk_short": [(2.0, 0.0, 0.0, 0.0), (2.0, 0.5, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)],
}


def schedule_command(t: float, schedule=None) -> np.ndarray | None:
    """Command at time t since the policy start, or None once the schedule is over."""
    t0 = 0.0
    for dur, vx, vy, wz in (schedule or SCHEDULE):
        if t < t0 + dur:
            return np.array([vx, vy, wz])
        t0 += dur
    return None


def schedule_seconds(schedule=None) -> float:
    return sum(s[0] for s in (schedule or SCHEDULE))


def rpy_to_quat(r, p, y):
    """ZYX Euler -> wxyz (same as sonic_k1.rpy_to_quat, which the SONIC-K1 deploy uses with Booster's imu rpy)."""
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def gravity_from_quat(q_wxyz) -> np.ndarray:
    """Gravity direction in the body frame: R^T (0, 0, -1)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    return quat_to_mat(q / np.linalg.norm(q)).T @ np.array([0.0, 0.0, -1.0])


def gravity_from_rpy(rpy) -> np.ndarray:
    return gravity_from_quat(rpy_to_quat(*rpy))


def tilt_of(gravity) -> float:
    """Angle (rad) between the body up axis and world up."""
    return math.acos(max(-1.0, min(1.0, float(-gravity[2]))))


def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


class Params:
    def __init__(self, path):
        p = json.loads(Path(path).read_text())
        self.raw = p
        self.robot = p["robot"]
        self.names = p["joint_names"]
        arr = lambda k: np.asarray(p[k], dtype=np.float64)  # noqa: E731
        self.kp, self.kd, self.effort = arr("kp"), arr("kd"), arr("effort")
        self.default_q, self.action_scale, self.sign = arr("default_q"), arr("action_scale"), arr("sign")
        self.slot = np.asarray(p["slot"], dtype=np.int64)
        self.mask = np.asarray(p["mask"], dtype=np.float32)
        self.descriptor = np.asarray(p["descriptor"], dtype=np.float32)
        self.speed = float(p["speed_scale"])
        self.lo, self.hi = arr("q_lo"), arr("q_hi")
        self.nslot = int(p["num_slots"])
        self.n = len(self.names)
        if self.robot == "k1":
            def grp(n):
                return "head" if "head" in n else "arm" if ("shoulder" in n or "elbow" in n) else "ankle" if "ankle" in n else "leg"
            self.vmax = np.array([K1_VEL_LIMIT[grp(n)] for n in self.names])
        else:
            self.vmax = np.full(self.n, G1_VEL_LIMIT)


class VelocityPolicy:
    """ONNX policy + obs/action mapping. Stateful only in the last action (as TestSim)."""

    def __init__(self, onnx_path, params: Params, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.in_dim = int(self.sess.get_inputs()[0].shape[-1])
        out_dim = int(self.sess.get_outputs()[0].shape[-1])
        if self.in_dim != 166 or out_dim != params.nslot:
            raise ValueError(f"{onnx_path}: expects 166 inputs / {params.nslot} outputs, got {self.in_dim} / {out_dim} "
                             "(169 inputs = needs sim-only base velocity: not deployable)")
        self.p = params
        self.reset()

    def reset(self):
        self.last_action = np.zeros(self.p.nslot, dtype=np.float32)

    def obs(self, gyro, gravity, q, dq, cmd) -> np.ndarray:
        """cmd in this robot's units (linear already x speed_scale), as TestSim.obs; the obs holds G1 units."""
        p = self.p
        jp, jv = np.zeros(p.nslot), np.zeros(p.nslot)
        jp[p.slot] = p.sign * (np.asarray(q, dtype=np.float64) - p.default_q)
        jv[p.slot] = p.sign * np.asarray(dq, dtype=np.float64)
        c = np.asarray(cmd, dtype=np.float64) / np.array([p.speed, p.speed, 1.0])
        parts = [np.asarray(gyro, dtype=np.float64), np.asarray(gravity, dtype=np.float64), jp, jv,
                 self.last_action * p.mask, c, p.mask, p.descriptor]
        return np.concatenate(parts).astype(np.float32)[None]

    def act(self, o: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.inp: o})[0].reshape(-1)

    def targets(self, action) -> np.ndarray:
        """Slot action -> joint position targets (SDK order); updates the last action like TestSim.step."""
        p = self.p
        a = np.asarray(action, dtype=np.float64).reshape(-1) * p.mask
        self.last_action = a.astype(np.float32)
        return p.default_q + p.action_scale * p.sign * a[p.slot]


def limit(p: Params, target, q, dq, kp, kd):
    """Joint-range clamp, then move the target so the driver's PD torque stays inside the training effort limit
    (same rule as the SONIC-K1 kit's app.py limit()). Returns (target, flags) with flags 1 = range, 2 = torque."""
    t = np.clip(target, p.lo, p.hi)
    flags = int(np.any(t != target))
    tau = kp * (t - q) - kd * dq
    over = np.abs(tau) > p.effort
    if np.any(over):
        t = np.where(over, q + (np.sign(tau) * p.effort + kd * dq) / np.maximum(kp, 1e-6), t)
        flags |= 2
    return t, flags


class Abort(Exception):
    pass


def guard(p: Params, gravity, q, dq, stamp, now, max_tilt=math.radians(35.0), stale_s=0.05):
    """Raise Abort on anything that should end in damping."""
    if not (np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(gravity).all()):
        raise Abort("non-finite robot state")
    if now - stamp > stale_s:
        raise Abort(f"stale robot state ({1000 * (now - stamp):.0f} ms old)")
    tilt = tilt_of(gravity)
    if tilt > max_tilt:
        raise Abort(f"tilt guard: {math.degrees(tilt):.0f} deg")
    over = np.abs(dq) > p.vmax
    if np.any(over):
        j = int(np.argmax(np.abs(dq) / p.vmax))
        raise Abort(f"joint speed guard: {p.names[j]} {dq[j]:+.1f} rad/s (limit {p.vmax[j]:.1f})")
