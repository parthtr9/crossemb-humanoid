"""Why do translated G1 policies keep walking on the real K1 after the command goes to zero?

Hardware (2026-12-30, hand-held K1, walk schedule): after a 4 s walk at vx 0.5 (G1 units), K1-native V1-K1 s2 stops
within ~3-6 s; V1-G1 s0 through X2 kept walking ~20 s (5.4 m). In the nominal MuJoCo test sim every policy stops dead.
This probe replays the same command (stand 3 s, walk 4 s, then 25 s at zero) in the MuJoCo test sim (TestSim, the
Phase 1 second-simulator eval) under one perturbation at a time, and measures how far and how long each policy keeps
moving after the stop command. A condition that reproduces "native stops, translated does not" is a candidate cause.

    PYTHONPATH=src .venv/bin/python scripts/sim_stop_probe.py --out experiments/hw_p1_20261230/sim_stop_probe
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {  # same ONNX files as the K1 kit (deploy/velocity/make_kit.sh)
    "k1_native_v1k1s2": "experiments/p1_v1_k1_s2/policy.onnx",
    "g1s0_x2": "experiments/p1_x2_k1_s0/policy_src_s0.onnx",
    "g1s1_x2": "experiments/p1_x2_k1_s0/policy_src_s1.onnx",
    "g1s2_x2": "experiments/p1_x2_k1_s0/policy_src_s2.onnx",
}
# one change at a time vs the nominal test sim
CONDITIONS = {
    "nominal": {},
    "delay20": {"delay_ms": 20},
    "delay40": {"delay_ms": 40},
    "delay60": {"delay_ms": 60},
    "friction0.5": {"friction": 0.5},
    "friction0.3": {"friction": 0.3},
    "kp0.7": {"kp": 0.7},
    "kp1.3": {"kp": 1.3},
    "no_torque_cap": {"effort": 3.0},
    "obs_noise": {"noise": 1.0},
    "imu_pitch+3deg": {"pitch_bias_deg": 3.0},
    "imu_pitch-3deg": {"pitch_bias_deg": -3.0},
    "imu_pitch+6deg": {"pitch_bias_deg": 6.0},
    "ankle_pitch_bias+0.05": {"ankle_bias": 0.05},
    "ankle_pitch_bias-0.05": {"ankle_bias": -0.05},
    "push_fwd_10N": {"push": 10.0},
    "push_fwd_20N": {"push": 20.0},
}
STAND0, WALK, AFTER, VX = 3.0, 4.0, 25.0, 0.5
# obs noise per channel group (rad/s, -, rad, rad/s), roughly the training noise scale
NOISE = {"gyro": 0.2, "grav": 0.05, "q": 0.01, "dq": 1.5}


def run(job):
    cond, pol, trial = job
    from xembody.evaluation.mujoco_eval import TestSim, onnx_policy, training_params

    c = CONDITIONS[cond]
    tp = training_params("k1")
    ts = TestSim("k1", tp, c.get("delay_ms", 0.0))
    if "friction" in c:
        ts.m.geom_friction[:, 0] *= c["friction"]
    # change the driver only after __init__, so the policy's body descriptor stays the trained one
    ts.tp = dataclasses.replace(tp, kp=tp.kp * c.get("kp", 1.0), effort=tp.effort * c.get("effort", 1.0))
    pi = onnx_policy(str(ROOT / POLICIES[pol]))
    rng = np.random.default_rng(1000 * trial + 7)
    ts.reset()
    n = ts.nslot
    names = tp.joint_names
    ankle = np.array([ts.slot[names.index(nm)] for nm in names if "ankle_pitch" in nm])
    sl = {"gyro": slice(0, 3), "grav": slice(3, 6), "q": slice(6, 6 + n), "dq": slice(6 + n, 6 + 2 * n)}
    dt = 0.02
    steps = int(round((STAND0 + WALK + AFTER) / dt))
    xy, sat_after, fell_t = [], [], None
    for i in range(steps):
        t = i * dt
        cmd = np.array([VX * ts.speed if STAND0 <= t < STAND0 + WALK else 0.0, 0.0, 0.0])
        o = ts.obs(cmd)
        if c.get("noise"):  # training noise U(-n, n), on real joints only (masked slots stay 0)
            for k, s in sl.items():
                z = c["noise"] * NOISE[k] * rng.uniform(-1, 1, o[0, s].shape[0])
                o[0, s] += z * (ts.mask if k in ("q", "dq") else 1.0)
        if c.get("pitch_bias_deg"):  # IMU mounted / calibrated with a pitch offset: gravity reads as if leaning forward (+)
            b = math.radians(c["pitch_bias_deg"])
            g = o[0, sl["grav"]].astype(np.float64)
            R = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
            o[0, sl["grav"]] = R.T @ g
        if c.get("ankle_bias"):  # encoder offset on both ankle pitch joints (obs only; the driver PD is unchanged)
            o[0, sl["q"].start + ankle] += c["ankle_bias"]
        if c.get("push") and t >= STAND0 + WALK:
            ts.d.xfrc_applied[ts.root, :3] = ts._root_rot() @ np.array([c["push"], 0.0, 0.0])
        sat = ts.step(pi(o))
        xy.append(ts.d.qpos[:2].copy())
        if t >= STAND0 + WALK:
            sat_after.append(float(sat.max()))
        if ts.fallen():
            fell_t = t
            break
    xy = np.array(xy)
    i0, i1 = int(STAND0 / dt), int((STAND0 + WALK) / dt)
    out = {"cond": cond, "policy": pol, "trial": trial, "fell_t": fell_t}
    if len(xy) > i1:
        out["walk_m"] = float(np.linalg.norm(xy[i1 - 1] - xy[i0]))
        after = xy[i1 - 1:]
        out["after_m"] = float(np.linalg.norm(after[-1] - after[0]))
        sp = np.linalg.norm(np.diff(after, axis=0), axis=1) / dt
        # stop time: first time the 1 s mean speed drops below 0.05 m/s and stays below for the rest of the run
        win = 50
        if len(sp) > win:
            m = np.convolve(sp, np.ones(win) / win, "valid")
            moving = np.where(m >= 0.05)[0]
            out["stop_s"] = float((moving[-1] + 1) * dt) if len(moving) else 0.0
            out["still_at_end"] = bool(m[-1] < 0.05)
        for a, b in ((0, 3), (3, 10), (10, AFTER)):
            j0, j1 = int(a / dt), min(int(b / dt), len(after) - 1)
            out[f"after_{a:.0f}_{b:.0f}_m"] = float(np.linalg.norm(after[j1] - after[j0])) if j1 > j0 else None
        out["sat_after_frac"] = float(np.mean(np.array(sat_after) >= 0.999)) if sat_after else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/hw_p1_20261230/sim_stop_probe")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--conds", nargs="*", default=list(CONDITIONS))
    a = ap.parse_args()
    jobs = [(c, p, t) for c in a.conds for p in POLICIES for t in range(a.trials if CONDITIONS[c].get("noise") else 1)]
    with Pool(a.workers) as pool:
        res = pool.map(run, jobs)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"schedule": {"stand0_s": STAND0, "walk_s": WALK, "after_s": AFTER,
                                                               "vx_g1_units": VX}, "conditions": CONDITIONS,
                                                  "policies": POLICIES, "results": res}, indent=1))
    print(f"{'condition':15s} {'policy':17s} {'walk m':>6s} {'after m':>7s} {'0-3':>5s} {'3-10':>5s} {'10-25':>5s} "
          f"{'stop s':>6s} {'sat%':>5s} fell")
    for r in res:
        f = lambda k: "  -  " if r.get(k) is None else f"{r[k]:5.2f}"  # noqa: E731
        print(f"{r['cond']:15s} {r['policy']:17s} {f('walk_m'):>6s} {f('after_m'):>7s} {f('after_0_3_m')} "
              f"{f('after_3_10_m')} {f('after_10_25_m')} {f('stop_s'):>6s} "
              f"{'' if r.get('sat_after_frac') is None else f'{100 * r['sat_after_frac']:5.1f}'} "
              f"{'' if r['fell_t'] is None else f'{r['fell_t']:.1f}s'}")
    print(f"-> {out / 'results.json'}")


if __name__ == "__main__":
    main()
