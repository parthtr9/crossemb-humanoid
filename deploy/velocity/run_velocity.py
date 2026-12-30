#!/usr/bin/env python3
"""Run one Phase 1 velocity policy (native or translated, slot-space ONNX, 166 inputs) on a robot, on a fixed gantry.

    python3 run_velocity.py --robot k1 --policy policies/k1_native_v1k1s2.onnx --dry-run   # reads, never sends
    python3 run_velocity.py --robot k1 --policy policies/k1_native_v1k1s2.onnx             # LIVE
    python3 run_velocity.py --robot g1 --iface eth0 --policy policies/g1_native_v1g1s2.onnx
    python3 run_velocity.py --robot g1 --policy ... --sim --yes                           # dev machine, MuJoCo

Every run: hold the current pose -> ENTER -> commanding starts (K1: custom mode; G1: low-level, must already be in
debug mode) -> soft start to the training default pose (training kp/kd) -> hold -> ENTER -> policy runs the fixed
schedule (runtime.SCHEDULES, --schedule turn|walk) -> DAMPING. SPACE damps at any time (G1: also remote select or B). Guards
(tilt, joint speed, stale state, slow loop, non-finite) also damp. Logs go to runs/<utc>_<robot>_<tag>/.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import queue
import select
import sys
import termios
import threading
import time
import tty
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from runtime import (POLICY_DT, SCHEDULES, Abort, Params, VelocityPolicy, guard, limit, md5,  # noqa: E402
                     schedule_command, schedule_seconds, tilt_of)


class Keyboard:
    """Only stdin reader. cbreak mode; SPACE calls on_damp in this thread; other keys go to the queue."""

    def __init__(self, on_damp):
        self.q = queue.Queue()
        self.on_damp = on_damp
        self.tty = sys.stdin.isatty()
        self.old = termios.tcgetattr(sys.stdin.fileno()) if self.tty else None
        if self.tty:
            atexit.register(self.restore)
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        fd = sys.stdin.fileno()
        tty.setcbreak(fd)
        while True:
            r, _, _ = select.select([fd], [], [], 0.1)
            if not r:
                continue
            raw = os.read(fd, 1)
            if not raw:
                self.on_damp("terminal lost")
                return
            ch = raw.decode(errors="ignore")
            if ch == " ":
                self.on_damp("SPACE")
            elif ch:
                self.q.put(ch)

    def restore(self):
        if self.old is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old)

    def get(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=["g1", "k1"], required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--schedule", choices=sorted(SCHEDULES), default="turn")
    ap.add_argument("--params", default=None, help="default: params_<robot>.json next to this file")
    ap.add_argument("--dry-run", action="store_true", help="read state and run the policy, never send or switch mode")
    ap.add_argument("--sim", action="store_true", help="MuJoCo stand-in (dev machine)")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--yes", action="store_true", help="sim only: no prompts")
    ap.add_argument("--sim-release-belt", action="store_true", help="sim only: remove the gantry rope when the policy starts")
    ap.add_argument("--net", default="127.0.0.1", help="K1: ChannelFactory address (as the SONIC-K1 kit)")
    ap.add_argument("--iface", default="eth0", help="G1: network interface to the robot")
    ap.add_argument("--soft-start", type=float, default=3.0)
    ap.add_argument("--end", choices=["stand", "damp"], default="stand",
                    help="stand (default): after the schedule the policy keeps balancing at zero command until ENTER "
                         "(K1: hand over to Booster's own stand controller; G1: damp) or SPACE/remote (damp); after "
                         "--stand-max s it hands over by itself. damp: damp when the schedule ends (old behaviour)")
    ap.add_argument("--stand-max", type=float, default=60.0,
                    help="end of the stand: hand over if still (1 s mean |odom vx| <= 0.1 m/s and lean <= 5 deg), else damp")
    ap.add_argument("--max-tilt-deg", type=float, default=35.0)
    ap.add_argument("--start-tilt-deg", type=float, default=10.0, help="refuse to start the policy above this tilt")
    ap.add_argument("--out", default=str(HERE / "runs"))
    a = ap.parse_args()
    if a.yes and not a.sim:
        ap.error("--yes is for --sim only")

    p = Params(a.params or HERE / f"params_{a.robot}.json")
    pol = VelocityPolicy(a.policy, p)
    if a.sim:
        from backends import SimBackend

        be = SimBackend(a.robot, p, realtime=a.realtime, viewer=a.viewer, dry_run=a.dry_run)
    elif a.robot == "k1":
        from backends import K1Backend

        be = K1Backend(a.net, a.dry_run)
    else:
        from backends import G1Backend

        be = G1Backend(a.iface, a.dry_run)

    stop = threading.Event()
    reason = {"why": None}

    def on_damp(why):
        if reason["why"] is None:
            reason["why"] = why
        stop.set()
        was = be.damp(why)
        tag = " -- DRY RUN: nothing sent" if a.dry_run else ""
        print(f"\n\033[1;33m*** DAMPING ({why}){tag} ***\033[0m", flush=True)
        return was

    # Remote buttons damp only once we have taken over (after the first ENTER): before that the person uses the
    # Booster remote to stand the robot, and a press must not switch modes (walk2, 2026-12-30).
    be.on_remote = None
    kb = Keyboard(on_damp) if not a.yes else None
    if kb is not None and not kb.tty and not a.sim:
        print("needs an interactive terminal (SPACE is the damping key): run it with ssh -t")
        be.close()
        return 2
    max_tilt = math.radians(a.max_tilt_deg)
    kp, kd = p.kp, p.kd
    commit = (HERE / "COMMIT").read_text().strip() if (HERE / "COMMIT").exists() else "unknown"
    label = "SIM" if a.sim else "ROBOT"
    label += " DRY RUN" if a.dry_run else ""

    def wait_key(prompt, keys, timeout=None):
        """Wait for one of `keys` (Enter = '\\n'); keep holding via `hold()` if commanding. Returns key or None."""
        if a.yes:
            return keys[0]
        print(prompt, flush=True)
        t_end = None if timeout is None else time.monotonic() + timeout
        while not stop.is_set():
            k = kb.get(0.1)
            if k in keys:
                return k
            if t_end is not None and time.monotonic() > t_end:
                return None
        return None

    # ---- state
    t0 = time.monotonic()
    st = be.read()
    while st is None and time.monotonic() - t0 < 10.0:
        time.sleep(0.05)
        if a.sim:
            break
        st = be.read()
    if st is None:
        print("!! no robot state after 10 s (K1: ROS 2 sourced? G1: --iface?)")
        be.close()
        return 1
    dev = np.abs(st.q - p.default_q)
    print(f"== velocity deploy  {label}  | robot {a.robot}  | policy {Path(a.policy).name} md5 {md5(a.policy)[:8]}  | commit {commit}")
    print(f"   mode: {be.mode}  | tilt {math.degrees(tilt_of(st.gravity)):.0f} deg  gravity {np.round(st.gravity, 2)}  "
          f"| max |q - default| {dev.max():.2f} rad ({p.names[int(dev.argmax())]})")
    if a.robot == "g1" and not a.sim:
        print(f"   Unitree controller: {be.controller() or 'none (debug mode)'}  | mode_machine {be.mode_machine}")
    sched = SCHEDULES[a.schedule]
    print(f"   schedule {a.schedule}: {[tuple(r) for r in sched]}  ({schedule_seconds(sched):.0f} s (G1 units, linear x{p.speed:.2f} on this robot inside the policy obs)")

    log = {k: [] for k in ("t", "phase", "cmd", "gravity", "gyro", "q", "dq", "tau", "obs", "action", "target", "flags", "loop_ms", "odom")}
    odom = getattr(be, "odom", lambda: None)

    def rec(t, phase, cmd, st, o, act, tgt, fl, ms):
        for k, v in (("t", t), ("phase", phase), ("cmd", cmd), ("gravity", st.gravity), ("gyro", st.gyro), ("q", st.q),
                     ("dq", st.dq), ("tau", st.tau), ("obs", o), ("action", act), ("target", tgt), ("flags", fl), ("loop_ms", ms),
                     ("odom", odom() if odom() is not None else np.full(7, np.nan))):
            log[k].append(np.asarray(v, dtype=np.float32))

    nan_o, nan_a = np.full(166, np.nan), np.full(p.nslot, np.nan)
    steps_policy, late = 0, 0
    handed = False
    try:
        k = wait_key("ENTER = start commanding (soft start to the default pose), q = quit", ["\n", "q"])
        if k != "\n":
            raise Abort("quit before start")
        st = be.read()
        q0 = st.q.copy()
        be.enter_custom(q0, kp, kd, stop.is_set)
        be.on_remote = on_damp
        # 1) soft start
        t_s = be.now()
        n_soft = int(round(a.soft_start / POLICY_DT))
        for i in range(n_soft + 1):
            if stop.is_set():
                raise Abort(reason["why"] or "stopped")
            st = be.read()
            guard(p, st.gravity, st.q, st.dq, st.stamp, be.now(), max_tilt=max_tilt)
            w = min(1.0, i / max(n_soft, 1))
            tgt, fl = limit(p, q0 + (p.default_q - q0) * w, st.q, st.dq, kp, kd)
            be.send(tgt, kp, kd)
            rec(be.now() - t_s, 0, np.zeros(3), st, nan_o, nan_a, tgt, fl, 0.0)
            be.advance(t_s + (i + 1) * POLICY_DT)
        # 2) hold the default pose until ENTER (30 s max)
        print("\nholding the default pose.  ENTER = run the policy schedule, SPACE = damp", flush=True)
        t_h = be.now()
        i = 0
        while True:
            if stop.is_set():
                raise Abort(reason["why"] or "stopped")
            st = be.read()
            guard(p, st.gravity, st.q, st.dq, st.stamp, be.now(), max_tilt=max_tilt)
            tgt, fl = limit(p, p.default_q, st.q, st.dq, kp, kd)
            be.send(tgt, kp, kd)
            rec(be.now() - t_s, 1, np.zeros(3), st, nan_o, nan_a, tgt, fl, 0.0)
            i += 1
            be.advance(t_h + i * POLICY_DT)
            if a.yes and i >= 50:
                break
            if not a.yes:
                k = kb.get(0.0)
                if k == "\n":
                    break
                if be.now() - t_h > 30.0:
                    raise Abort("no ENTER within 30 s of holding")
        # 3) policy: only from upright (hardware default 10 deg; the sim rehearsal lets the ~22 deg gantry lean through)
        st = be.read()
        if tilt_of(st.gravity) > math.radians(a.start_tilt_deg):
            raise Abort(f"not upright enough to start the policy: tilt {math.degrees(tilt_of(st.gravity)):.0f} deg "
                        f"> {a.start_tilt_deg:.0f} (feet on the floor? rope slack?)")
        if a.sim:
            be.belt_force_max = 0.0  # report the rope force during the policy only
            if a.sim_release_belt:
                be.belt_slack = None
        pol.reset()
        t_p = be.now()
        n = int(round(schedule_seconds(sched) / POLICY_DT))
        n_stand = int(round(a.stand_max / POLICY_DT)) if a.end == "stand" else 0
        for i in range(n + n_stand):
            if stop.is_set():
                raise Abort(reason["why"] or "stopped")
            if i == n and n_stand:
                hand = "hand over to Booster's stand controller" if a.robot == "k1" else "damp"
                while kb is not None and not kb.q.empty():  # keys pressed during the schedule do not count
                    kb.q.get_nowait()
                print(f"\n  schedule done: policy keeps standing (cmd 0).  ENTER = {hand}, SPACE/remote = damp "
                      f"(after {a.stand_max:.0f} s: hand over if still, else damp)", flush=True)
            if i >= n and kb is not None:
                try:
                    k = kb.q.get_nowait()
                except queue.Empty:
                    k = None
                if k == "\n":
                    break
            t_tick = t_p + i * POLICY_DT
            if not a.sim and be.now() - t_tick > 0.015:
                late += 1
                if late >= 3:
                    raise Abort(f"control loop late 3 ticks in a row ({1000 * (be.now() - t_tick):.0f} ms)")
            else:
                late = 0
            c0 = time.perf_counter()
            st = be.read()
            guard(p, st.gravity, st.q, st.dq, st.stamp, be.now(), max_tilt=max_tilt)
            cmd = schedule_command(i * POLICY_DT, sched) if i < n else np.zeros(3)
            # schedule is in G1 units; the robot's command is scaled by sqrt(leg length), obs() divides it back (TestSim)
            o = pol.obs(st.gyro, st.gravity, st.q, st.dq, cmd * np.array([p.speed, p.speed, 1.0]))
            act = pol.act(o)
            tgt, fl = limit(p, pol.targets(act), st.q, st.dq, kp, kd)
            if not be.send(tgt, kp, kd):
                raise Abort(reason["why"] or "send refused")
            ms = 1000 * (time.perf_counter() - c0)
            rec(be.now() - t_s, 2 if i < n else 3, cmd, st, o[0], act, tgt, fl, ms)
            steps_policy += 1
            if i % 10 == 0:
                sys.stdout.write(f"\r  {'RUN  ' if i < n else 'STAND'} {i * POLICY_DT:5.1f}/{n * POLICY_DT:.0f} s  cmd {cmd}  tilt "
                                 f"{math.degrees(tilt_of(st.gravity)):3.0f} deg  loop {ms:4.1f} ms   ")
                sys.stdout.flush()
            be.advance(t_tick + POLICY_DT)
        why = "schedule finished"
        moving = False
        if n_stand and steps_policy > n and log["odom"]:
            # do not hand a robot that is still walking to Booster's controller: damp instead (the person holds it)
            od = np.stack(log["odom"][-50:]); g = np.stack(log["gravity"][-50:])
            vx = float(np.nanmean(np.abs(od[:, 3]))) if np.isfinite(od[:, 3]).any() else 0.0
            lean = float(np.degrees(np.arcsin(np.clip(np.mean(g[:, 0]), -1, 1))))
            moving = vx > 0.1 or abs(lean) > 5.0
            if moving:
                why = f"still moving at the end of the stand (|vx| {vx:.2f} m/s, lean {lean:+.1f} deg): damp, no hand-over"
        if n_stand and not moving and a.robot == "k1" and hasattr(be, "walk") and not stop.is_set():
            ok = be.walk()
            handed = bool(ok)
            why = f"schedule finished, stood {max(0, steps_policy - n) * POLICY_DT:.1f} s, " + \
                  ("handed to Booster's stand controller" if ok else "hand-over FAILED")
            print(f"\n\033[1;32m*** {why} ***\033[0m" + (" -- DRY RUN: not switched" if a.dry_run else ""), flush=True)
            if not ok:
                handed = False
                on_damp("hand-over failed")
    except Abort as e:
        why = str(e)
    except Exception as e:  # noqa: BLE001
        why = f"error: {type(e).__name__}: {e}"
    if reason["why"] is not None:
        why = reason["why"]
    elif not handed:
        on_damp(why)
    fell = bool(a.sim and be.root_height() < 0.6 * be.tp.root_z)
    # ---- save
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out) / f"{stamp}_{a.robot}_{'sim' if a.sim else 'hw'}{'_dry' if a.dry_run else ''}_{a.tag or Path(a.policy).stem}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "log.npz", **{k: np.stack(v) if v else np.zeros(0) for k, v in log.items()})
    meta = {"robot": a.robot, "backend": "sim" if a.sim else "robot", "dry_run": a.dry_run, "policy": str(a.policy),
            "policy_md5": md5(a.policy), "params_md5": md5(a.params or HERE / f"params_{a.robot}.json"), "commit": commit,
            "joint_names_sdk": p.names, "end_reason": why, "policy_seconds_run": round(steps_policy * POLICY_DT, 2),
            "schedule_name": a.schedule, "schedule": [list(r) for r in sched], "max_tilt_deg": a.max_tilt_deg,
            "soft_start_s": a.soft_start, "time_utc": stamp, "mode_end": be.mode, "sim_fell": fell,
            "sim_belt_force_max_N": getattr(be, "belt_force_max", None), "sim_release_belt": bool(a.sim_release_belt),
            "end_mode": a.end, "stand_max_s": a.stand_max,
            "log_keys": "t phase(0 soft start,1 hold,2 policy schedule,3 policy stand after schedule) cmd(G1 units) gravity gyro q dq tau (SDK order) obs(166) "
                        "action(31 slots) target(SDK order, after limit) flags(1 range,2 torque) loop_ms "
                        "odom(K1 /odom: x y yaw vx vy wz age_s; robot's own estimate, NaN if none)"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"\nend: {why}  | policy ran {steps_policy * POLICY_DT:.1f} s  | log {out}")
    be.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
