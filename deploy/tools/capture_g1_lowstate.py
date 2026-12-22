"""Passive capture of the G1 `rt/lowstate` stream. READ-ONLY.

This script only SUBSCRIBES. It never publishes LowCmd, never calls MotionSwitcher, and never
changes the robot's mode. It is safe to run in any robot state (damping, gantry, under the
robot's own controller).

Usage (on a computer wired to the robot, with unitree_sdk2_python installed):
    python deploy/tools/capture_g1_lowstate.py <interface> [--seconds 10] [--note "hanging on gantry, damping"]

Writes experiments/hw_g1_lowstate_<UTC timestamp>/lowstate.npz (git-ignored) and summary.txt.
"""

import argparse
import datetime as dt
import pathlib
import sys
import threading
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

N_MOTORS = 35  # LowState_.motor_state array length (unitree_hg IDL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("interface", help="network interface wired to the robot, e.g. eth0")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--note", default="", help="robot state during capture (free text)")
    args = ap.parse_args()

    rows: list[tuple] = []
    lock = threading.Lock()

    def cb(m: LowState_) -> None:
        t = time.monotonic()
        imu = m.imu_state
        ms = m.motor_state
        row = (
            t,
            m.tick,
            m.mode_pr,
            m.mode_machine,
            tuple(m.version),
            tuple(imu.quaternion),
            tuple(imu.gyroscope),
            tuple(imu.accelerometer),
            tuple(imu.rpy),
            imu.temperature,
            tuple(ms[i].mode for i in range(N_MOTORS)),
            tuple(ms[i].q for i in range(N_MOTORS)),
            tuple(ms[i].dq for i in range(N_MOTORS)),
            tuple(ms[i].tau_est for i in range(N_MOTORS)),
            tuple(tuple(ms[i].temperature) for i in range(N_MOTORS)),
            tuple(ms[i].vol for i in range(N_MOTORS)),
            tuple(ms[i].motorstate for i in range(N_MOTORS)),
        )
        with lock:
            rows.append(row)

    ChannelFactoryInitialize(0, args.interface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(cb, 10)
    time.sleep(args.seconds)
    with lock:
        data = list(rows)
    if not data:
        sys.exit("no rt/lowstate messages received: check the interface and cabling")

    cols = list(zip(*data))
    arr = {
        "t_monotonic": np.array(cols[0]),
        "tick": np.array(cols[1], dtype=np.uint64),
        "mode_pr": np.array(cols[2]),
        "mode_machine": np.array(cols[3]),
        "version": np.array(cols[4]),
        "imu_quat": np.array(cols[5]),
        "imu_gyro": np.array(cols[6]),
        "imu_acc": np.array(cols[7]),
        "imu_rpy": np.array(cols[8]),
        "imu_temp": np.array(cols[9]),
        "motor_mode": np.array(cols[10]),
        "q": np.array(cols[11]),
        "dq": np.array(cols[12]),
        "tau_est": np.array(cols[13]),
        "motor_temp": np.array(cols[14]),
        "motor_vol": np.array(cols[15]),
        "motorstate": np.array(cols[16]),
    }
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = pathlib.Path(__file__).resolve().parents[2] / "experiments" / f"hw_g1_lowstate_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "lowstate.npz", note=args.note, **arr)

    dt_s = np.diff(arr["t_monotonic"])
    active = np.where(np.abs(arr["q"]).max(0) + np.abs(arr["tau_est"]).max(0) + arr["motor_temp"].max((0, 2)) > 0)[0]
    lines = [
        f"note: {args.note}",
        f"messages: {len(data)} over {args.seconds:.1f} s ({len(data) / args.seconds:.0f} Hz)",
        f"arrival interval ms: median {1e3 * np.median(dt_s):.3f}, p99 {1e3 * np.percentile(dt_s, 99):.3f}, max {1e3 * dt_s.max():.3f}",
        f"mode_machine: {sorted(set(arr['mode_machine'].tolist()))}  mode_pr: {sorted(set(arr['mode_pr'].tolist()))}",
        f"version: {sorted(set(map(tuple, arr['version'].tolist())))}",
        f"motor slots reporting: {len(active)} -> {active.tolist()}",
        f"imu quat mean: {arr['imu_quat'].mean(0).round(4).tolist()}",
        f"imu acc mean: {arr['imu_acc'].mean(0).round(3).tolist()}  std: {arr['imu_acc'].std(0).round(4).tolist()}",
        f"imu gyro mean: {arr['imu_gyro'].mean(0).round(4).tolist()}  std: {arr['imu_gyro'].std(0).round(4).tolist()}",
        f"imu rpy mean: {arr['imu_rpy'].mean(0).round(4).tolist()}",
        f"q std (active, rad): {arr['q'][:, active].std(0).round(5).tolist()}",
        f"dq std (active, rad/s): {arr['dq'][:, active].std(0).round(4).tolist()}",
        f"motor temp max (active): {arr['motor_temp'][:, active].max((0, 2)).tolist()}",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
