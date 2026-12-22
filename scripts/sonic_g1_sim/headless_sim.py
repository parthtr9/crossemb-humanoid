"""Headless wrapper around GR00T's official MuJoCo sim loop (gear_sonic/scripts/run_sim_loop.py).

Runs the SAME simulator classes and config as run_sim_loop.py, with three additions that
replace the interactive viewer:
  * the elastic band (viewer key "9") is released when the file --release-flag appears;
  * pelvis height, band state and sim resets (their check_fall: z < 0.2 m) are logged to CSV;
  * frames are rendered offscreen (EGL) with a pelvis-tracking camera.
The loop stops when --stop-flag appears or after --max-seconds of wall time.

SIMULATION ONLY. DDS runs on the loopback interface ("sim" -> lo).
Run inside the sonic_g1 image with: /opt/gr00t/.venv_sim/bin/python headless_sim.py --out DIR
"""

from __future__ import annotations

import argparse
import csv
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--release-flag", default="/tmp/sonic_release_band")
    ap.add_argument("--stop-flag", default="/tmp/sonic_stop_sim")
    ap.add_argument("--max-seconds", type=float, default=900)
    ap.add_argument("--fps", type=float, default=20, help="0 disables rendering")
    ap.add_argument("--size", default="480x360")
    ap.add_argument("--band-drop", choices=["instant", "lower"], default="instant",
                    help="instant = documented viewer key 9; lower = lower the band 0.25 m over 2.5 s, then release")
    a = ap.parse_args()

    import mujoco
    import numpy as np

    from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
    from gear_sonic.utils.mujoco_sim.simulator_factory import SimulatorFactory, init_channel

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []  # kept in RAM; disk writes inside the real-time loop slowed the sim to 0.77x
    cfg = SimLoopConfig(enable_onscreen=False, enable_offscreen=False)  # defaults otherwise, as run_sim_loop.py
    wbc = cfg.load_wbc_yaml()
    wbc["ENV_NAME"] = cfg.env_name
    instantiate_g1_robot_model()  # same call as run_sim_loop.py (validates the robot model)
    init_channel(config=wbc)
    sim = SimulatorFactory.create_simulator(config=wbc, env_name=cfg.env_name, onscreen=False, offscreen=False,
                                            enable_image_publish=False)
    env = sim.sim_env
    m, d = env.mj_model, env.mj_data
    pelvis = m.body("pelvis").id

    w, h = (int(x) for x in a.size.split("x"))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    renderer = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis
    cam.distance, cam.elevation, cam.azimuth = 3.0, -12.0, 140.0

    log_f = open(out / "sim_log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch_s", "sim_t", "pelvis_x", "pelvis_y", "pelvis_z", "band_enabled", "reset_event"])
    state = {"frame": 0, "next_frame_t": 0.0, "next_log_t": 0.0, "resets": 0, "released_at": None,
             "lower_start": None, "last_t": 0.0}
    frame_t = []
    t_wall0 = time.time()
    orig_step = env.sim_step

    def step():
        band = env.elastic_band
        if band and band.enable and os.path.exists(a.release_flag):
            if a.band_drop == "lower":
                if state["lower_start"] is None:
                    state["lower_start"] = float(d.time)
                frac = (d.time - state["lower_start"]) / 2.5
                band.length = -0.25 * min(frac, 1.0)
                release = frac >= 1.2
            else:
                release = True
            if release:
                band.enable = False
                state["released_at"] = float(d.time)
                print(f"[headless_sim] elastic band released at sim t={d.time:.2f}s (mode {a.band_drop})", flush=True)
        orig_step()
        if d.time < state["last_t"]:  # their check_fall() reset the sim: time restarts at 0
            state["next_log_t"] = state["next_frame_t"] = 0.0
        state["last_t"] = float(d.time)
        reset = bool(getattr(env, "fall", False))
        if reset:
            state["resets"] += 1
            print(f"[headless_sim] RESET (fall) #{state['resets']} at sim t={d.time:.2f}s", flush=True)
        if d.time >= state["next_log_t"] or reset:
            p = d.xpos[pelvis]
            log.writerow([f"{time.time():.3f}", f"{d.time:.3f}", f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}",
                          int(bool(env.elastic_band and env.elastic_band.enable)), int(reset)])
            state["next_log_t"] = d.time + 0.02
        if a.fps > 0 and d.time >= state["next_frame_t"]:
            renderer.update_scene(d, cam)
            frames.append(renderer.render().copy())
            frame_t.append(time.time())
            state["frame"] += 1
            state["next_frame_t"] = d.time + 1.0 / a.fps

    env.sim_step = step

    def watchdog():
        while True:
            time.sleep(0.2)
            if os.path.exists(a.stop_flag) or time.time() - t_wall0 > a.max_seconds:
                sim._running = False
                return

    threading.Thread(target=watchdog, daemon=True).start()
    for f in (a.release_flag, a.stop_flag):
        if os.path.exists(f):
            os.remove(f)
    print("[headless_sim] running", flush=True)
    try:
        sim.start()
    finally:
        log_f.close()
        if frames:
            import imageio.v2 as imageio

            np.savetxt(out / "frame_epoch_s.txt", np.array(frame_t), fmt="%.3f")
            imageio.mimwrite(out / "sim.mp4", frames, fps=a.fps, codec="libx264", quality=7, macro_block_size=8)
        print(f"[headless_sim] done: {state['frame']} frames, {state['resets']} resets, "
              f"band released at {state['released_at']}", flush=True)


if __name__ == "__main__":
    main()
