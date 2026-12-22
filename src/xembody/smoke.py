"""Simulator smoke test: step both robots in MuJoCo-Warp on one device.

Zero torque, so the robots fall passively. This checks the simulator, not
throughput or control. Run: python -m xembody.smoke --nworld 4096
"""

from __future__ import annotations

import argparse
import json
import time


def run(nworld: int = 4096, nsteps: int = 500, device: str | None = None) -> dict:
    import mujoco
    import mujoco_warp as mjw
    import numpy as np
    import warp as wp

    from xembody.robots import load_model

    wp.init()
    dev = device or ("cuda:0" if wp.get_cuda_device_count() > 0 else "cpu")
    out: dict = {"device": dev, "nworld": nworld, "nsteps": nsteps, "robots": {}}
    if dev.startswith("cuda"):
        import torch

        out["gpu_name"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        a = torch.randn(4096, 4096, device="cuda")
        out["torch_matmul_finite"] = bool(torch.isfinite(a @ a).all().item())
        out["torch_version"] = torch.__version__
    out["mujoco_version"] = mujoco.__version__
    out["warp_version"] = wp.config.version

    for robot in ("g1", "k1"):
        m = load_model(robot)
        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        with wp.ScopedDevice(dev):
            mw = mjw.put_model(m)
            dw = mjw.put_data(m, d, nworld=nworld, nconmax=64, njmax=256)
            mjw.step(mw, dw)  # compile
            wp.synchronize()
            t0 = time.perf_counter()
            for _ in range(nsteps):
                mjw.step(mw, dw)
            wp.synchronize()
            dt = time.perf_counter() - t0
            qpos = dw.qpos.numpy()
            ncon = int(dw.nacon.numpy()[0]) if hasattr(dw, "nacon") else -1
        res = {
            "nq": m.nq,
            "nu": m.nu,
            "timestep": m.opt.timestep,
            "finite": bool(np.isfinite(qpos).all()),
            "root_z_mean": float(qpos[:, 2].mean()),
            "contacts": ncon,
            "world_steps_per_s": nworld * nsteps / dt,
        }
        out["robots"][robot] = res
    out["ok"] = all(r["finite"] and r["contacts"] > 0 for r in out["robots"].values())
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nworld", type=int, default=4096)
    p.add_argument("--nsteps", type=int, default=500)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    print(json.dumps(run(a.nworld, a.nsteps, a.device), indent=2))


if __name__ == "__main__":
    main()
