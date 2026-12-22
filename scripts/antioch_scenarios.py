"""Antioch scenarios. Heavy imports stay inside functions so local collect works."""

from __future__ import annotations

import antioch


@antioch.scenario(config=None, tags=["smoke"], service="sim", profile="sim")
def gpu_smoke(run: antioch.ScenarioRun, nworld: int = antioch.param(4096, ge=1), nsteps: int = antioch.param(500, ge=1), replica: int = antioch.param(0, ge=0)) -> None:
    """`replica` only separates runs so each lands on its own session/GPU.

    Step G1 and K1 in MuJoCo-Warp on the session GPU; check state stays finite with contacts."""
    import json
    import subprocess
    import sys

    sys.path.insert(0, "/workspace/project/src")
    from xembody.smoke import run as smoke_run

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,uuid", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    run.add_result("nvidia_smi", smi)
    res = smoke_run(nworld=nworld, nsteps=nsteps)
    run.add_result("gpu_name", res.get("gpu_name", "none"))
    run.add_result("capability", str(res.get("capability")))
    run.add_result("torch_version", res.get("torch_version", "none"))
    run.check("cuda_device", res["device"].startswith("cuda"))
    run.check("torch_matmul_finite", bool(res.get("torch_matmul_finite")))
    for robot, r in res["robots"].items():
        run.check(f"{robot}_finite", r["finite"])
        run.check(f"{robot}_contacts", r["contacts"] > 0)
        run.add_result(f"{robot}_world_steps_per_s", r["world_steps_per_s"])
        run.add_result(f"{robot}_root_z_mean", r["root_z_mean"])
    print(json.dumps(res, indent=2))
