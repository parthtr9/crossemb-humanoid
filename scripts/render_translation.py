"""Side-by-side video of velocity policies in the test simulator (CPU MuJoCo, canonical robot files).

Each panel is one robot running one ONNX policy (slot-space actor obs, as `eval_velocity_mujoco.py`).
All panels get the same command schedule, in G1 units; linear commands are scaled per robot by
sqrt(leg length) as in training. Typical use: a G1 policy on G1 next to the same policy translated onto K1.

  # 1) export a translated policy: translator run + any compatible source checkpoint (CPU, no GPU needed);
  #    a foreign policy is given as <spec.yaml>:<ckpt> (configs/policies/)
  PYTHONPATH=src python scripts/render_translation.py --export \
      --translator-run experiments/p1_x2_k1_s0 --source-ckpt experiments/p1_v1_g1_s2/model_29999.pt \
      --onnx-out experiments/videos/g1s2_on_k1.onnx

  # 2) render panels  robot:onnx[:label]
  PYTHONPATH=src python scripts/render_translation.py \
      --panel "g1:experiments/p1_v1_g1_s2/policy.onnx:G1, source policy (V1-G1 s2)" \
      --panel "k1:experiments/videos/g1s2_on_k1.onnx:K1, translated (X2 s0)" \
      --panel "k1:experiments/p1_v1_g1_s2/policy.onnx:K1, joint map only (V2)" \
      --out experiments/videos/g1s2_to_k1.mp4

Writes the .mp4 and a .json next to it (panels, schedule, per-panel tracking error and fall time).
Visualization only: the numbers in the .json are one rollout per panel, not an eval. Use
eval_velocity_mujoco.py for reported results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

POLICY_HZ = 50
FPS = 25
# (seconds, vx, vy, wz) in G1 units; vx, vy scaled per robot by speed_scale
SCHEDULE = [
    (2.0, 0.0, 0.0, 0.0),
    (4.0, 0.8, 0.0, 0.0),
    (3.0, 0.5, 0.0, 0.6),
    (3.0, 0.0, 0.3, 0.0),
    (3.0, -0.5, 0.0, 0.0),
    (3.0, 1.2, 0.0, 0.0),
    (2.0, 0.0, 0.0, 0.0),
]
ROOT_BODY = {"g1": "pelvis", "k1": "trunk"}


def export_translated(translator_run: Path, source_ckpt: str, onnx_out: Path) -> None:
    """Composite ONNX (adapters + frozen source) for `source_ckpt`, on the translator's target robot.

    Translator run.json stores its training sources as outputs/<run>/...; resolve them against experiments/.
    """
    from eval_velocity import load_policy

    meta = json.loads((translator_run / "run.json").read_text())
    robot = meta["args"]["robots"]
    translator_run, onnx_out = translator_run.resolve(), onnx_out.resolve()
    # "<spec.yaml>:<ckpt>" (foreign) or "<ckpt>": make each part absolute before changing directory
    source_ckpt = ":".join(str(Path(p).resolve()) for p in source_ckpt.split(":"))
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as t:
        os.symlink(ROOT / "experiments", Path(t) / "outputs")
        os.symlink(ROOT / "configs", Path(t) / "configs")  # foreign sources store their spec as configs/policies/...
        os.chdir(t)
        try:
            load_policy(translator_run, robot, "cpu", source_ckpt=str(source_ckpt), export_onnx=onnx_out)
        finally:
            os.chdir(cwd)
    print(f"wrote {onnx_out} ({robot} <- {source_ckpt})")


def schedule_at(t: float) -> np.ndarray:
    for dur, vx, vy, wz in SCHEDULE:
        if t < dur:
            return np.array([vx, vy, wz])
        t -= dur
    return np.zeros(3)


class Panel:
    def __init__(self, robot: str, onnx: str, label: str, delay_ms: float, size: tuple[int, int], camera: str = "same"):
        import mujoco

        from xembody.evaluation import mujoco_eval as me
        from xembody.envs import robots_mjlab as rm

        self.robot, self.label, self.onnx = robot, label, onnx
        self.policy = me.onnx_policy(onnx)
        from xembody.policies.foreign import ACTOR_DIM

        self.sim = me.TestSim(robot, me.training_params(robot), delay_ms,
                              lin_vel=getattr(self.policy, "in_dim", ACTOR_DIM) > ACTOR_DIM)
        self.sim.reset()
        self.k = rm.speed_scale(robot)
        m = self.sim.m
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, size[0])
        m.vis.global_.offheight = max(m.vis.global_.offheight, size[1])
        m.vis.headlight.ambient[:] = 0.35
        m.vis.headlight.diffuse[:] = 0.65
        self.r = mujoco.Renderer(m, size[1], size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        # "same": one camera distance for every robot (true relative size); "leg": scaled by leg length
        self.cam.distance = 5.0 * (rm.SPECS[robot].leg_length if camera == "leg" else rm.G1_LEG)
        self.cam.azimuth, self.cam.elevation = 135.0, -15.0
        self.root_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ROOT_BODY[robot])
        self.look = self.sim.d.xpos[self.root_id].copy()
        self.fell_at, self.err, self.n = None, 0.0, 0
        self.leg = rm.SPECS[robot].leg_length

    def cmd(self, c_g1: np.ndarray) -> np.ndarray:
        return np.array([c_g1[0] * self.k, c_g1[1] * self.k, c_g1[2]])

    def step(self, c_g1: np.ndarray, t: float) -> None:
        if self.fell_at is not None:
            return
        c = self.cmd(c_g1)
        self.sim.step(self.policy(self.sim.obs(c)))
        if self.sim.fallen():
            self.fell_at = t
            return
        v, _ = self.sim.root_vel_b()
        self.err += np.linalg.norm(v[:2] - c[:2]) / self.k
        self.n += 1

    def frame(self, c_g1: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        p = self.sim.d.xpos[self.root_id]
        self.look = 0.9 * self.look + 0.1 * p
        self.cam.lookat[:] = [self.look[0], self.look[1], 0.9 * self.leg]
        self.r.update_scene(self.sim.d, self.cam)
        im = Image.fromarray(self.r.render().copy())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 34], fill=(0, 0, 0))
        dr.text((6, 3), self.label, fill=(255, 255, 255))
        c = self.cmd(c_g1)
        v, _ = self.sim.root_vel_b()
        dr.text((6, 18), f"cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}   vel vx {v[0]:+.2f} vy {v[1]:+.2f}",
                fill=(200, 200, 200))
        if self.fell_at is not None:
            dr.text((6, 40), f"FELL at {self.fell_at:.1f} s", fill=(255, 60, 60))
        return np.asarray(im)

    def summary(self) -> dict:
        return {"robot": self.robot, "label": self.label, "onnx": self.onnx, "fell_at_s": self.fell_at,
                "lin_err_while_up": (self.err / self.n) if self.n else None}


def render(panels_spec: list[str], out: Path, delay_ms: float, size: tuple[int, int], camera: str = "same") -> None:
    import imageio.v2 as imageio

    panels = []
    for s in panels_spec:
        robot, onnx, *lab = s.split(":", 2)
        panels.append(Panel(robot, onnx, lab[0] if lab else f"{robot}: {Path(onnx).name}", delay_ms, size, camera))
    total = sum(d for d, *_ in SCHEDULE)
    steps = int(total * POLICY_HZ)
    every = POLICY_HZ // FPS
    out.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(out), fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    for i in range(steps):
        t = i / POLICY_HZ
        c = schedule_at(t)
        for p in panels:
            p.step(c, t)
        if i % every == 0:
            w.append_data(np.concatenate([p.frame(c) for p in panels], axis=1))
    w.close()
    meta = {"video": str(out), "delay_ms": delay_ms, "camera": camera, "schedule_g1_units": SCHEDULE, "seconds": total,
            "command": " ".join(sys.argv), "panels": [p.summary() for p in panels],
            "note": "one rollout per panel; visualization, not an eval"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    for p in meta["panels"]:
        print(json.dumps(p))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="export a translated ONNX, then exit")
    ap.add_argument("--translator-run")
    ap.add_argument("--source-ckpt")
    ap.add_argument("--onnx-out")
    ap.add_argument("--panel", action="append", default=[], help="robot:onnx[:label]; repeat")
    ap.add_argument("--out", default="experiments/videos/translation.mp4")
    ap.add_argument("--delay-ms", type=float, default=20.0)
    ap.add_argument("--size", default="480x480")
    ap.add_argument("--camera", choices=["same", "leg"], default="same",
                    help="same: one camera distance (true relative size); leg: scaled by leg length")
    a = ap.parse_args()
    if a.export:
        assert a.translator_run and a.source_ckpt and a.onnx_out, "--export needs --translator-run --source-ckpt --onnx-out"
        export_translated(Path(a.translator_run), a.source_ckpt, Path(a.onnx_out))
        return
    assert a.panel, "give at least one --panel"
    wh = tuple(int(x) for x in a.size.split("x"))
    render(a.panel, Path(a.out), a.delay_ms, wh, a.camera)


if __name__ == "__main__":
    main()
