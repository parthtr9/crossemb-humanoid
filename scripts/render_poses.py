"""Render G1 and K1 side by side in the 5 reference poses.

Poses come from configs/reference_poses.yaml (slot space) and go through
xembody.joint_map.from_slots, so the renders show what the map produces.
Each robot is posed with the root at its own height so the lowest sole touches
z=0. Camera distance is scaled by leg length so both robots fill the frame alike.

Run: uv run python scripts/render_poses.py [--out experiments/phase0_renders]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xembody.joint_map import load as load_map  # noqa: E402
from xembody.kinematics import SIDES, Kin, angle_deg  # noqa: E402

VIEWS = {"front": (180.0, -10.0), "side": (90.0, -10.0), "three_quarter": (135.0, -20.0)}


def load_poses() -> dict[str, np.ndarray]:
    jm = load_map()
    cfg = yaml.safe_load(open(ROOT / "configs/reference_poses.yaml"))["poses"]
    out = {}
    for name, d in cfg.items():
        s = np.zeros(len(jm.slots))
        for k, v in d.items():
            s[jm.slots.index(k)] = v
        out[name] = s
    return out


def pose_robot(kin: Kin, q: np.ndarray) -> None:
    """Set joints, then lift the root so the lowest sole point is at z=0."""
    import mujoco

    kin.set_q(q)
    z = min(kin.sole(s)[2] for s in SIDES)
    kin.data.qpos[2] = -z
    mujoco.mj_forward(kin.model, kin.data)


def compare(g1: Kin, k1: Kin) -> dict:
    out = {}
    for s in SIDES:
        ag, ak = g1.arm_vectors(s), k1.arm_vectors(s)
        fg, fk = g1.foot_vectors(s), k1.foot_vectors(s)
        out[s] = {"hand_dir": angle_deg(ag[2], ak[2]), "upper_arm": angle_deg(ag[0], ak[0]), "forearm": angle_deg(ag[1], ak[1]),
                  "hip_sole_dir": angle_deg(fg[0], fk[0]), "foot_fwd": angle_deg(fg[1], fk[1]), "foot_up": angle_deg(fg[2], fk[2])}
    return out


def render(kin: Kin, view: str, size=(360, 400)) -> np.ndarray:
    import mujoco

    m, d = kin.model, kin.data
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, size[0]), max(m.vis.global_.offheight, size[1])
    m.vis.headlight.ambient[:] = 0.35  # same lighting for both robots (G1 xml ships no lights)
    m.vis.headlight.diffuse[:] = 0.65
    r = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ll = kin.leg_length()
    root = d.xpos[kin.bid({"g1": "pelvis", "k1": "trunk"}[kin.robot])]
    cam.lookat[:] = [root[0], root[1], 1.05 * ll]
    cam.distance = 4.6 * ll
    cam.azimuth, cam.elevation = VIEWS[view]
    r.update_scene(d, cam)
    img = r.render().copy()
    r.close()
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 20], fill=(0, 0, 0))
    dr.text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "experiments/phase0_renders"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jm = load_map()
    g1, k1 = Kin.load("g1"), Kin.load("k1")
    rows, metrics = [], {}
    for i, (name, s) in enumerate(load_poses().items(), 1):
        qg, qk = jm.from_slots(s, "g1"), jm.from_slots(s, "k1")
        clipped = {"g1": bool(np.any(jm.to_slots(qg, "g1")[jm.mask("g1")] != s[jm.mask("g1")])),
                   "k1": bool(np.any(np.abs(jm.to_slots(qk, "k1")[jm.mask("k1")] - s[jm.mask("k1")]) > 1e-9))}
        pose_robot(g1, qg)
        pose_robot(k1, qk)
        metrics[name] = {"clipped": clipped, "deg": compare(g1, k1)}
        tiles = []
        for v in ("front", "side", "three_quarter"):
            tiles += [label(render(g1, v), f"G1 {v}"), label(render(k1, v), f"K1 {v}")]
        row = np.concatenate(tiles, axis=1)
        from PIL import ImageDraw

        im = Image.fromarray(row)
        bar = Image.new("RGB", (im.width, 24), (30, 30, 30))
        ImageDraw.Draw(bar).text((6, 6), f"pose {i}: {name}   (camera distance scaled by leg length: G1 0.636 m, K1 0.437 m)", fill=(255, 255, 0))
        full = Image.new("RGB", (im.width, im.height + 24))
        full.paste(bar, (0, 0))
        full.paste(im, (0, 24))
        full.save(out / f"pose{i}.png")
        rows.append(np.asarray(full))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out / "contact_sheet.png")
    (out / "pose_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for n, mtr in metrics.items():
        worst = {k: max(mtr["deg"][s][k] for s in SIDES) for k in mtr["deg"]["left"]}
        print(n, "clipped", mtr["clipped"], {k: round(v, 1) for k, v in worst.items()})


if __name__ == "__main__":
    main()
