"""Paths and loaders for the official robot models.

Canonical models (AGENTS.md "Repos and official robot models beat this file"):
  G1: unitreerobotics/unitree_ros  robots/g1_description/g1_29dof_rev_1_0.xml  (our unit: mode_machine 5)
  K1: BoosterRobotics/booster_assets  robots/K1/K1_22dof.xml  (serial ankles)
Commits are pinned in docs/versions.md.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_RELPATHS = {
    "g1": ("unitree_ros", "robots/g1_description/g1_29dof_rev_1_0.xml"),
    "k1": ("booster_assets", "robots/K1/K1_22dof.xml"),
}


def third_party_dir() -> Path:
    env = os.environ.get("XEMBODY_THIRD_PARTY")
    return Path(env) if env else REPO_ROOT / "third_party"


def model_path(robot: str) -> Path:
    repo, rel = MODEL_RELPATHS[robot]
    path = third_party_dir() / repo / rel
    if not path.exists():
        raise FileNotFoundError(f"{robot} model not found at {path}")
    return path


def load_model(robot: str, add_floor: bool = True):
    """Load the MjModel. Adds a ground plane if the file has none."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(model_path(robot)))
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms)
    if add_floor and not has_plane:
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.8, 0.8, 0.8, 1]
        )
    return spec.compile()
