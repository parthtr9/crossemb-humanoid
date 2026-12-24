"""mjlab robot entities for G1 (rev_1_0) and K1 (official booster_assets model).

G1: mjlab's asset-zoo G1 (mjlab@b517e0c `asset_zoo/robots/unitree_g1`). Its kinematics and inertia are
    identical to Unitree's `g1_29dof_rev_1_0.xml` (checked in tests/test_mjlab_models.py); its collision
    primitives are the ones mjlab's G1 velocity recipe was tuned with. Actuators: mjlab's G1 constants.

K1: official booster_assets `K1_22dof.xml` (see src/xembody/robots.py). We strip its ground plane, motors
    and sensors, name its collision geoms, and add the IMU sensors and foot sites mjlab's velocity task
    expects. PD gains and armature: booster_mjlab@25b4bf95 `robots/booster_k1/k1_constants.py:195-308`.
    Effort limits: booster_deploy limits (AGENTS.md; Parth, 2026-12-22), not booster_mjlab's motor peaks.

Both robots: the same actuator delay (0-40 ms = 0-8 physics steps at 200 Hz, hold prob 0.3, the
booster_mjlab setting) and the same collision recipe (feet condim 3 / priority 1 / friction 0.6, other
geoms condim 1), so contact handling does not differ between robots.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass

import mujoco

from xembody.robots import model_path

# Phase 1 decision (docs/decisions.md): 0-40 ms actuator delay on both robots.
DELAY = dict(delay_min_lag=0, delay_max_lag=8, delay_hold_prob=0.3)
ACTION_SCALE_FACTOR = 0.25  # action scale = 0.25 * effort_limit / kp (mjlab G1 and booster K1 rule)


@dataclass(frozen=True)
class RobotSpec:
    """Robot-specific names and constants the shared velocity recipe needs."""

    name: str
    mass: float  # kg, from the compiled model
    leg_length: float  # m, hip pitch to ankle pitch (Phase 0, kinematics.Kin.leg_length)
    root_body: str  # body for self-collision subtree and pushes
    upright_body: str  # body for upright / body_ang_vel / base COM
    imu_site: str
    feet_bodies: tuple[str, str]  # subtree roots for foot contact
    foot_sites: tuple[str, str]
    foot_geoms: tuple[str, ...]
    viewer_body: str
    init_z: float


G1_LEG = 0.636
K1_LEG = 0.437


def speed_scale(robot: str) -> float:
    """sqrt(L / L_G1): command and push scaling (AGENTS.md policy conventions)."""
    return (SPECS[robot].leg_length / G1_LEG) ** 0.5


##
# G1
##


def g1_entity_cfg():
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1

    cfg = g1.get_g1_robot_cfg()
    acts = tuple(dataclasses.replace(a, **DELAY) for a in cfg.articulation.actuators)
    cfg.articulation = dataclasses.replace(cfg.articulation, actuators=acts)
    return cfg


def g1_effort_and_kp() -> dict[str, tuple[float, float]]:
    """joint regex -> (effort limit, kp), from mjlab's G1 actuator groups."""
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1

    out = {}
    for a in g1.G1_ARTICULATION.actuators:
        for n in a.target_names_expr:
            out[n] = (float(a.effort_limit), float(a.stiffness))
    return out


##
# K1
##

# booster_mjlab k1_constants.py: kp / kd / armature per motor group (gains match booster-lab).
# Effort limits: booster_deploy K1_CFG deploy limits (AGENTS.md table).
K1_GROUPS = {
    # name: (joint regex, kp, kd, armature, deploy effort limit)
    "hip_pitch": (r".*_hip_pitch_joint", 80.0, 4.0, 0.0478125, 30.0),
    "hip_roll": (r".*_hip_roll_joint", 80.0, 4.0, 0.0339552, 35.0),
    "hip_yaw": (r".*_hip_yaw_joint", 80.0, 4.0, 0.0282528, 20.0),
    "knee": (r".*_knee_pitch_joint", 80.0, 4.0, 0.095625, 40.0),
    "ankle": (r".*_ankle_(pitch|roll)_joint", 50.0, 2.0, 0.0565056, 20.0),
    "arm": (r".*(shoulder|elbow)_.*_joint", 10.0, 1.0, 0.001, 14.0),
    "head": (r"aahead_.*_joint", 4.0, 0.25, 0.001, 6.0),
}

# booster_mjlab k1_constants.py:43-58 HOME_KEYFRAME, translated to official joint names.
K1_HOME = {
    r".*_hip_pitch_joint": -0.4,
    r".*_knee_pitch_joint": 0.8,
    r".*_ankle_pitch_joint": -0.4,
    r"left_shoulder_roll_joint": -1.4,
    r"right_shoulder_roll_joint": 1.4,
    r"left_elbow_yaw_joint": -0.4,
    r"right_elbow_yaw_joint": 0.4,
}
K1_INIT_Z = 0.5125

# Foot sole site, analogous to mjlab's G1 `left_foot` site (sole of the collision pad). Official K1 foot
# collision box: pos (0.026, 0, -0.02), half-size z 0.018 -> sole at z = -0.038.
K1_SOLE = (0.026, 0.0, -0.038)


def k1_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(model_path("k1")))
    # Ground plane, motors and sensors come from mjlab / this wrapper, not the model file.
    for g in list(spec.worldbody.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)
    for a in list(spec.actuators):
        spec.delete(a)
    for s in list(spec.sensors):
        spec.delete(s)
    # Name collision geoms (visual meshes have contype=conaffinity=0); reset contact params to MuJoCo
    # defaults so both robots use the same contact model (the file's default class uses solref 0.001).
    for body in spec.bodies:
        k = 0
        for g in body.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                continue
            g.solref = [0.02, 1.0]
            g.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
            if body.name in ("left_ankle_roll_link", "right_ankle_roll_link") and g.type == mujoco.mjtGeom.mjGEOM_BOX:
                g.name = f"{body.name.split('_')[0]}_foot_collision"
            else:
                g.name = f"{body.name}_collision{k}"
                k += 1
    for side in ("left", "right"):
        spec.body(f"{side}_ankle_roll_link").add_site(name=f"{side}_foot", pos=list(K1_SOLE), size=[0.01, 0, 0])
    trunk = spec.body("trunk")
    spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_lin_acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="root_angmom", type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM, objtype=mujoco.mjtObj.mjOBJ_BODY, objname=trunk.name)
    return spec


def k1_entity_cfg():
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.utils.spec_config import CollisionCfg

    acts = tuple(
        BuiltinPositionActuatorCfg(target_names_expr=(rx,), stiffness=kp, damping=kd, effort_limit=eff, armature=arm, **DELAY)
        for rx, kp, kd, arm, eff in K1_GROUPS.values()
    )
    foot = r"^(left|right)_foot_collision$"
    collision = CollisionCfg(  # same recipe as mjlab G1 FULL_COLLISION
        geom_names_expr=(r".*_collision.*",),
        contype=1,
        conaffinity=1,
        condim={foot: 3, r".*_collision.*": 1},
        priority={foot: 1, r".*": 0},
        friction={foot: (0.6,)},
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0, 0, K1_INIT_Z), joint_pos=dict(K1_HOME), joint_vel={".*": 0.0}),
        collisions=(collision,),
        spec_fn=k1_spec,
        articulation=EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=0.9),
    )


def k1_effort_and_kp() -> dict[str, tuple[float, float]]:
    return {rx: (eff, kp) for rx, kp, kd, arm, eff in K1_GROUPS.values()}


##
# Registry
##

SPECS = {
    "g1": RobotSpec(
        name="g1", mass=33.341, leg_length=G1_LEG, root_body="pelvis", upright_body="torso_link",
        imu_site="imu_in_pelvis", feet_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
        foot_sites=("left_foot", "right_foot"),
        foot_geoms=tuple(f"{s}_foot{i}_collision" for s in ("left", "right") for i in range(1, 8)),
        viewer_body="torso_link", init_z=0.76,
    ),
    "k1": RobotSpec(
        name="k1", mass=19.666, leg_length=K1_LEG, root_body="trunk", upright_body="trunk", imu_site="imu",
        feet_bodies=("left_ankle_roll_link", "right_ankle_roll_link"), foot_sites=("left_foot", "right_foot"),
        foot_geoms=("left_foot_collision", "right_foot_collision"), viewer_body="trunk", init_z=K1_INIT_Z,
    ),
}

ENTITY_CFG = {"g1": g1_entity_cfg, "k1": k1_entity_cfg}
EFFORT_KP = {"g1": g1_effort_and_kp, "k1": k1_effort_and_kp}


def action_scale(robot: str) -> dict[str, float]:
    return {rx: ACTION_SCALE_FACTOR * eff / kp for rx, (eff, kp) in EFFORT_KP[robot]().items()}


def slot_action_scale(robot: str):
    """Action scale (rad per unit action) per slot, 0 where the robot has no joint. No env needed."""
    import re

    import numpy as np

    from xembody.joint_map import NUM_SLOTS, load

    jm = load()
    names = jm.joint_names(robot)
    slot, _, _ = jm.slot_index(robot, names)
    out = np.zeros(NUM_SLOTS)
    for j, n in enumerate(names):
        hits = [s for rx, s in action_scale(robot).items() if re.fullmatch(rx, n)]
        assert len(hits) == 1, f"{robot}/{n}: {len(hits)} action-scale groups match"
        out[slot[j]] = hits[0]
    return out


def translator_gain(src_robot: str, tgt_robot: str) -> list[float]:
    """Fixed per-slot action gain for a translator (X1r 'gain' init): a unit of source action moves a shared
    target joint by the same radians it moved the source joint. Target-only slots 0 (the source never
    trained those outputs; the residual learns them). Slots the target lacks: 1 (masked anyway)."""
    s, t = slot_action_scale(src_robot), slot_action_scale(tgt_robot)
    return [float(a / b) if a > 0 and b > 0 else (0.0 if b > 0 else 1.0) for a, b in zip(s, t)]


def entity_cfg(robot: str):
    return copy.deepcopy(ENTITY_CFG[robot]())
