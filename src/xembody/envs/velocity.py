"""Shared flat-ground velocity task for G1 and K1 (Phase 1).

Built on mjlab@b517e0c `make_velocity_env_cfg()` with the G1 flat settings
(`tasks/velocity/config/g1/env_cfgs.py` unitree_g1_flat_env_cfg), and one recipe for both robots:
see docs/decisions.md "2026-12-22 (Phase 1)". Robot-specific parts are names, the entity, the action
scale rule (0.25 * effort / kp) and leg-length scaling of commands, pushes and foot heights.
"""

from __future__ import annotations

import math
import re

from xembody.envs import robots_mjlab as rm
from xembody.envs import slot_terms as st
from xembody.joint_map import load as load_joint_map

# G1 commands (Phase 1 plan). K1 linear ranges are multiplied by sqrt(L_K1 / L_G1); yaw rate unscaled.
G1_LIN_X = (-1.0, 1.5)
G1_LIN_Y = (-0.5, 0.5)
ANG_Z = (-1.0, 1.0)

# mjlab G1 posture stds (env_cfgs.py:107-145), keyed by slot role; K1 joints get the std of the G1
# joint in the same slot. Head (K1 only) uses the waist_yaw values.
_G1_STD_WALK = {"hip_pitch": 0.3, "hip_roll": 0.15, "hip_yaw": 0.15, "knee": 0.35, "ankle_pitch": 0.25,
                "ankle_roll": 0.1, "waist_yaw": 0.2, "waist_roll": 0.08, "waist_pitch": 0.1,
                "shoulder_pitch": 0.15, "shoulder_roll": 0.15, "shoulder_twist": 0.1, "elbow": 0.15,
                "wrist": 0.3, "head": 0.2}
_G1_STD_RUN = {"hip_pitch": 0.5, "hip_roll": 0.2, "hip_yaw": 0.2, "knee": 0.6, "ankle_pitch": 0.35,
               "ankle_roll": 0.15, "waist_yaw": 0.3, "waist_roll": 0.08, "waist_pitch": 0.2,
               "shoulder_pitch": 0.5, "shoulder_roll": 0.2, "shoulder_twist": 0.15, "elbow": 0.35,
               "wrist": 0.3, "head": 0.3}


def _role(slot_name: str) -> str:
    s = re.sub(r"^(left|right)_", "", slot_name)
    if s.startswith("wrist"):
        return "wrist"
    if s.startswith("head"):
        return "head"
    return s


def _posture_stds(robot: str) -> tuple[dict, dict]:
    jm = load_joint_map()
    names = jm.joint_names(robot)
    slot, _, _ = jm.slot_index(robot, names)
    walk = {re.escape(n): _G1_STD_WALK[_role(jm.slots[s])] for n, s in zip(names, slot)}
    run = {re.escape(n): _G1_STD_RUN[_role(jm.slots[s])] for n, s in zip(names, slot)}
    return walk, run


def actor_terms(robot: str, noisy: bool, lin_vel: bool = False):
    """Actor observation (AGENTS.md actor inputs). 166 dims; +3 (true lin vel, sim-only) with `lin_vel`, used only
    by translators whose source policy needs it."""
    from mjlab.managers.observation_manager import ObservationTermCfg as Obs
    from mjlab.tasks.velocity import mdp
    from mjlab.utils.noise import UniformNoiseCfg as Unoise

    n = (lambda v: v) if noisy else (lambda v: 0.0)
    terms = {
        "base_ang_vel": Obs(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                            noise=Unoise(n_min=-0.2, n_max=0.2) if noisy else None),
        "projected_gravity": Obs(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05) if noisy else None),
        "joint_pos": Obs(func=st.slot_joint_pos, params={"robot": robot, "noise": n(0.01), "biased": noisy}),
        "joint_vel": Obs(func=st.slot_joint_vel, params={"robot": robot, "noise": n(1.5)}),
        "actions": Obs(func=st.slot_last_action, params={"robot": robot}),
        "command": Obs(func=st.scaled_command, params={"robot": robot}),
        "joint_mask": Obs(func=st.slot_mask, params={"robot": robot}),
        "body_descriptor": Obs(func=st.body_descriptor, params={"robot": robot}),
    }
    if lin_vel:  # last, so the first 166 dims keep our layout
        terms["lin_vel"] = Obs(func=st.scaled_lin_vel, params={"robot": robot, "noise": n(0.5)})
    return terms


def make_cfg(robot: str, play: bool = False, body_dr: bool = False, actor_lin_vel: bool = False):
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.envs.mdp import dr
    from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
    from mjlab.tasks.velocity import mdp
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

    spec = rm.SPECS[robot]
    k = rm.speed_scale(robot)  # sqrt(L / L_G1)
    lr = spec.leg_length / rm.G1_LEG  # length ratio
    cfg = make_velocity_env_cfg()

    # --- flat ground (mjlab unitree_g1_flat_env_cfg) ---
    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "terrain_scan")
    cfg.terminations.pop("out_of_terrain_bounds", None)
    # Reset worlds whose physics state went NaN/Inf (constraint-buffer overflow after a violent collapse) instead
    # of crashing PPO. Counts as a failure (time_out False), so eval scores it as a fall. Inert when no NaN occurs.
    from mjlab.envs.mdp.terminations import nan_detection
    from mjlab.managers.termination_manager import TerminationTermCfg

    cfg.terminations["nan_detection"] = TerminationTermCfg(func=nan_detection)
    cfg.curriculum = {}  # no terrain or command curriculum (iteration-keyed; differs single vs joint)

    # --- robot ---
    cfg.scene.entities = {"robot": rm.entity_cfg(robot)}
    for s in cfg.scene.sensors:
        if s.name == "foot_height_scan":
            assert isinstance(s, TerrainHeightSensorCfg)
            s.frame = tuple(ObjRef(type="site", name=n, entity="robot") for n in spec.foot_sites)
            s.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="subtree", pattern=rf"^({'|'.join(spec.feet_bodies)})$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"), reduce="netforce", num_slots=1, track_air_time=True,
    )
    selfc = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern=spec.root_body, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=spec.root_body, entity="robot"),
        fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (feet, selfc)
    cfg.viewer.body_name = spec.viewer_body

    # --- observations (slot space) ---
    critic = {
        **actor_terms(robot, noisy=False),
        "base_lin_vel": Obs(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
        "foot_height": Obs(func=mdp.foot_height, params={"sensor_name": "foot_height_scan"}),
        "foot_air_time": Obs(func=mdp.foot_air_time, params={"sensor_name": "feet_ground_contact"}),
        "foot_contact": Obs(func=mdp.foot_contact, params={"sensor_name": "feet_ground_contact"}),
        "foot_contact_forces": Obs(func=mdp.foot_contact_forces, params={"sensor_name": "feet_ground_contact"}),
    }
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor_terms(robot, noisy=not play, lin_vel=actor_lin_vel), concatenate_terms=True,
                                     enable_corruption=not play),
        # Critic-only sanitize: contact-buffer overflow can make foot_contact_forces NaN while qpos stays finite
        # (nan_detection cannot see it). Zeroes only non-finite entries; the actor and eval are unaffected.
        "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False,
                                      nan_policy="sanitize"),
        # Not policy inputs: read by the masked policy, the multi-robot wrapper and V4 routing.
        "slot_mask": ObservationGroupCfg(terms={"m": Obs(func=st.slot_mask, params={"robot": robot})},
                                         concatenate_terms=True, enable_corruption=False),
        "robot_id": ObservationGroupCfg(terms={"id": Obs(func=st.robot_onehot, params={"robot": robot})},
                                        concatenate_terms=True, enable_corruption=False),
    }

    # --- action (31 slots) ---
    cfg.actions = {"joint_pos": st.SlotJointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=rm.action_scale(robot), use_default_offset=True,
        robot=robot)}

    # --- commands: fixed ranges, linear scaled by sqrt(L) ---
    tw = cfg.commands["twist"]
    assert isinstance(tw, UniformVelocityCommandCfg)
    tw.ranges.lin_vel_x = tuple(v * k for v in G1_LIN_X)
    tw.ranges.lin_vel_y = tuple(v * k for v in G1_LIN_Y)
    tw.ranges.ang_vel_z = ANG_Z
    tw.viz.z_offset = 1.15 * lr

    # --- events / domain randomization (identical recipe; lengths scaled) ---
    ev = cfg.events
    ev["foot_friction"].params["asset_cfg"].geom_names = spec.foot_geoms
    ev["base_com"].params["asset_cfg"].body_names = (spec.upright_body,)
    ev["base_com"].params["ranges"] = {0: (-0.025 * lr, 0.025 * lr), 1: (-0.025 * lr, 0.025 * lr), 2: (-0.03 * lr, 0.03 * lr)}
    pr = ev["push_robot"].params["velocity_range"]
    for ax in ("x", "y", "z"):
        pr[ax] = tuple(v * k for v in pr[ax])
    ev["pd_gains"] = EventTermCfg(
        mode="startup", func=dr.pd_gains,
        params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "operation": "scale",
                "kp_range": (0.8, 1.2), "kd_range": (0.8, 1.2)})
    ev["reset_base"].params["pose_range"]["z"] = (0.01 * lr, 0.05 * lr)

    # --- rewards: mjlab base recipe with G1 weights ---
    rw = cfg.rewards
    walk, run = _posture_stds(robot)
    rw["pose"].params["std_standing"] = {".*": 0.05}
    rw["pose"].params["std_walking"] = walk
    rw["pose"].params["std_running"] = run
    rw["pose"].params["running_threshold"] = 1.5 * k
    rw["upright"].params["asset_cfg"].body_names = (spec.upright_body,)
    rw["body_ang_vel"].params["asset_cfg"].body_names = (spec.upright_body,)
    for name in ("foot_clearance", "foot_slip"):
        rw[name].params["asset_cfg"].site_names = spec.foot_sites
    for name in ("foot_clearance", "foot_swing_height"):
        rw[name].params["target_height"] = 0.1 * lr
    rw["body_ang_vel"].weight = -0.05
    rw["angular_momentum"].weight = -0.02
    rw["air_time"].weight = 0.0
    rw["self_collisions"] = RewardTermCfg(func=mdp.self_collision_cost, weight=-1.0,
                                          params={"sensor_name": "self_collision", "force_threshold": 10.0})

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.events.pop("push_robot", None)
    if body_dr:  # V5
        from xembody.envs.body_dr import add_body_dr

        add_body_dr(cfg, robot)
    return cfg


def make_env(robot: str, num_envs: int, device: str, seed: int, play: bool = False, render: bool = False,
             body_dr: bool = False, actor_lin_vel: bool = False):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = make_cfg(robot, play=play, body_dr=body_dr, actor_lin_vel=actor_lin_vel)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array" if render else None)
