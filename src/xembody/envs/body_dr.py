"""V5 body randomization: size, mass and torque limits per world, with a descriptor that reports them.

Phase 1 plan, method V5 (= V3 plus randomized body size, mass and torque):
- size:   one uniform scale s ~ U(0.9, 1.1) per world on every non-root body's `body_pos`
          (link offsets), so all limbs and the leg length scale together. Geoms and meshes are not
          resized; only the kinematic chain is.
- mass:   mjlab `dr.pseudo_inertia` alpha in (ln 0.8 / 2, ln 1.2 / 2): mass and inertia of each body
          scale together by e^(2 alpha) in (0.8, 1.2).
- torque: mjlab `dr.effort_limits` scale (0.8, 1.2) per actuator (actuator_forcerange).
All are sampled once per world at startup, like the other mjlab DR terms (pd_gains).
The world's default root height is scaled by s, so `reset_base` starts it on the ground.

`body_descriptor_dr` reads the sampled per-world model, so the actor sees the body it controls.
With no randomization it equals the constant `slot_terms.body_descriptor` (tested).
"""

from __future__ import annotations

import math

import torch

from xembody.envs import robots_mjlab as rm
from xembody.envs import slot_terms as st
from xembody.joint_map import NUM_SLOTS

SIZE_RANGE = (0.9, 1.1)
MASS_RANGE = (0.8, 1.2)
EFFORT_RANGE = (0.8, 1.2)
SIZE_ATTR = "_xembody_size"


def _size(env) -> torch.Tensor:
    if not hasattr(env, SIZE_ATTR):
        setattr(env, SIZE_ATTR, torch.ones(env.num_envs, device=env.device))
    return getattr(env, SIZE_ATTR)


def _robot_body_gids(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Global body ids of the robot: (all bodies, non-root bodies)."""
    asset = env.scene["robot"]
    gids = torch.as_tensor(asset.indexing.body_ids, device=env.device, dtype=torch.long).flatten()
    return gids, gids[1:]


def _joint_ctrl_ids(env) -> torch.Tensor:
    """Global actuator ctrl id for each robot joint (asset joint order)."""
    asset = env.scene["robot"]
    out = torch.full((len(asset.joint_names),), -1, dtype=torch.long, device=env.device)
    for act in asset.actuators:
        out[act.target_ids.to(env.device).long()] = act.global_ctrl_ids.to(env.device).long()
    assert (out >= 0).all(), "joint without an actuator"
    return out


def _make_body_size():
    from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

    @requires_model_fields("body_pos", recompute=RecomputeLevel.set_const_0)
    def body_size(env, env_ids, scale_range=SIZE_RANGE):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = env_ids.to(env.device).long()
        s = torch.empty(len(env_ids), device=env.device).uniform_(*scale_range)
        _size(env)[env_ids] = s
        _, child = _robot_body_gids(env)
        default = env.sim.get_default_field("body_pos")[child]  # (nb, 3)
        env.sim.model.body_pos[env_ids[:, None], child] = default[None] * s[:, None, None]
        # start scaled robots on the ground: reset_base samples around each world's default root state
        drs = env.scene["robot"].data.default_root_state
        if not hasattr(env, "_xembody_root_z0"):
            env._xembody_root_z0 = drs[:, 2].clone()
        drs[env_ids, 2] = env._xembody_root_z0[env_ids] * s

    return body_size


def _make_body_mass():
    """dr.pseudo_inertia on bodies with mass > 0 only (K1's camera frames are massless; pseudo-inertia
    of a zero-mass body is NaN)."""
    from mjlab.envs.mdp import dr
    from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    @requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
    def body_mass(env, env_ids, alpha_range):
        key = "_xembody_massive_cfg"
        if not hasattr(env, key):
            asset = env.scene["robot"]
            d = env.sim.get_default_field("body_mass")
            gids = torch.as_tensor(asset.indexing.body_ids).flatten().tolist()
            names = [n for n, g in zip(asset.body_names, gids) if float(d[g]) > 0]
            cfg = SceneEntityCfg("robot", body_names=tuple(names), preserve_order=True)
            cfg.resolve(env.scene)
            setattr(env, key, cfg)
        dr.pseudo_inertia(env, env_ids, alpha_range=alpha_range, asset_cfg=getattr(env, key))

    return body_mass


def body_descriptor_dr(env, robot: str) -> torch.Tensor:
    """[total mass / M_G1, leg length / L_G1, 31 slot effort limits / 100] from the per-world model."""
    idx = st._idx(env, robot)
    key = "_xembody_dr_ids"
    if not hasattr(env, key):
        setattr(env, key, (_robot_body_gids(env)[0], _joint_ctrl_ids(env)))
    gids, ctrl = getattr(env, key)
    m = env.sim.model
    mass = m.body_mass[:, gids].sum(-1) if m.body_mass.ndim == 2 else m.body_mass[gids].sum().expand(env.num_envs)
    fr = m.actuator_forcerange
    eff = fr[:, ctrl, 1] if fr.ndim == 3 else fr[ctrl, 1].expand(env.num_envs, -1)
    eff_slots = torch.zeros(env.num_envs, NUM_SLOTS, device=env.device)
    eff_slots[:, idx.slot] = eff
    spec = rm.SPECS[robot]
    leg = spec.leg_length * _size(env) / rm.G1_LEG
    return torch.cat([(mass / st.G1_MASS)[:, None], leg[:, None], eff_slots / 100.0], dim=-1)


def add_body_dr(cfg, robot: str) -> None:
    """Add V5 randomization to a velocity cfg and switch the actor descriptor to the per-world one."""
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationTermCfg as Obs
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.envs.mdp import dr

    ev = cfg.events
    ev["body_size"] = EventTermCfg(mode="startup", func=_make_body_size(), params={})
    ev["body_mass"] = EventTermCfg(
        mode="startup", func=_make_body_mass(),
        params={"alpha_range": tuple(0.5 * math.log(v) for v in MASS_RANGE)})
    ev["effort_limits"] = EventTermCfg(
        mode="startup", func=dr.effort_limits,
        params={"effort_limit_range": EFFORT_RANGE, "operation": "scale",
                "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",))})
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        if "body_descriptor" in terms:
            terms["body_descriptor"] = Obs(func=body_descriptor_dr, params={"robot": robot})
