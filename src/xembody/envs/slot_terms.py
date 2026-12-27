"""Slot-space observation and action terms (31 slots, G1 joint-angle convention).

All joint-name resolution goes through `xembody.joint_map` (`JointMap.slot_index`); this module only
turns the result into index tensors for the simulator's joint order.

Conventions (AGENTS.md "Policy conventions"; docs/decisions.md Phase 1):
- joint obs are relative to the robot's default pose, mapped as  slot = sign * (q - q_default);
  masked slots are exactly 0 (noise is added per real joint, never to masked slots);
- actions are 31 normalized offsets: q_target_j = q_default_j + scale_j * sign_j * a[slot_j];
  masked action dims are zeroed by the VecEnv wrapper before they reach the env (xembody.envs.wrappers),
  so they never affect the robot, the action-rate penalty or the previous-action observation;
- command is divided by the robot's speed scale sqrt(L / L_G1);
- body descriptor: [mass / M_G1, leg length / L_G1] + per-slot effort limit / 100 Nm (masked slots 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from xembody.envs import robots_mjlab as rm
from xembody.joint_map import NUM_SLOTS, load as load_joint_map

G1_MASS = rm.SPECS["g1"].mass


@lru_cache(maxsize=None)
def _maps(robot: str, joint_names: tuple[str, ...]):
    """numpy (slot index, sign) per simulator joint, plus per-joint effort limit."""
    jm = load_joint_map()
    slot, sign, _ = jm.slot_index(robot, list(joint_names))
    effort = np.zeros(len(joint_names))
    import re

    for rx, (eff, _kp) in rm.EFFORT_KP[robot]().items():
        for i, n in enumerate(joint_names):
            if re.fullmatch(rx, n):
                effort[i] = eff
    assert (effort > 0).all(), f"{robot}: joints without an effort limit: {[n for n, e in zip(joint_names, effort) if e <= 0]}"
    mask = jm.mask(robot)
    return slot, sign, effort, mask


class _Idx:
    """Per-env-instance index tensors (cached on the env object)."""

    def __init__(self, env, robot: str):
        asset = env.scene["robot"]
        names = tuple(asset.joint_names)
        slot, sign, effort, mask = _maps(robot, names)
        dev = env.device
        self.slot = torch.as_tensor(slot, device=dev, dtype=torch.long)
        self.sign = torch.as_tensor(sign, device=dev, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, device=dev, dtype=torch.float32)
        eff_slots = np.zeros(NUM_SLOTS)
        eff_slots[slot] = effort
        spec = rm.SPECS[robot]
        self.descriptor = torch.as_tensor(
            np.concatenate([[spec.mass / G1_MASS, spec.leg_length / rm.G1_LEG], eff_slots / 100.0]),
            device=dev,
            dtype=torch.float32,
        )
        self.speed = rm.speed_scale(robot)


def _idx(env, robot: str) -> _Idx:
    key = f"_xembody_idx_{robot}"
    if not hasattr(env, key):
        setattr(env, key, _Idx(env, robot))
    return getattr(env, key)


def _scatter(vals: torch.Tensor, ix: _Idx) -> torch.Tensor:
    out = torch.zeros(vals.shape[0], NUM_SLOTS, device=vals.device, dtype=vals.dtype)
    out[:, ix.slot] = vals * ix.sign
    return out


def _noise(x: torch.Tensor, n: float) -> torch.Tensor:
    return x + (torch.rand_like(x) * 2 - 1) * n if n > 0 else x


##
# Observation terms. `noise` is uniform U(-n, n), applied per real joint before scattering.
##


def slot_joint_pos(env, robot: str, noise: float = 0.0, biased: bool = False) -> torch.Tensor:
    a = env.scene["robot"]
    q = a.data.joint_pos_biased if biased else a.data.joint_pos
    return _scatter(_noise(q - a.data.default_joint_pos, noise), _idx(env, robot))


def slot_joint_vel(env, robot: str, noise: float = 0.0) -> torch.Tensor:
    a = env.scene["robot"]
    return _scatter(_noise(a.data.joint_vel - a.data.default_joint_vel, noise), _idx(env, robot))


def slot_last_action(env, robot: str) -> torch.Tensor:
    return env.action_manager.action * _idx(env, robot).mask


def scaled_command(env, robot: str, command_name: str = "twist") -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    s = _idx(env, robot).speed
    return torch.cat([c[:, :2] / s, c[:, 2:]], dim=-1)


def scaled_lin_vel(env, robot: str, noise: float = 0.0) -> torch.Tensor:
    """True body linear velocity (IMU site frame) / speed_scale. Sim-only: actor obs only for translators whose
    source policy needs it (policies/foreign.py); our own policies never see it."""
    from mjlab.tasks.velocity import mdp

    v = _noise(mdp.builtin_sensor(env, sensor_name="robot/imu_lin_vel"), noise)
    return v / _idx(env, robot).speed


def slot_mask(env, robot: str) -> torch.Tensor:
    m = _idx(env, robot).mask
    return m.expand(env.num_envs, -1)


def body_descriptor(env, robot: str) -> torch.Tensor:
    d = _idx(env, robot).descriptor
    return d.expand(env.num_envs, -1)


def robot_onehot(env, robot: str) -> torch.Tensor:
    v = torch.zeros(env.num_envs, 2, device=env.device)
    v[:, ["g1", "k1"].index(robot)] = 1.0
    return v


##
# Action term.
##


def _make_action_classes():
    from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

    @dataclass(kw_only=True)
    class SlotJointPositionActionCfg(JointPositionActionCfg):
        robot: str = "g1"

        def build(self, env):
            return SlotJointPositionAction(self, env)

    class SlotJointPositionAction(JointPositionAction):
        """31-slot action -> this robot's joint position targets."""

        def __init__(self, cfg, env):
            super().__init__(cfg=cfg, env=env)
            slot, sign, _, _ = _maps(cfg.robot, tuple(self._target_names))
            self._slot = torch.as_tensor(slot, device=self.device, dtype=torch.long)
            self._sign = torch.as_tensor(sign, device=self.device, dtype=torch.float32)
            self._action_dim = NUM_SLOTS
            self._raw_actions = torch.zeros(self.num_envs, NUM_SLOTS, device=self.device)

        def process_actions(self, actions: torch.Tensor):
            self._raw_actions[:] = actions
            joint_raw = actions[:, self._slot] * self._sign
            self._processed_actions = joint_raw * self._scale + self._offset
            if self.cfg.clip is not None:
                self._processed_actions = torch.clamp(
                    self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
                )

    return SlotJointPositionActionCfg, SlotJointPositionAction


SlotJointPositionActionCfg, SlotJointPositionAction = _make_action_classes()
