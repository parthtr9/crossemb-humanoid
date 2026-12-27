"""Foreign source policies for the translator ("bring your own policy").

A foreign policy is one not trained in our slot space: its own obs layout, joint order and action
convention. A small YAML interface spec (configs/policies/*.yaml) describes it. `ForeignSource` wraps the
frozen native actor so it looks like one of our sources to `TranslatorNet`:

    slot obs (our actor layout [+ lin vel]) -> native obs -> native actor (own normalizer) -> native
    actions -> slot actions

Joint reordering and signs go through `xembody.joint_map` (slot_index by name), as sign-permutation
matrices, so the wrapper is differentiable (the obs adapter trains through it) and exports to ONNX.

Our actor obs layout (envs/velocity.actor_terms): ang_vel 0:3, gravity 3:6, joint_pos 6:37, joint_vel 37:68,
actions 68:99, command 99:102 (linear divided by speed_scale), joint_mask 102:133, descriptor 133:166.
Sources that need the true linear velocity get it as 3 extra trailing dims 166:169 (divided by the
target's speed_scale; sim-only).

Source strings: "<spec.yaml>:<ckpt.pt>" is foreign, anything else is one of our Phase 1 checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

ACTOR_DIM = 166
LIN_VEL_DIM = 3
ANG, GRAV, JPOS, JVEL, PREV, CMD = (slice(0, 3), slice(3, 6), slice(6, 37), slice(37, 68), slice(68, 99),
                                    slice(99, 102))
LIN = slice(ACTOR_DIM, ACTOR_DIM + LIN_VEL_DIM)


@dataclass
class Spec:
    path: str
    name: str
    robot: str
    obs: list[str]
    sim_only_obs: list[str]
    joint_names: list[str]
    hidden_dims: list[int]
    activation: str
    obs_normalization: bool
    action_scale_ratio: np.ndarray
    default_pose_offset: np.ndarray

    @property
    def needs_lin_vel(self) -> bool:
        return "base_lin_vel" in self.obs


def load_spec(path: str | Path) -> Spec:
    d = yaml.safe_load(Path(path).read_text())
    n = len(d["joint_names"])
    arch = d["architecture"]
    return Spec(path=str(path), name=d["name"], robot=d["robot"], obs=list(d["obs"]),
                sim_only_obs=list(d.get("sim_only_obs", [])), joint_names=list(d["joint_names"]),
                hidden_dims=list(arch["hidden_dims"]), activation=arch["activation"],
                obs_normalization=bool(arch.get("obs_normalization", True)),
                action_scale_ratio=np.broadcast_to(np.asarray(d.get("action_scale_ratio", 1.0), float), (n,)).copy(),
                default_pose_offset=np.broadcast_to(np.asarray(d.get("default_pose_offset", 0.0), float), (n,)).copy())


def parse_source(s: str) -> tuple[Spec | None, str]:
    """'<spec.yaml>:<ckpt>' -> (spec, ckpt); '<ckpt>' -> (None, ckpt)."""
    head, sep, tail = s.partition(":")
    if sep and head.endswith((".yaml", ".yml")):
        return load_spec(head), tail
    return None, s


def needs_lin_vel(sources) -> bool:
    return any(sp is not None and sp.needs_lin_vel for sp, _ in map(parse_source, sources))


def source_robot(s: str) -> str | None:
    """Robot of a foreign source (from its spec); None for our checkpoints (read their run.json)."""
    sp, _ = parse_source(s)
    return sp.robot if sp is not None else None


class ForeignNet(nn.Module):
    """slot obs -> slot action through a frozen native actor."""

    def __init__(self, spec: Spec, ckpt: str):
        super().__init__()
        from rsl_rl.modules import MLP
        from rsl_rl.modules.normalization import EmpiricalNormalization

        from xembody.envs import robots_mjlab as rm
        from xembody.joint_map import NUM_SLOTS, load

        if np.any(spec.default_pose_offset != 0):
            raise NotImplementedError("foreign default pose different from ours: not supported yet")
        self.spec = spec
        nj = len(spec.joint_names)
        slot, sign, _ = load().slot_index(spec.robot, spec.joint_names)
        P = torch.zeros(nj, NUM_SLOTS)  # native j <- sign_j * slot[slot_j]
        P[torch.arange(nj), torch.as_tensor(slot)] = torch.as_tensor(sign, dtype=torch.float32)
        self.register_buffer("P", P, persistent=False)
        self.register_buffer("ratio", torch.as_tensor(spec.action_scale_ratio, dtype=torch.float32), persistent=False)
        self.k = float(rm.speed_scale(spec.robot))
        sizes = {"base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos": nj, "joint_vel": nj,
                 "actions": nj, "command": 3}
        unknown = [t for t in spec.obs if t not in sizes]
        assert not unknown, f"{spec.name}: unsupported obs terms {unknown}"
        self.native_dim = sum(sizes[t] for t in spec.obs)
        self.norm = EmpiricalNormalization(self.native_dim) if spec.obs_normalization else nn.Identity()
        self.net = MLP(self.native_dim, nj, list(spec.hidden_dims), spec.activation)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})
        if spec.obs_normalization:
            self.norm.load_state_dict({k[15:]: v for k, v in sd.items() if k.startswith("obs_normalizer.")})
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def native_obs(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        cmd = x[:, CMD]
        terms = {
            "base_ang_vel": x[:, ANG], "projected_gravity": x[:, GRAV],
            "joint_pos": x[:, JPOS] @ self.P.T, "joint_vel": x[:, JVEL] @ self.P.T,
            "actions": (x[:, PREV] @ self.P.T) / self.ratio,
            "command": torch.cat([cmd[:, :2] * k, cmd[:, 2:]], dim=-1),
        }
        if self.spec.needs_lin_vel:
            assert x.shape[-1] >= LIN.stop, "source needs base_lin_vel: actor obs has no lin vel dims"
            terms["base_lin_vel"] = x[:, LIN] * k
        return torch.cat([terms[t] for t in self.spec.obs], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.net(self.norm(self.native_obs(x)))
        return (a * self.ratio) @ self.P  # slot action; slots the native robot lacks stay 0


class ForeignSource(nn.Module):
    """Same surface as our frozen sources inside TranslatorNet: `.obs_normalizer`, `.mlp`, `.in_dim`."""

    def __init__(self, spec: Spec, ckpt: str, obs_dim: int):
        super().__init__()
        self.obs_normalizer = nn.Identity()
        self.mlp = ForeignNet(spec, ckpt)
        self.in_dim = obs_dim  # reads the full actor obs (incl. lin vel dims when present)
        self.spec = spec
