"""T5f: frozen translator around a frozen G1 SONIC policy, trained on the K1 Isaac Lab task (Phase 1 X method at
SONIC scale).

    a_K1 = g(pi_G1(f(o_K1)), o_K1)

- pi_G1: the released G1 SONIC encoder (g1) + FSQ + decoder (g1_dyn), loaded from a gear_sonic training checkpoint
  and frozen. It reads G1-layout inputs: actor_obs 930 (10-step history of ang vel 3, joint pos rel 29, joint vel 29,
  last action 29, gravity 3) and the g1 encoder's tokenizer terms (command_multi_future_nonflat 10 x 58,
  motion_anchor_ori_b_mf_nonflat 10 x 6).
- f (obs adapter): the fixed T2 joint map (xembody.joint_map, as an affine map per joint) from the K1 obs to the G1
  layout, plus a residual MLP. G1-only joints (waist, wrists) read their default (0) unless the residual fills them.
  The G1 last-action history is rebuilt from the K1 last actions (K1 target -> G1 target -> G1 action), so the
  module is a pure function of the obs (the PPO update calls it on (B, S, .) sequences).
- g (action adapter): G1 action -> G1 joint target -> K1 joint target by the map (clipped to K1 limits, K1-only head
  joints at their default) -> K1 normalized action, plus a residual MLP.
- Both residual MLPs end in a zero-initialized layer: at init the translator equals T2 (joint map only).

Plugged into gear_sonic as `algo.config.actor.backbone._target_` (configs/sonic/), so the stock gear_sonic `Actor`
(Gaussian std in K1 action space), PPO trainer and a fresh critic are reused unchanged.
"""

from __future__ import annotations

import copy
import re
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from xembody import joint_map as jm

HIST = 10  # proprio history length (both robots)
CMD_TERM = "command_multi_future_nonflat"  # (F, 2N): rows = [all F x N future pos, all F x N future vel] reshaped
G1_SONIC_ENCODER = ["g1"]
G1_SONIC_DECODER = ["g1_dyn"]


# ---------------------------------------------------------------------------------------------- fixed joint maps
def _affine(fn, n_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of an affine fn: R^n_in -> R^n_out, fn(x) = A @ x + b. Checked on random points."""
    b = np.asarray(fn(np.zeros(n_in)), dtype=np.float64)
    A = np.stack([np.asarray(fn(np.eye(n_in)[i]), dtype=np.float64) - b for i in range(n_in)], axis=1)
    rng = np.random.default_rng(0)
    for _ in range(4):
        x = rng.uniform(-1.0, 1.0, n_in)
        assert np.allclose(fn(x), A @ x + b, atol=1e-9), "joint map is not affine in this range"
    return A, b


class JointMaps(nn.Module):
    """K1 <-> G1 joint conversions (IsaacLab orders) as fixed affine maps; buffers only, no parameters.

    `k1_*` / `g1_*` arrays are in each robot's IsaacLab order: default joint pos, action scale (target =
    default + scale * a), and for K1 the joint limits used to clip mapped targets.
    """

    def __init__(self, k1_default, k1_scale, k1_lo, k1_hi, g1_default, g1_scale):
        super().__init__()
        m = jm.load()
        nk, ng = m.num_joints("k1"), m.num_joints("g1")
        to_g1 = lambda kind: (lambda q: m.from_slots(m.to_slots(q, "k1", "isaaclab", kind), "g1", "isaaclab", kind,
                                                     clip=False))
        to_k1 = lambda kind: (lambda q: m.from_slots(m.to_slots(q, "g1", "isaaclab", kind), "k1", "isaaclab", kind,
                                                     clip=False))
        Apk, bpk = _affine(to_g1("pos"), nk)  # K1 abs pos -> G1 abs pos
        Avk, bvk = _affine(to_g1("vel"), nk)
        Apg, bpg = _affine(to_k1("pos"), ng)  # G1 abs pos -> K1 abs pos
        assert np.allclose(bvk, 0)
        k1_names = m.joint_names("k1", "isaaclab")
        k1_only = ~m.shared_mask()[m.slot_index("k1", k1_names)[0]]
        g1_only = ~m.shared_mask()[m.slot_index("g1", m.joint_names("g1", "isaaclab"))[0]]
        f = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32)
        for k, v in dict(Apk=Apk, bpk=bpk, Avk=Avk, Apg=Apg, bpg=bpg, k1_def=k1_default, k1_scale=k1_scale,
                         k1_lo=k1_lo, k1_hi=k1_hi, g1_def=g1_default, g1_scale=g1_scale).items():
            self.register_buffer(k, f(v), persistent=False)
        self.register_buffer("k1_only", torch.as_tensor(k1_only), persistent=False)
        self.register_buffer("g1_only", torch.as_tensor(g1_only), persistent=False)
        self.nk, self.ng = nk, ng

    # all functions: joint axis last, any leading shape
    def pos_k1_to_g1(self, q):
        return q @ self.Apk.T + self.bpk

    def vel_k1_to_g1(self, v):
        return v @ self.Avk.T

    def pos_g1_to_k1(self, q):
        q = torch.minimum(torch.maximum(q @ self.Apg.T + self.bpg, self.k1_lo), self.k1_hi)
        return torch.where(self.k1_only, self.k1_def, q)

    def action_g1_to_k1(self, a_g1):
        return (self.pos_g1_to_k1(self.g1_def + self.g1_scale * a_g1) - self.k1_def) / self.k1_scale

    def action_k1_to_g1(self, a_k1):
        """Inverse of action_g1_to_k1 on shared joints (up to the clip); G1-only joints get 0 (their default)."""
        a = (self.pos_k1_to_g1(self.k1_def + self.k1_scale * a_k1) - self.g1_def) / self.g1_scale
        return torch.where(self.g1_only, torch.zeros_like(a), a)

    def actor_obs_k1_to_g1(self, o):
        """K1 actor_obs (..., 30 + 3*10*nk + 30) -> G1 actor_obs (..., 30 + 3*10*ng + 30)."""
        nk, H = self.nk, HIST
        lead = o.shape[:-1]
        i = 0
        ang = o[..., i:i + 3 * H]; i += 3 * H
        jp = o[..., i:i + H * nk].reshape(*lead, H, nk); i += H * nk
        jv = o[..., i:i + H * nk].reshape(*lead, H, nk); i += H * nk
        act = o[..., i:i + H * nk].reshape(*lead, H, nk); i += H * nk
        grav = o[..., i:i + 3 * H]; i += 3 * H
        assert i == o.shape[-1], (i, o.shape)
        jp_g = self.pos_k1_to_g1(jp + self.k1_def) - self.g1_def
        jv_g = self.vel_k1_to_g1(jv)
        act_g = self.action_k1_to_g1(act)
        fl = lambda x: x.reshape(*lead, -1)
        return torch.cat([ang, fl(jp_g), fl(jv_g), fl(act_g), grav], dim=-1)

    def command_k1_to_g1(self, c):
        """command_multi_future_nonflat, flat (..., F*2*nk) -> (..., F*2*ng). Layout: [F x N pos, F x N vel]."""
        lead = c.shape[:-1]
        F = c.shape[-1] // (2 * self.nk)
        pos = c[..., : F * self.nk].reshape(*lead, F, self.nk)
        vel = c[..., F * self.nk:].reshape(*lead, F, self.nk)
        return torch.cat([self.pos_k1_to_g1(pos).reshape(*lead, -1), self.vel_k1_to_g1(vel).reshape(*lead, -1)], -1)


def _resolve(patterns: dict, names: list[str], default: float = 0.0) -> np.ndarray:
    """Isaac Lab style {regex: value} -> per-joint array (first matching key wins)."""
    out = np.full(len(names), default, dtype=np.float64)
    for j, n in enumerate(names):
        for k, v in patterns.items():
            if re.fullmatch(k, n):
                out[j] = v
                break
    return out


def maps_from_sonic_robots() -> JointMaps:
    """JointMaps from gear_sonic's own K1/G1 robot configs (defaults, action scales)."""
    from gear_sonic.envs.manager_env.robots import g1 as g1r
    from gear_sonic.envs.manager_env.robots import k1 as k1r

    m = jm.load()
    # gear_sonic's *_ISAACLAB_JOINTS are body lists (root first); DOF i is body i+1 (as in eval_k1_mujoco.py).
    # G1's waist_pitch_joint drives torso_link, the one body not named after its joint.
    joints = lambda bodies: [{"torso_link": "waist_pitch_joint"}.get(b, b.replace("_link", "_joint"))
                             for b in bodies[1:]]
    kn, gn = joints(k1r.K1_ISAACLAB_JOINTS), joints(g1r.G1_ISAACLAB_JOINTS)
    assert kn == m.joint_names("k1", "isaaclab"), "K1 IsaacLab joint order differs from configs/joint_map.yaml"
    assert gn == m.joint_names("g1", "isaaclab"), "G1 IsaacLab joint order differs from configs/joint_map.yaml"
    k1_def = _resolve(k1r.K1_CFG.init_state.joint_pos, kn)
    g1_def = _resolve(g1r.G1_CYLINDER_MODEL_12_DEX_CFG.init_state.joint_pos, gn)  # sonic_release robot
    k1_scale = _resolve(k1r.K1_ACTION_SCALE, kn)  # keys are actuator joint_names_expr (names or regexes)
    g1_scale = _resolve(g1r.G1_MODEL_12_ACTION_SCALE, gn)
    assert (k1_scale > 0).all() and (g1_scale > 0).all(), (k1_scale, g1_scale)
    lo, hi = m.limits("k1", "isaaclab")  # official K1 limits, the same clip T2 uses (no mujoco import in Isaac)
    return JointMaps(k1_def, k1_scale, lo, hi, g1_def, g1_scale)


# ------------------------------------------------------------------------------------------------- backbone
def _zero_last(mlp: nn.Sequential) -> nn.Sequential:
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    return mlp


def _mlp(i: int, o: int, hidden) -> nn.Sequential:
    layers, d = [nn.LayerNorm(i)], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return _zero_last(nn.Sequential(*layers))


def load_g1_sonic_state(path: str) -> dict:
    """policy_state_dict of a gear_sonic training checkpoint. The pickled trainer state needs
    trl's OnlineTrainerState at its old import path (moved under trl.experimental in trl 0.28)."""
    import trl.trainer.utils as tu

    if not hasattr(tu, "OnlineTrainerState"):
        from trl.experimental.ppo.ppo_trainer import OnlineTrainerState

        tu.OnlineTrainerState = OnlineTrainerState
    return torch.load(path, map_location="cpu", weights_only=False)["policy_state_dict"]


def translate(maps: JointMaps, obs_res: nn.Module, act_res: nn.Module, o_k1, cmd_k1, anchor, source):
    """The T5f function, shared by the Isaac backbone and the MuJoCo inference wrapper.

    o_k1: K1 actor_obs (..., 720); cmd_k1: command_multi_future_nonflat flat (..., F*44); anchor:
    motion_anchor_ori_b_mf_nonflat flat (..., F*6); source(o_g1, cmd_g1, anchor) -> G1 action (..., 29).
    """
    z = torch.cat([o_k1, cmd_k1, anchor], dim=-1)
    res = obs_res(z)
    n = o_k1.shape[-1] - 3 * HIST * maps.nk + 3 * HIST * maps.ng  # G1 actor_obs width
    o_g1 = maps.actor_obs_k1_to_g1(o_k1) + res[..., :n]
    cmd_g1 = maps.command_k1_to_g1(cmd_k1) + res[..., n:]
    a_g1 = source(o_g1, cmd_g1, anchor)
    return maps.action_g1_to_k1(a_g1) + act_res(torch.cat([z, a_g1], dim=-1))


class T5fBackbone(nn.Module):
    """gear_sonic Actor backbone: K1 obs dict (B, S, .) -> K1 action mean (B, S, 22).

    Receives the stock UniversalTokenModule kwargs (encoders, decoders, quantizer, ...) from the sonic_k1 actor
    config and builds the frozen G1 module from them with a G1-sized env config.
    """

    def __init__(self, env_config, algo_config, obs_dim_dict=None, module_dim_dict=None, source_ckpt=None,
                 adapter_dims=(512, 512), maps: JointMaps | None = None, g1_actor_obs_dim=930, g1_actions_dim=29,
                 **kwargs):
        super().__init__()
        from gear_sonic.trl.modules.universal_token_modules import UniversalTokenModule

        self.maps = maps if maps is not None else maps_from_sonic_robots()
        nk, ng = self.maps.nk, self.maps.ng
        dims = dict(env_config.obs.group_obs_dims["tokenizer"])
        names = list(env_config.obs.group_obs_names["tokenizer"])
        F = dims[CMD_TERM][0]
        assert tuple(dims[CMD_TERM]) == (F, 2 * nk), dims[CMD_TERM]
        self.k1_tok = [(n, int(np.prod(dims[n]))) for n in names]
        g1_dims = copy.deepcopy(dims)
        g1_dims[CMD_TERM] = (F, 2 * ng)
        g1_env = SimpleNamespace(obs=SimpleNamespace(group_obs_dims={"tokenizer": g1_dims},
                                                     group_obs_names={"tokenizer": names}),
                                 robot=SimpleNamespace(actions_dim=g1_actions_dim))
        kw = {k: v for k, v in kwargs.items() if k not in ("aux_loss_func", "aux_loss_coef", "active_encoders",
                                                           "active_decoders", "freeze_encoders", "freeze_decoders",
                                                           "freeze_quantizer")}
        self.source = UniversalTokenModule(g1_env, algo_config, obs_dim_dict={"actor_obs": g1_actor_obs_dim},
                                           module_dim_dict=module_dim_dict or {}, aux_loss_func={}, aux_loss_coef={},
                                           active_encoders=G1_SONIC_ENCODER, active_decoders=G1_SONIC_DECODER,
                                           freeze_encoders=True, freeze_decoders=True, freeze_quantizer=True, **kw)
        if source_ckpt is not None:
            self.load_source(source_ckpt)
        for p in self.source.parameters():
            p.requires_grad_(False)
        self.source.eval()

        k1_obs = (obs_dim_dict or env_config.robot.algo_obs_dim_dict)["actor_obs"]
        cmd_k1, cmd_g1 = F * 2 * nk, F * 2 * ng
        anchor = int(np.prod(dims["motion_anchor_ori_b_mf_nonflat"]))
        self.z_dim = k1_obs + cmd_k1 + anchor
        self.g1_obs_dim, self.cmd_g1 = g1_actor_obs_dim, cmd_g1
        self.obs_res = _mlp(self.z_dim, g1_actor_obs_dim + cmd_g1, adapter_dims)
        self.act_res = _mlp(self.z_dim + g1_actions_dim, nk, adapter_dims)

    def load_source(self, path: str) -> None:
        sd = load_g1_sonic_state(path)
        p = "actor_module."
        sub = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
        missing, unexpected = self.source.load_state_dict(sub, strict=False)
        # Inactive encoders (teleop, smpl) and decoder (g1_kin) are not built; everything that is built must load.
        assert not missing, missing
        skip = ("encoders.teleop.", "encoders.smpl.", "decoders.g1_kin.")
        assert all(k.startswith(skip) for k in unexpected), [k for k in unexpected if not k.startswith(skip)]
        assert any(k.startswith("encoders.g1.") for k in sub) and any(k.startswith("decoders.g1_dyn.") for k in sub)

    def train(self, mode: bool = True):
        super().train(mode)
        self.source.eval()  # frozen source stays in eval mode
        return self

    def _split_tok(self, tok):
        out, i = {}, 0
        for n, d in self.k1_tok:
            out[n] = tok[..., i:i + d]
            i += d
        assert i == tok.shape[-1], (i, tok.shape)
        return out

    def forward(self, input_data, compute_aux_loss=False, return_dict=False, **kwargs):
        tk = self._split_tok(input_data["tokenizer"])

        def source(o_g1, cmd_g1, anchor):
            t = dict(tk)
            t[CMD_TERM] = cmd_g1
            return self.source({"actor_obs": o_g1, "tokenizer": torch.cat([t[n] for n, _ in self.k1_tok], dim=-1)})

        a_k1 = translate(self.maps, self.obs_res, self.act_res, input_data["actor_obs"], tk[CMD_TERM],
                         tk["motion_anchor_ori_b_mf_nonflat"], source)
        if compute_aux_loss or return_dict:
            return {"action_mean": a_k1, "aux_losses": {}, "aux_loss_coef": {}}
        return a_k1


# --------------------------------------------------------------------------------------- MuJoCo inference
def _mlp_from_state(sd: dict, prefix: str) -> nn.Module:
    """Rebuild a `_mlp` (LayerNorm, [Linear, ELU]*, Linear) from its state dict entries under `prefix`."""
    sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    lin = sorted({int(k.split(".")[0]) for k in sub if k.endswith(".weight") and sub[k].dim() == 2})
    hidden = [sub[f"{i}.weight"].shape[0] for i in lin[:-1]]
    m = _mlp(sub[f"{lin[0]}.weight"].shape[1], sub[f"{lin[-1]}.weight"].shape[0], hidden)
    m.load_state_dict(sub)
    return m.eval()


class T5fInference:
    """T5f (or T2 = T5f with zero residuals) for gear_sonic's MuJoCo eval: same call as its UniversalTokenActor,
    actor(proprio (B, 720), tokenizer (B, F*50) per-frame [cmd 44 | anchor 6]) -> K1 action (B, 22).

    source_state: the eval script's extract_actor_state() of a G1 SONIC training checkpoint; make_actor: its
    UniversalTokenActor. t5f_state: policy_state_dict of a T5f checkpoint, or None for T2.
    """

    def __init__(self, maps: JointMaps, source_state: dict, make_actor, t5f_state: dict | None = None,
                 num_future: int = 10):
        self.maps, self.F = maps.eval(), num_future
        self.src = make_actor(source_state)
        nk, ng = maps.nk, maps.ng
        z_dim = (3 * 2 + 3 * nk) * HIST + num_future * (2 * nk + 6)
        if t5f_state is None:
            zero = lambda i, o: _mlp(i, o, ())
            self.obs_res = zero(z_dim, (6 + 3 * ng) * HIST + num_future * 2 * ng).eval()
            self.act_res = zero(z_dim + ng, nk).eval()
        else:
            self.obs_res = _mlp_from_state(t5f_state, "actor_module.obs_res.")
            self.act_res = _mlp_from_state(t5f_state, "actor_module.act_res.")

    def __call__(self, proprio, tokenizer):
        B = proprio.shape[0]
        nk, ng, F = self.maps.nk, self.maps.ng, self.F
        with torch.no_grad():
            o = torch.as_tensor(np.asarray(proprio), dtype=torch.float32).reshape(B, -1)
            tok = torch.as_tensor(np.asarray(tokenizer), dtype=torch.float32).reshape(B, F, -1)
            cmd, anc = tok[..., : 2 * nk].reshape(B, -1), tok[..., 2 * nk:].reshape(B, -1)

            def source(o_g1, cmd_g1, anchor):
                t = torch.cat([cmd_g1.reshape(B, F, 2 * ng), anchor.reshape(B, F, -1)], dim=-1).reshape(B, -1)
                return torch.as_tensor(self.src(o_g1.numpy(), t.numpy()), dtype=torch.float32)

            return translate(self.maps, self.obs_res, self.act_res, o, cmd, anc, source).numpy()
