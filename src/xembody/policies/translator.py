"""Reusable policy translator (Phase 1 X1/X2/X1r): run a frozen policy trained on a source robot on a target robot.

    a_target = g(pi_src(f(o_target)), o_target)

- pi_src: frozen source actor (its MLP and its own obs normalizer, from a checkpoint's actor_state_dict).
  Never receives gradient; its normalizer is never updated.
- f (observation adapter): obs dims the source saw as constant in training (source normalizer std == 0:
  joint mask, body descriptor, target-only joint slots) are pinned to the source's training value
  (normalizer mean), so the source sees exactly its training inputs there. All other dims get
  o + residual(norm(o)). The residual fills source-only slots and corrects conventions.
- g (action adapter): a_src + residual([norm(o), a_src]); produces target-only slots (e.g. K1 head).
- Both residual MLPs end in a zero-initialized layer: at init the translator is the fixed joint map plus
  the descriptor/mask spoof ("T0").

Reusability: the adapters are trained with some source policies and applied to others with
`swap_sources`, without retraining. With several training sources, each env row uses the source named
by the one-hot obs group `source_id` (constant per env, set by the wrapper).

Masking of log-prob / entropy / KL over target slots is inherited from MaskedMLPModel. For ONNX export
set `model.mlp.fixed = i` (source index) first; the composite then needs only the plain obs vector.
"""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.normalization import EmpiricalNormalization
from torch import nn

from xembody.policies.masked_mlp import MaskedMLPModel

# Actor obs layout (envs/velocity.actor_terms): ang_vel 3, gravity 3, joint_pos 31, joint_vel 31, actions 31, ...
PREV_ACTION_SLICE = (68, 99)


def _zero_last(mlp: nn.Module) -> nn.Module:
    last = [m for m in mlp.modules() if isinstance(m, nn.Linear)][-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return mlp


def load_source(obs, obs_groups, obs_set, output_dim, ckpt: str, hidden_dims, device=None) -> MLPModel:
    """A frozen source actor rebuilt from a Phase 1 checkpoint (MaskedMLPModel/MLPModel layout)."""
    src = MLPModel(obs, obs_groups, obs_set, output_dim, hidden_dims=tuple(hidden_dims), activation="elu",
                   obs_normalization=True,
                   distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    src.load_state_dict(sd)
    for p in src.parameters():
        p.requires_grad_(False)
    src.eval()
    return src.to(device) if device is not None else src


class TranslatorNet(nn.Module):
    """latent (raw concatenated actor obs) -> target action mean. Holds adapters and frozen sources."""

    def __init__(self, obs_dim: int, act_dim: int, sources: list[MLPModel], adapter_dims=(256, 256),
                 act_gain=None, prev_action_slice=PREV_ACTION_SLICE):
        super().__init__()
        self.norm = EmpiricalNormalization(obs_dim)
        # Fixed (not learned) per-slot gain on the source action: target action = gain * a_src + residual.
        # The previous-action obs the source sees is divided by the same gain (back into source units).
        # Default all ones: identical to the original translator.
        g = torch.ones(act_dim) if act_gain is None else torch.as_tensor(act_gain, dtype=torch.float32)
        assert g.shape == (act_dim,), g.shape
        in_gain = torch.ones(obs_dim)
        lo, hi = prev_action_slice
        assert hi - lo == act_dim and hi <= obs_dim, (prev_action_slice, act_dim, obs_dim)
        in_gain[lo:hi] = torch.where(g > 0, 1.0 / g.clamp_min(1e-8), torch.ones_like(g))
        self.register_buffer("act_gain", g, persistent=False)
        self.register_buffer("in_gain", in_gain, persistent=False)
        self.obs_res = _zero_last(MLP(obs_dim, obs_dim, list(adapter_dims), "elu"))
        self.act_res = _zero_last(MLP(obs_dim + act_dim, act_dim, list(adapter_dims), "elu"))
        self.sources = nn.ModuleList(sources)
        self.route: torch.Tensor | None = None  # (N, n_sources) one-hot, set per forward
        self.fixed: int | None = None  # source index for export / single-source eval
        self._set_pins()

    def _set_pins(self) -> None:
        """Pinned dims and values per source, from each source's own normalizer."""
        consts, vals = [], []
        for s in self.sources:
            nrm = s.obs_normalizer
            consts.append((nrm._std[0] == 0).float())
            vals.append(nrm._mean[0].clone())
        dev = vals[0].device
        self.register_buffer("pin_mask", torch.stack(consts).to(dev), persistent=False)
        self.register_buffer("pin_val", torch.stack(vals).to(dev), persistent=False)

    def swap_sources(self, sources: list[MLPModel]) -> None:
        assert len(sources) == len(self.sources), "swap must keep the number of sources"
        self.sources = nn.ModuleList(sources)
        self._set_pins()

    def _one(self, i: int, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        pm = self.pin_mask[i]
        src_in = pm * self.pin_val[i] + (1 - pm) * (x * self.in_gain + self.obs_res(z))
        s = self.sources[i]
        a = self.act_gain * s.mlp(s.obs_normalizer(src_in))
        return a + self.act_res(torch.cat([z, a], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        if self.fixed is not None or len(self.sources) == 1:
            return self._one(self.fixed or 0, x, z)
        w = self.route
        assert w is not None and w.shape == (x.shape[0], len(self.sources)), "source route not set for this batch"
        return sum(w[:, i : i + 1] * self._one(i, x, z) for i in range(len(self.sources)))


class TranslatorModel(MaskedMLPModel):
    route_group = "source_id"

    def __init__(self, obs, obs_groups, obs_set, output_dim, source_ckpts=(), source_hidden_dims=(512, 256, 128),
                 adapter_dims=(256, 256), act_gain=None, **kw):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kw)
        assert source_ckpts, "translator needs at least one --source-ckpt"
        dev = next(iter(obs.values())).device
        sources = [load_source(obs, obs_groups, obs_set, output_dim, c, source_hidden_dims, dev) for c in source_ckpts]
        self.source_hidden_dims = tuple(source_hidden_dims)
        # The composite normalizes its own adapter inputs; the source normalizers stay frozen inside it.
        self.obs_normalization = False
        self.obs_normalizer = nn.Identity()
        self.mlp = TranslatorNet(self.obs_dim, output_dim, sources, adapter_dims, act_gain=act_gain)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if len(self.mlp.sources) > 1 and self.mlp.fixed is None:
            self.mlp.route = obs[self.route_group]
        return super().forward(obs, masks, hidden_state, stochastic_output)

    def update_normalization(self, obs) -> None:
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        self.mlp.norm.update(x)

    def train(self, mode: bool = True):
        super().train(mode)
        for s in self.mlp.sources:  # frozen sources stay in eval mode
            s.eval()
        return self

    def swap_sources(self, source_ckpts, obs, obs_groups, obs_set, output_dim) -> None:
        dev = self.mlp.pin_val.device
        self.mlp.swap_sources([load_source(obs, obs_groups, obs_set, output_dim, c, self.source_hidden_dims, dev)
                               for c in source_ckpts])
