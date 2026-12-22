"""V4 actor: per-robot encoder, shared trunk, per-robot decoder (Phase 1 plan, method V4).

Layer sizes match the V3 MLP (512, 256, 128) so each robot's path has the same depth and width:
  encoder_r: obs -> 512 (ELU)        one per robot
  trunk:     512 -> 256 -> 128 (ELU) shared
  decoder_r: 128 -> 31               one per robot

Routing uses the observation group `robot_id` (one-hot over ("g1", "k1")). Robot identity is known
at deploy time, so it is not sim-only state. Every robot's branch is computed and the outputs are
combined with the one-hot weights, so an unrouted branch gets exactly zero gradient.

Masking (log-prob, entropy, KL over unmasked dims only) is inherited from MaskedMLPModel.

ONNX export: set `model.mlp.fixed = r` (robot index) before `as_onnx`, which deep-copies `mlp`; the
copy then runs only robot r's branch on the plain observation vector.
"""

from __future__ import annotations

import torch
from torch import nn

from xembody.policies.masked_mlp import MaskedMLPModel

ROBOTS = ("g1", "k1")


class RoutedMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, n_robots: int = len(ROBOTS), enc: int = 512,
                 trunk: tuple[int, ...] = (256, 128)):
        super().__init__()
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, enc), nn.ELU()) for _ in range(n_robots)])
        layers, d = [], enc
        for h in trunk:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.decoders = nn.ModuleList([nn.Linear(d, out_dim) for _ in range(n_robots)])
        self.route: torch.Tensor | None = None  # (N, n_robots) one-hot, set by the model each forward
        self.fixed: int | None = None  # robot index for export

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fixed is not None:
            r = self.fixed
            return self.decoders[r](self.trunk(self.encoders[r](x)))
        w = self.route
        assert w is not None and w.shape[0] == x.shape[0], "route not set for this batch"
        h = sum(w[:, i : i + 1] * e(x) for i, e in enumerate(self.encoders))
        z = self.trunk(h)
        return sum(w[:, i : i + 1] * d(z) for i, d in enumerate(self.decoders))


class EncDecModel(MaskedMLPModel):
    route_group = "robot_id"

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kw):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kw)
        in_dim = self._get_latent_dim()
        out_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = RoutedMLP(in_dim, out_dim)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        self.mlp.route = obs[self.route_group]
        return super().forward(obs, masks, hidden_state, stochastic_output)
