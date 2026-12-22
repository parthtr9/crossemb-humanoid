"""Actor whose Gaussian log-prob, entropy and KL ignore masked action slots (AGENTS.md: missing joints
are masked in actions and losses).

The mask comes from the observation group `slot_mask` (not an MLP input; the actor's own inputs already
contain the mask as a feature). It is captured on every forward pass; rsl_rl PPO always calls
`actor(obs)` on the same batch right before `get_output_log_prob`, `output_entropy` and
`get_kl_divergence`, so the captured mask matches. The mean of masked dims is also multiplied by the
mask, so masked dims carry no signal and get no gradient through log-prob, entropy or KL.
"""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from torch.distributions import Normal


class MaskedMLPModel(MLPModel):
    mask_group = "slot_mask"

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kw):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kw)
        self._mask: torch.Tensor | None = None

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        m = obs[self.mask_group]
        self._mask = m if masks is None else m  # non-recurrent: obs not padded
        latent = self.get_latent(obs, masks, hidden_state)
        out = self.mlp(latent) * m
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample() * m
            return self.distribution.deterministic_output(out)
        return out

    def _m(self) -> torch.Tensor:
        assert self._mask is not None, "forward() must run before log-prob/entropy/KL"
        return self._mask

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return (self.distribution._distribution.log_prob(outputs) * self._m()).sum(-1)

    @property
    def output_entropy(self) -> torch.Tensor:
        return (self.distribution._distribution.entropy() * self._m()).sum(-1)

    def get_kl_divergence(self, old_params, new_params) -> torch.Tensor:
        (om, os_), (nm, ns) = old_params, new_params
        kl = torch.distributions.kl_divergence(Normal(om, os_), Normal(nm, ns))
        m = self._m()
        return (kl * m[: kl.shape[0]]).sum(-1)
