"""Masked actor: masked action slots get no gradient through log-prob, entropy or KL."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
from tensordict import TensorDict  # noqa: E402

from xembody.joint_map import load  # noqa: E402
from xembody.policies.masked_mlp import MaskedMLPModel  # noqa: E402

N_OBS, N_ACT = 10, 31


def _model_and_obs():
    torch.manual_seed(0)
    mask = torch.as_tensor(load().mask("k1"), dtype=torch.float32).expand(4, -1)
    obs = TensorDict({"actor": torch.randn(4, N_OBS), "slot_mask": mask}, batch_size=[4])
    m = MaskedMLPModel(obs, {"actor": ["actor"]}, "actor", N_ACT, hidden_dims=(16,),
                       distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0})
    return m, obs, mask


def test_masked_dims_zero_and_no_grad():
    m, obs, mask = _model_and_obs()
    a = m(obs, stochastic_output=True)
    assert torch.all(a[:, mask[0] == 0] == 0)
    loss = m.get_output_log_prob(a.detach()).sum() + m.output_entropy.sum()
    loss.backward()
    std_grad = m.distribution.std_param.grad
    assert torch.all(std_grad[mask[0] == 0] == 0), "masked std got gradient"
    assert torch.any(std_grad[mask[0] == 1] != 0)
    last = [p for p in m.mlp.parameters()][-1]  # output bias
    assert torch.all(last.grad[mask[0] == 0] == 0), "masked mean got gradient"


def test_kl_ignores_masked_dims():
    m, obs, mask = _model_and_obs()
    m(obs, stochastic_output=True)
    mean, std = m.output_distribution_params
    old = (mean.detach() + 5.0 * (1 - mask), std.detach())  # differ only on masked dims
    kl = m.get_kl_divergence(old, (mean.detach(), std.detach()))
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)
