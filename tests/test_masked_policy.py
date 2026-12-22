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


def test_align_constant_normalizer_dims():
    """V6 transfer: source-constant dims get std 1 centred on the target; other dims keep source stats."""
    from types import SimpleNamespace

    from rsl_rl.modules import EmpiricalNormalization

    from xembody.training.train_velocity import align_constant_normalizer_dims

    nrm = EmpiricalNormalization(4)
    nrm._mean[:] = torch.tensor([[0.5, 0.0, 2.0, 0.0]])
    nrm._var[:] = torch.tensor([[4.0, 0.0, 1.0, 0.0]])
    nrm._std[:] = nrm._var.sqrt()
    x = torch.tensor([[1.0, 0.7, 3.0, 0.1], [2.0, 0.7, 1.0, -0.1]])  # dim1 constant, dim3 varies
    runner = SimpleNamespace(alg=SimpleNamespace(actor=SimpleNamespace(obs_normalizer=nrm),
                                                 critic=SimpleNamespace()))
    env = SimpleNamespace(get_observations=lambda: {"actor": x, "critic": x})
    rep = align_constant_normalizer_dims(runner, env)
    assert rep["actor"] == {"source_constant": 2, "varying_on_target": 1}
    assert torch.allclose(nrm._mean, torch.tensor([[0.5, 0.7, 2.0, 0.0]]))
    assert torch.allclose(nrm._std, torch.tensor([[2.0, 1.0, 1.0, 1.0]]))
    assert torch.allclose(nrm(x)[:, 1], torch.zeros(2))  # target-constant dim -> exactly 0
