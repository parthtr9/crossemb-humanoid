"""V4 encoder/decoder actor: routing by robot id, no gradient to the other robot's branch, masking."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
from tensordict import TensorDict  # noqa: E402

from xembody.joint_map import load  # noqa: E402
from xembody.policies.encdec import EncDecModel  # noqa: E402

N_OBS, N_ACT = 12, 31


def _model_and_obs(robot: str, n: int = 4):
    torch.manual_seed(0)
    mask = torch.as_tensor(load().mask(robot), dtype=torch.float32).expand(n, -1)
    rid = torch.zeros(n, 2)
    rid[:, ["g1", "k1"].index(robot)] = 1.0
    obs = TensorDict({"actor": torch.randn(n, N_OBS), "slot_mask": mask, "robot_id": rid}, batch_size=[n])
    m = EncDecModel(obs, {"actor": ["actor"]}, "actor", N_ACT,
                    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0})
    return m, obs, mask


@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_other_branch_gets_no_grad(robot):
    m, obs, mask = _model_and_obs(robot)
    a = m(obs, stochastic_output=True)
    (m.get_output_log_prob(a.detach()).sum() + m(obs).pow(2).sum()).backward()
    me, other = ["g1", "k1"].index(robot), 1 - ["g1", "k1"].index(robot)
    for mods in (m.mlp.encoders, m.mlp.decoders):
        assert all(p.grad is None or torch.all(p.grad == 0) for p in mods[other].parameters())
        assert any(p.grad is not None and torch.any(p.grad != 0) for p in mods[me].parameters())
    assert any(torch.any(p.grad != 0) for p in m.mlp.trunk.parameters())


def test_masked_dims_zero_and_no_grad():
    m, obs, mask = _model_and_obs("k1")
    a = m(obs, stochastic_output=True)
    assert torch.all(a[:, mask[0] == 0] == 0)
    m.get_output_log_prob(a.detach()).sum().backward()
    bias = m.mlp.decoders[1].bias.grad
    assert torch.all(bias[mask[0] == 0] == 0) and torch.any(bias[mask[0] == 1] != 0)


def test_mixed_batch_routes_per_row():
    m, obs_g, _ = _model_and_obs("g1", 3)
    _, obs_k, _ = _model_and_obs("k1", 3)
    obs = torch.cat([obs_g, obs_k])
    out = m(obs)
    assert torch.allclose(out[:3], m(obs_g), atol=1e-6)
    assert torch.allclose(out[3:], m(obs_k), atol=1e-6)


@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_fixed_route_matches_export_path(robot):
    """Export copies `mlp` with `fixed` set; it must equal routed output before masking."""
    m, obs, mask = _model_and_obs(robot)
    routed = m(obs)  # deterministic, masked
    m.mlp.fixed = ["g1", "k1"].index(robot)
    x = m.obs_normalizer(obs["actor"])
    fixed = m.mlp(x)
    m.mlp.fixed = None
    assert torch.allclose(routed, fixed * mask, atol=1e-6)
