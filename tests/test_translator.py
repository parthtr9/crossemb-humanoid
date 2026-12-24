"""Translator (X1/X2/X1r): frozen source, pinned dims, zero-init identity, masking, source swap, routing, ONNX."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from xembody.policies.translator import TranslatorModel

N, D, A = 8, 166, 31
GROUPS = {"actor": ["actor"], "critic": ["actor"]}
DIST = {"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"}
CONST = torch.arange(100, 166)  # dims the fake source saw as constant (like mask + descriptor)


def _obs(n=N, seed=0, n_sources=0, mask=None):
    g = torch.Generator().manual_seed(seed)
    m = torch.ones(n, A) if mask is None else mask.expand(n, A).clone()
    td = {"actor": torch.randn(n, D, generator=g), "slot_mask": m}
    if n_sources > 1:
        td["source_id"] = torch.nn.functional.one_hot(torch.arange(n) % n_sources, n_sources).float()
    return TensorDict(td, batch_size=[n])


def _fake_source(tmp_path, seed: int) -> str:
    torch.manual_seed(seed)
    src = MLPModel(_obs(), GROUPS, "actor", A, hidden_dims=(512, 256, 128), obs_normalization=True,
                   distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    with torch.no_grad():
        nrm = src.obs_normalizer
        nrm._mean[:] = torch.randn(1, D)
        nrm._std[:] = torch.rand(1, D) + 0.5
        nrm._std[0, CONST] = 0.0
        nrm._var[:] = nrm._std**2
        nrm.count.fill_(1000)
    p = tmp_path / f"src{seed}.pt"
    torch.save({"actor_state_dict": src.state_dict()}, p)
    return str(p)


def _model(ckpts, mask=None, n_sources=0, act_gain=None):
    return TranslatorModel(_obs(n_sources=n_sources, mask=mask), GROUPS, "actor", A, source_ckpts=ckpts,
                           hidden_dims=(512, 256, 128), obs_normalization=True, distribution_cfg=dict(DIST),
                           act_gain=act_gain)


def _gain():
    g = torch.rand(A, generator=torch.Generator().manual_seed(11)) + 0.1
    g[[3, 17]] = 0.0  # target-only slots: source output dropped
    return g


def _source_out(ckpt, x):
    sd = torch.load(ckpt, weights_only=False)["actor_state_dict"]
    src = MLPModel(_obs(), GROUPS, "actor", A, hidden_dims=(512, 256, 128), obs_normalization=True,
                   distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    src.load_state_dict(sd)
    src.eval()
    pinned = x.clone()
    pinned[:, CONST] = src.obs_normalizer._mean[0, CONST]
    return src.mlp(src.obs_normalizer(pinned))


def test_zero_init_equals_source_on_pinned_obs(tmp_path):
    ck = _fake_source(tmp_path, 1)
    m = _model([ck])
    obs = _obs(seed=3)
    out = m(obs)
    torch.testing.assert_close(out, _source_out(ck, obs["actor"]), atol=1e-6, rtol=0)


def test_pinned_dims_ignore_target_values(tmp_path):
    m = _model([_fake_source(tmp_path, 1)])
    a, b = _obs(seed=3), _obs(seed=3)
    b["actor"][:, CONST] += 50.0  # e.g. K1 descriptor/mask instead of G1's: must not reach the source
    torch.testing.assert_close(m(a), m(b))


def test_source_frozen_adapters_learn(tmp_path):
    m = _model([_fake_source(tmp_path, 1)])
    src_before = {k: v.clone() for k, v in m.mlp.sources[0].state_dict().items()}
    m.update_normalization(_obs(seed=5))  # adapter normalizer only
    out = m(_obs(seed=5), stochastic_output=False)
    (out**2).sum().backward()
    assert all(p.grad is None for p in m.mlp.sources.parameters())
    assert m.mlp.act_res.state_dict  # exists
    last = [p for n, p in m.mlp.act_res.named_parameters() if "weight" in n][-1]
    assert last.grad is not None and last.grad.abs().sum() > 0
    for k, v in m.mlp.sources[0].state_dict().items():
        assert torch.equal(v, src_before[k]), k
    assert m.mlp.norm.count > 0


def test_masked_slots_zero_and_no_grad(tmp_path):
    mask = torch.ones(A)
    mask[[5, 9, 30]] = 0
    m = _model([_fake_source(tmp_path, 1)], mask=mask)
    with torch.no_grad():  # make residuals non-trivial
        for p in m.mlp.act_res.parameters():
            p.add_(0.1)
    obs = _obs(mask=mask)
    out = m(obs, stochastic_output=True)
    assert torch.all(out[:, [5, 9, 30]] == 0)
    lp = m.get_output_log_prob(out.detach())
    m.zero_grad()
    lp.sum().backward()
    # the zero-masked dims must not contribute: perturbing them does not change log-prob
    out2 = out.detach().clone()
    out2[:, [5, 9, 30]] += 3.0
    m(obs)
    torch.testing.assert_close(m.get_output_log_prob(out2), lp.detach())


def test_swap_sources_keeps_adapters(tmp_path):
    ck1, ck2 = _fake_source(tmp_path, 1), _fake_source(tmp_path, 2)
    m = _model([ck1])
    with torch.no_grad():
        for p in m.mlp.obs_res.parameters():
            p.add_(0.01)
    adapters = {k: v.clone() for k, v in m.mlp.state_dict().items() if not k.startswith("sources")}
    obs = _obs(seed=4)
    before = m(obs).detach()
    m.swap_sources([ck2], obs, GROUPS, "actor", A)
    after = m(obs).detach()
    assert not torch.allclose(before, after)
    for k, v in m.mlp.state_dict().items():
        if not k.startswith("sources"):
            assert torch.equal(v, adapters[k]), k


def test_two_source_routing(tmp_path):
    ck1, ck2 = _fake_source(tmp_path, 1), _fake_source(tmp_path, 2)
    m = _model([ck1, ck2], n_sources=2)
    obs = _obs(seed=6, n_sources=2)
    out = m(obs)
    x = obs["actor"]
    even, odd = torch.arange(0, N, 2), torch.arange(1, N, 2)
    torch.testing.assert_close(out[even], _source_out(ck1, x)[even], atol=1e-6, rtol=0)
    torch.testing.assert_close(out[odd], _source_out(ck2, x)[odd], atol=1e-6, rtol=0)


def test_unit_gain_is_identity(tmp_path):
    ck = _fake_source(tmp_path, 1)
    obs = _obs(seed=3)
    torch.testing.assert_close(_model([ck], act_gain=torch.ones(A))(obs), _model([ck])(obs), atol=0, rtol=0)


def test_gain_init_scales_action_and_prev_action_obs(tmp_path):
    from xembody.policies.translator import PREV_ACTION_SLICE

    ck, g = _fake_source(tmp_path, 1), _gain()
    obs = _obs(seed=3)
    out = _model([ck], act_gain=g)(obs)
    x = obs["actor"].clone()
    lo, hi = PREV_ACTION_SLICE
    x[:, lo:hi] = x[:, lo:hi] / torch.where(g > 0, g, torch.ones_like(g))  # back into source action units
    torch.testing.assert_close(out, g * _source_out(ck, x), atol=1e-5, rtol=0)
    assert torch.all(out[:, [3, 17]] == 0)


def test_translator_gain_k1_to_g1():
    from xembody.envs.robots_mjlab import slot_action_scale, translator_gain
    from xembody.joint_map import load

    jm = load()
    g, sk, sg = np.array(translator_gain("k1", "g1")), slot_action_scale("k1"), slot_action_scale("g1")
    shared, g1_only = jm.shared_mask(), jm.mask("g1") & ~jm.mask("k1")
    np.testing.assert_allclose(g[shared], sk[shared] / sg[shared])
    assert np.all(g[g1_only] == 0) and np.all(g[~jm.mask("g1")] == 1)
    assert np.all((g[shared] > 0.05) & (g[shared] < 1.0))  # K1 action scales are smaller on every shared joint


@pytest.mark.parametrize("gain", [False, True])
def test_onnx_composite_matches_torch(tmp_path, gain):
    ort = pytest.importorskip("onnxruntime")
    ck1, ck2 = _fake_source(tmp_path, 1), _fake_source(tmp_path, 2)
    m = _model([ck1, ck2], n_sources=2, act_gain=_gain() if gain else None)
    with torch.no_grad():
        for p in m.mlp.act_res.parameters():
            p.add_(0.05)
    m.mlp.fixed = 1
    om = m.as_onnx(verbose=False).eval()
    path = tmp_path / "t.onnx"
    torch.onnx.export(om, om.get_dummy_inputs(), str(path), input_names=om.input_names,
                      output_names=om.output_names, dynamo=False)
    x = _obs(seed=7)["actor"]
    sess = ort.InferenceSession(str(path))
    got = np.concatenate([sess.run(None, {"obs": x[i : i + 1].numpy()})[0] for i in range(N)])
    want = m.mlp(x).detach().numpy()
    np.testing.assert_allclose(got, want, atol=1e-5)
