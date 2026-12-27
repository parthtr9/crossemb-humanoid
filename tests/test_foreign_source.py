"""Bring-your-own-policy: foreign source wrapper (policies/foreign.py) and its use inside the translator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from xembody.policies.foreign import ACTOR_DIM, ForeignNet, load_spec, needs_lin_vel, parse_source
from xembody.policies.translator import TranslatorModel

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "configs/policies/mjlab_stock_g1.yaml"
STOCK = REPO / "experiments/p1_stock_g1_s0/logs/rsl_rl/g1_velocity/2026-12-22_18-49-03"
N, A, NJ = 6, 31, 29
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}


def _fake_native(tmp_path, seed=0, in_dim=99) -> str:
    torch.manual_seed(seed)
    td = TensorDict({"actor": torch.randn(2, in_dim)}, batch_size=[2])
    m = MLPModel(td, {"actor": ["actor"]}, "actor", NJ, hidden_dims=(512, 256, 128), obs_normalization=True,
                 distribution_cfg=dict(DIST))
    with torch.no_grad():
        m.obs_normalizer._mean[:] = torch.randn(1, in_dim)
        m.obs_normalizer._std[:] = torch.rand(1, in_dim) + 0.5
        m.obs_normalizer._var[:] = m.obs_normalizer._std ** 2
    p = tmp_path / f"native{seed}.pt"
    torch.save({"actor_state_dict": m.state_dict()}, p)
    return str(p)


def _shuffled_spec(tmp_path) -> str:
    """Stock spec with the joint order reversed: exercises reordering by name."""
    d = yaml.safe_load(SPEC.read_text())
    d["joint_names"] = d["joint_names"][::-1]
    p = tmp_path / "rev.yaml"
    p.write_text(yaml.safe_dump(d))
    return str(p)


def _x(n=N, dim=ACTOR_DIM + 3, seed=1):
    return torch.randn(n, dim, generator=torch.Generator().manual_seed(seed))


def test_parse_and_lin_vel_flag(tmp_path):
    sp, ck = parse_source(f"{SPEC}:/a/b.pt")
    assert sp is not None and sp.robot == "g1" and ck == "/a/b.pt" and sp.needs_lin_vel
    assert parse_source("/a/model_29999.pt") == (None, "/a/model_29999.pt")
    assert needs_lin_vel([f"{SPEC}:x.pt"]) and not needs_lin_vel(["outputs/p1_v1_g1_s0/model_29999.pt"])


def test_native_obs_layout_and_reorder(tmp_path):
    net = ForeignNet(load_spec(_shuffled_spec(tmp_path)), _fake_native(tmp_path))
    x = _x()
    o = net.native_obs(x)
    assert o.shape == (N, 99)
    rev = list(range(NJ))[::-1]  # native joint j = slot rev[j] (G1 slots 0..28 in stock order, signs +1)
    torch.testing.assert_close(o[:, 0:3], x[:, 166:169])  # lin vel (G1 speed_scale 1)
    torch.testing.assert_close(o[:, 3:9], x[:, 0:6])
    torch.testing.assert_close(o[:, 9:38], x[:, 6:37][:, rev])
    torch.testing.assert_close(o[:, 38:67], x[:, 37:68][:, rev])
    torch.testing.assert_close(o[:, 67:96], x[:, 68:99][:, rev])
    torch.testing.assert_close(o[:, 96:99], x[:, 99:102])


def test_actions_back_to_slots(tmp_path):
    ck = _fake_native(tmp_path)
    a = ForeignNet(load_spec(SPEC), ck)
    b = ForeignNet(load_spec(_shuffled_spec(tmp_path)), ck)
    x = _x()
    ya = a(x)
    assert ya.shape == (N, A) and torch.all(ya[:, NJ:] == 0)  # K1-only head slots stay 0
    # Same weights, reversed native order: native output j now lands on slot rev[j].
    yb = b(x)
    nb = b.net(b.norm(b.native_obs(x)))
    torch.testing.assert_close(yb[:, :NJ], nb.flip(-1))


def test_requires_lin_vel_dims(tmp_path):
    net = ForeignNet(load_spec(SPEC), _fake_native(tmp_path))
    with pytest.raises(AssertionError):
        net(_x(dim=ACTOR_DIM))


@pytest.mark.skipif(not (STOCK / "model_29999.pt").exists(), reason="stock mjlab G1 checkpoint not present")
def test_stock_checkpoint_matches_its_onnx():
    ort = pytest.importorskip("onnxruntime")
    net = ForeignNet(load_spec(SPEC), str(STOCK / "model_29999.pt"))
    sess = ort.InferenceSession(str(STOCK / "2026-12-22_18-49-03.onnx"))
    x = _x(n=4)
    native = net.native_obs(x).numpy()
    want = np.concatenate([sess.run(None, {"obs": native[i : i + 1]})[0] for i in range(4)])
    got = net(x).detach().numpy()[:, :NJ]
    np.testing.assert_allclose(got, want, atol=1e-5)


def _obs(dim, n=N, n_sources=0):
    td = {"actor": _x(n, dim, seed=3), "slot_mask": torch.ones(n, A)}
    if n_sources > 1:
        td["source_id"] = torch.nn.functional.one_hot(torch.arange(n) % n_sources, n_sources).float()
    return TensorDict(td, batch_size=[n])


def _ours(tmp_path, seed=5) -> str:
    torch.manual_seed(seed)
    td = TensorDict({"actor": torch.randn(2, ACTOR_DIM)}, batch_size=[2])
    m = MLPModel(td, {"actor": ["actor"]}, "actor", A, hidden_dims=(512, 256, 128), obs_normalization=True,
                 distribution_cfg=dict(DIST))
    with torch.no_grad():
        m.obs_normalizer._std[:] = torch.rand(1, ACTOR_DIM) + 0.5
        m.obs_normalizer._std[0, 102:] = 0.0  # mask + descriptor constant, as in our sources
    p = tmp_path / f"ours{seed}.pt"
    torch.save({"actor_state_dict": m.state_dict()}, p)
    return str(p)


def _translator(srcs, dim, adapter_obs_dim=None):
    return TranslatorModel(_obs(dim, n_sources=len(srcs)), {"actor": ["actor"], "critic": ["actor"]}, "actor", A,
                           source_ckpts=srcs, hidden_dims=(512, 256, 128), obs_normalization=True,
                           distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3,
                                             "std_type": "scalar"},
                           adapter_obs_dim=adapter_obs_dim)


def test_translator_mixed_sources_zero_init(tmp_path):
    fs = f"{SPEC}:{_fake_native(tmp_path)}"
    m = _translator([_ours(tmp_path), fs], ACTOR_DIM + 3)
    assert m.mlp.obs_dim == ACTOR_DIM + 3
    assert torch.all(m.mlp.pin_mask[1] == 0)  # foreign source: nothing pinned
    assert torch.all(m.mlp.pin_mask[0, 166:] == 0) and torch.all(m.mlp.pin_mask[0, 102:166] == 1)
    x = _obs(ACTOR_DIM + 3)["actor"]
    m.mlp.fixed = 1
    torch.testing.assert_close(m.mlp(x), m.mlp.sources[1].mlp(x))  # zero-init: exactly the foreign policy


def test_adapter_gets_gradient_through_foreign_source(tmp_path):
    m = _translator([f"{SPEC}:{_fake_native(tmp_path)}"], ACTOR_DIM + 3)
    with torch.no_grad():
        for p in m.mlp.obs_res.parameters():
            p.add_(0.01)
    m.mlp(_obs(ACTOR_DIM + 3)["actor"]).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.mlp.obs_res.parameters())
    assert all(p.grad is None for p in m.mlp.sources[0].parameters())


def test_lin_vel_pass_through_for_adapters_trained_without_it(tmp_path):
    # X2-style adapters (166 dims) evaluated with a foreign source that needs lin vel: dims 166:169 pass through.
    m = _translator([f"{SPEC}:{_fake_native(tmp_path)}"], ACTOR_DIM + 3, adapter_obs_dim=ACTOR_DIM)
    assert m.mlp.norm._mean.shape[-1] == ACTOR_DIM
    a, b = _obs(ACTOR_DIM + 3)["actor"], _obs(ACTOR_DIM + 3)["actor"]
    b[:, 166:] += 1.0
    assert not torch.allclose(m.mlp(a), m.mlp(b))


def test_onnx_with_foreign_source(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    m = _translator([_ours(tmp_path), f"{SPEC}:{_fake_native(tmp_path)}"], ACTOR_DIM + 3)
    with torch.no_grad():
        for p in m.mlp.act_res.parameters():
            p.add_(0.05)
    m.mlp.fixed = 1
    om = m.as_onnx(verbose=False).eval()
    path = tmp_path / "t.onnx"
    torch.onnx.export(om, om.get_dummy_inputs(), str(path), input_names=om.input_names,
                      output_names=om.output_names, dynamo=False)
    x = _obs(ACTOR_DIM + 3)["actor"]
    sess = ort.InferenceSession(str(path))
    got = np.concatenate([sess.run(None, {"obs": x[i : i + 1].numpy()})[0] for i in range(N)])
    np.testing.assert_allclose(got, m.mlp(x).detach().numpy(), atol=1e-5, rtol=1e-5)
