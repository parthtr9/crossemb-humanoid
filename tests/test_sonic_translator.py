"""T5f translator: the torch joint maps equal the numpy T2 maps, so the translator at init is T2."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xembody import joint_map as jm  # noqa: E402
from xembody.sonic import g1_source as gs  # noqa: E402

HAVE = (gs.CKPT_DIR / "observation_config.yaml").exists() and gs.PARAMS_HPP.exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="G1 SONIC files not present locally")


@pytest.fixture(scope="module")
def setup():
    from xembody.sonic.g1_on_k1 import K1ToG1
    from xembody.sonic.k1_mujoco_eval import load_sk_eval
    from xembody.sonic.translator import JointMaps

    p = load_sk_eval().K1Plant()
    spec = gs.load_spec("release")
    m = jm.load()
    lo, hi = m.limits("k1", "isaaclab")
    maps = JointMaps(p.default_pos, p.action_scale, lo, hi, spec.default_il, spec.action_scale_il)
    return maps, K1ToG1(p.il_joints, p.default_pos, p.action_scale, spec), spec, p


def t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def test_action_map_equals_t2(setup):
    maps, k2g, _, _ = setup
    a = np.random.default_rng(0).normal(0, 1.0, (64, 29)).astype(np.float32)
    ref = np.stack([k2g.action_to_k1(x) for x in a])
    assert np.allclose(maps.action_g1_to_k1(t(a)).numpy(), ref, atol=1e-5)


def test_last_action_rebuild_equals_t2(setup):
    maps, k2g, _, _ = setup
    a = np.random.default_rng(1).normal(0, 0.3, (64, 22)).astype(np.float32)
    ref = np.stack([k2g.action_to_g1(x) for x in a])
    assert np.allclose(maps.action_k1_to_g1(t(a)).numpy(), ref, atol=1e-5)


def test_action_round_trip_on_shared_joints(setup):
    maps, _, _, _ = setup
    m = jm.load()
    g1_shared = m.shared_mask()[m.slot_index("g1", m.joint_names("g1", "isaaclab"))[0]]
    a = torch.zeros(1, 29)
    a[:, torch.as_tensor(g1_shared)] = torch.randn(1, int(g1_shared.sum())) * 0.05  # small: no K1 limit clip
    back = maps.action_k1_to_g1(maps.action_g1_to_k1(a))
    assert torch.allclose(back[:, torch.as_tensor(g1_shared)], a[:, torch.as_tensor(g1_shared)], atol=1e-5)
    assert torch.all(back[:, ~torch.as_tensor(g1_shared)] == 0)


def test_actor_obs_map_equals_t2(setup):
    maps, k2g, spec, p = setup
    rng = np.random.default_rng(2)
    H, nk = 10, 22
    ang, grav = rng.normal(size=(H, 3)), rng.normal(size=(H, 3))
    q = rng.uniform(*jm.load().limits("k1", "isaaclab"), size=(H, nk))
    qd = rng.normal(size=(H, nk))
    act = rng.normal(0, 0.3, size=(H, nk))
    o = np.concatenate([ang.ravel(), (q - p.default_pos).ravel(), qd.ravel(), act.ravel(), grav.ravel()])
    g = maps.actor_obs_k1_to_g1(t(o)[None])[0].numpy()
    assert g.shape == (930,)
    jp = np.stack([k2g.k1_to_g1(x, "pos") - spec.default_il for x in q])
    jv = np.stack([k2g.k1_to_g1(x, "vel") for x in qd])
    ja = np.stack([k2g.action_to_g1(x) for x in act])
    ref = np.concatenate([ang.ravel(), jp.ravel(), jv.ravel(), ja.ravel(), grav.ravel()])
    assert np.allclose(g, ref, atol=1e-4)


def test_command_layout(setup):
    maps, k2g, _, _ = setup
    rng = np.random.default_rng(3)
    F, nk = 10, 22
    pos, vel = rng.normal(size=(F, nk)), rng.normal(size=(F, nk))
    c = np.concatenate([pos.ravel(), vel.ravel()])  # gear_sonic: [all F x N pos, all F x N vel]
    g = maps.command_k1_to_g1(t(c)[None])[0].numpy()
    assert g.shape == (F * 2 * 29,)
    ref = np.concatenate([np.stack([k2g.k1_to_g1(x, "pos") for x in pos]).ravel(),
                          np.stack([k2g.k1_to_g1(x, "vel") for x in vel]).ravel()])
    assert np.allclose(g, ref, atol=1e-5)


def test_batch_and_sequence_dims(setup):
    maps, _, _, _ = setup
    o = torch.randn(4, 24, 720)
    assert maps.actor_obs_k1_to_g1(o).shape == (4, 24, 930)
    assert maps.action_g1_to_k1(torch.randn(4, 24, 29)).shape == (4, 24, 22)


def test_inference_at_init_is_map_source_map(setup):
    """T5fInference with no T5f state (T2): exactly action_map(source(obs_map(o), cmd_map(c), anchor))."""
    from xembody.sonic.translator import T5fInference

    maps = setup[0]
    seen = {}

    def make_actor(_state):
        def actor(o_g1, tok_g1):
            seen["o"], seen["t"] = o_g1, tok_g1
            return np.tanh(o_g1[:, :29] + tok_g1[:, :29])
        return actor

    inf = T5fInference(maps, {}, make_actor, None)
    rng = np.random.default_rng(4)
    prop = rng.normal(size=(3, 720)).astype(np.float32)
    tok = rng.normal(size=(3, 10 * 50)).astype(np.float32)
    a = inf(prop, tok)
    tk = torch.as_tensor(tok).reshape(3, 10, 50)
    cmd = tk[..., :44].reshape(3, -1)
    o_g1 = maps.actor_obs_k1_to_g1(t(prop))
    t_g1 = torch.cat([maps.command_k1_to_g1(cmd).reshape(3, 10, 58), tk[..., 44:]], -1).reshape(3, -1)
    assert np.allclose(seen["o"], o_g1.numpy(), atol=1e-6) and np.allclose(seen["t"], t_g1.numpy(), atol=1e-6)
    ref = maps.action_g1_to_k1(torch.tanh(o_g1[:, :29] + t_g1[:, :29])).numpy()
    assert a.shape == (3, 22) and np.allclose(a, ref, atol=1e-5)
