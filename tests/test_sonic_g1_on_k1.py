"""T2 (G1 SONIC on K1 through the joint map): interface parsing and joint conversions."""
import numpy as np
import pytest

from xembody import joint_map as jm
from xembody.sonic import g1_source as gs

HAVE_CKPT = (gs.CKPT_DIR / "observation_config.yaml").exists()
HAVE_HPP = gs.PARAMS_HPP.exists()
pytestmark = pytest.mark.skipif(not (HAVE_CKPT and HAVE_HPP), reason="G1 SONIC files not present locally")


@pytest.fixture(scope="module")
def plant():
    from xembody.sonic.k1_mujoco_eval import load_sk_eval

    return load_sk_eval().K1Plant()


@pytest.fixture(scope="module")
def k2g(plant):
    from xembody.sonic.g1_on_k1 import K1ToG1

    return K1ToG1(plant.il_joints, plant.default_pos, plant.action_scale, gs.load_spec("release"))


def test_deploy_action_scale_formula():
    p = gs.load_deploy_params()
    c = p["_constants"]
    # every joint's scale is 0.25 * effort / stiffness of one of the four motor types
    pairs = {0.25 * c[f"EFFORT_LIMIT_{m}"] / c[f"STIFFNESS_{m}"] for m in ("5020", "7520_14", "7520_22", "4010")}
    assert all(any(abs(s - v) < 1e-12 for v in pairs) for s in p["g1_action_scale"])
    assert p["g1_action_scale"].shape == (29,) and np.all(p["g1_action_scale"] > 0)


@pytest.mark.parametrize("variant,width", [("release", 1762), ("sonic_v1_1", 1751), ("low_latency", 1247)])
def test_encoder_width_matches_onnx(variant, width):
    spec = gs.load_spec(variant)
    assert spec.encoder_dim == width
    onnx = pytest.importorskip("onnxruntime")
    s = onnx.InferenceSession(str(spec.encoder_path), providers=["CPUExecutionProvider"])
    assert s.get_inputs()[0].shape[-1] == width


def test_sonic_joint_order_is_ours(plant):
    m = jm.load()
    assert plant.il_joints == m.joint_names("k1", "isaaclab")
    assert [plant.il_joints[i] for i in plant.i2m] == m.joint_names("k1", "mujoco")


def test_shared_round_trip_and_g1_only_default(k2g, plant):
    m = jm.load()
    rng = np.random.default_rng(0)
    lo, hi = m.limits("k1", "isaaclab")
    q = rng.uniform(lo, hi)
    g = k2g.k1_to_g1(q)
    back = k2g.g1_to_k1(g, clip=False)
    slots = m.slot_index("k1", plant.il_joints)[0]
    shared = m.shared_mask()[slots]
    assert np.allclose(back[shared], q[shared])
    assert np.allclose(back[~shared], plant.default_pos[~shared])           # K1 head held at default
    g1_only = ~m.shared_mask()[m.slot_index("g1", m.joint_names("g1", "isaaclab"))[0]]
    assert g1_only.sum() == 9 and np.allclose(g[g1_only], 0.0)              # waist + wrists at G1 default (0)
    assert np.allclose(k2g.spec.default_il[g1_only], 0.0)


def test_action_zero_maps_to_g1_default_pose(k2g, plant):
    a = k2g.action_to_k1(np.zeros(29))
    q_k1 = plant.default_pos + plant.action_scale * a
    assert np.allclose(q_k1, k2g.g1_to_k1(k2g.spec.default_il, clip=True), atol=1e-6)


def test_action_direction_follows_map(k2g, plant):
    m = jm.load()
    il = m.joint_names("g1", "isaaclab")
    j = il.index("left_knee_joint")
    a = np.zeros(29)
    a[j] = 0.5
    dq = plant.default_pos + plant.action_scale * (k2g.action_to_k1(a) - k2g.action_to_k1(np.zeros(29)))
    dq = dq - plant.default_pos
    s, sign, _ = m.slot_index("g1", ["left_knee_joint"])
    k = [i for i, n in enumerate(plant.il_joints) if m.slot_index("k1", [n])[0][0] == s[0]][0]
    ks = m.slot_index("k1", [plant.il_joints[k]])[1][0]
    assert np.sign(dq[k]) == np.sign(sign[0] * ks * a[j]) and abs(dq[k]) > 0


def test_anchor_orientation_identity_and_heading():
    spec = gs.load_spec("sonic_v1_1")
    T = 20
    yaw = 0.7
    q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    ref = {"dof_pos": np.zeros((T, 29)), "dof_vel": np.zeros((T, 29)), "root_quat": np.tile(q_yaw, (T, 1)),
           "root_z": np.full(T, 0.76)}
    x = gs.encoder_input(spec, ref, 0, q_yaw)
    f = next(f for f in spec.features if f.kind == "ori" and f.frames == 1)
    off = sum(g.size for g in spec.features[: spec.features.index(f)])
    assert np.allclose(x[off:off + 6], [1, 0, 0, 1, 0, 0], atol=1e-6)     # base == ref: identity
    # heading variant ignores robot pitch: tilt the base, keep yaw -> still identity
    tilt = gs.quat_mul(q_yaw, np.array([np.cos(0.2), np.sin(0.2), 0, 0]))
    x2 = gs.encoder_input(spec, ref, 0, tilt)
    assert np.allclose(x2[off:off + 6], [1, 0, 0, 1, 0, 0], atol=1e-6)


def test_feature_frames_clamp_to_clip_end():
    spec = gs.load_spec("release")
    T = 7
    ref = {"dof_pos": np.arange(T)[:, None] * np.ones((T, 29)), "dof_vel": np.zeros((T, 29)),
           "root_quat": np.tile([1.0, 0, 0, 0], (T, 1)), "root_z": np.arange(T, dtype=float)}
    x = gs.encoder_input(spec, ref, 3, np.array([1.0, 0, 0, 0]))
    f = next(f for f in spec.features if f.kind == "rootz" and f.frames == 10)
    off = sum(g.size for g in spec.features[: spec.features.index(f)])
    assert np.allclose(x[off:off + 10], [3] + [6] * 9)                       # t+5, t+10, ... clamp to T-1
