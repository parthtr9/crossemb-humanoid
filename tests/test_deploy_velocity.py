"""Hardware velocity deploy (deploy/velocity): obs/targets equal the MuJoCo test sim, limits, guards, dry run."""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "velocity"))

import runtime as rt  # noqa: E402

POL = {"g1": ROOT / "experiments/p1_v1_g1_s2/policy.onnx", "k1": ROOT / "experiments/p1_v1_k1_s2/policy.onnx"}


@pytest.fixture(scope="module", params=["g1", "k1"])
def setup(request):
    r = request.param
    if not POL[r].exists():
        pytest.skip("policy ONNX not present")
    from xembody.evaluation.mujoco_eval import TestSim, training_params

    tp = training_params(r)
    return r, tp, TestSim(r, tp), rt.Params(ROOT / "deploy/velocity" / f"params_{r}.json")


def test_params_match_training(setup):
    r, tp, ts, p = setup
    i = [tp.joint_names.index(n) for n in p.names]
    for a, b in ((p.kp, tp.kp), (p.kd, tp.kd), (p.effort, tp.effort), (p.default_q, tp.default_q), (p.action_scale, tp.action_scale)):
        np.testing.assert_allclose(a, b[i], rtol=0, atol=1e-6)


def test_obs_and_targets_equal_testsim(setup):
    r, tp, ts, p = setup
    pol = rt.VelocityPolicy(POL[r], p)
    rng = np.random.default_rng(0)
    i_tp = np.array([tp.joint_names.index(n) for n in p.names])
    ts.reset()
    for _ in range(5):
        ts.d.qpos[ts.qadr] = tp.default_q + rng.normal(0, 0.1, len(tp.default_q))
        ts.d.qvel[ts.vadr] = rng.normal(0, 1.0, len(tp.default_q))
        ts.d.qpos[3:7] = rng.normal(size=4); ts.d.qpos[3:7] /= np.linalg.norm(ts.d.qpos[3:7])
        ts.d.qvel[:6] = rng.normal(0, 0.5, 6)
        ts.mj.mj_forward(ts.m, ts.d)
        cmd = rng.normal(0, 0.5, 3)
        o_ref = ts.obs(cmd)
        v = np.zeros(6)
        ts.mj.mj_objectVelocity(ts.m, ts.d, ts.mj.mjtObj.mjOBJ_SITE, ts.imu, v, 1)
        q, dq = ts.d.qpos[ts.qadr][i_tp], ts.d.qvel[ts.vadr][i_tp]
        o = pol.obs(v[:3], ts.projected_gravity(), q, dq, cmd)
        np.testing.assert_allclose(o, o_ref, atol=1e-6)
        a = rng.normal(0, 1, 31).astype(np.float32)
        tgt = pol.targets(a)
        tgt_ref = tp.default_q + tp.action_scale * ts.sign * (a * ts.mask)[ts.slot]
        np.testing.assert_allclose(tgt, tgt_ref[i_tp], atol=1e-6)
        ts.last_action = (a * ts.mask).astype(np.float32)  # TestSim.step's update, for the next obs


def test_gravity_conventions():
    sys.path.insert(0, str(ROOT / "deploy/kits/sonic_k1_kit"))
    import sonic_k1 as sk

    rng = np.random.default_rng(1)
    for _ in range(20):
        rpy = rng.uniform(-0.6, 0.6, 3)
        np.testing.assert_allclose(rt.rpy_to_quat(*rpy), sk.rpy_to_quat(*rpy), atol=1e-12)
        g = rt.gravity_from_rpy(rpy)
        np.testing.assert_allclose(g, sk.quat_to_mat(sk.rpy_to_quat(*rpy)).T @ [0, 0, -1], atol=1e-12)
        # pitch forward (nose down, +pitch) -> gravity has +x in the body frame
    assert rt.gravity_from_rpy([0, 0.3, 0])[0] > 0 and abs(rt.tilt_of(rt.gravity_from_rpy([0.3, 0, 0])) - 0.3) < 1e-9


def test_limit_and_guards():
    p = rt.Params(ROOT / "deploy/velocity/params_k1.json")
    q = p.default_q.copy()
    dq = np.zeros(p.n)
    t, fl = rt.limit(p, p.hi + 1.0, q, dq, p.kp, p.kd)
    assert fl & 1 and np.all(t <= p.hi + 1e-9)
    tau = p.kp * (t - q) - p.kd * dq
    assert np.all(np.abs(tau) <= p.effort + 1e-6) and fl & 2
    g = np.array([0.0, 0.0, -1.0])
    rt.guard(p, g, q, dq, 1.0, 1.01)
    with pytest.raises(rt.Abort, match="stale"):
        rt.guard(p, g, q, dq, 1.0, 1.2)
    with pytest.raises(rt.Abort, match="tilt"):
        rt.guard(p, rt.gravity_from_rpy([0.0, math.radians(40), 0.0]), q, dq, 1.0, 1.0)
    bad = dq.copy(); bad[-1] = 50.0
    with pytest.raises(rt.Abort, match="joint speed"):
        rt.guard(p, g, q, bad, 1.0, 1.0)
    with pytest.raises(rt.Abort, match="non-finite"):
        rt.guard(p, g, q * np.nan, dq, 1.0, 1.0)


def test_rejects_sim_only_policy():
    p = rt.Params(ROOT / "deploy/velocity/params_k1.json")
    f = ROOT / "experiments/p1_b1_k1_s0/policy_src_s2.onnx"
    if not f.exists():
        pytest.skip("B1 ONNX not present")
    with pytest.raises(ValueError, match="sim-only"):
        rt.VelocityPolicy(f, p)


def test_g1_dry_run_never_publishes(monkeypatch):
    """G1Backend with a fake unitree_sdk2py: dry run must not create a publisher or write; live writes have CRC."""
    writes = []

    class Pub:
        def __init__(self, *a): pass
        def Init(self): pass
        def Write(self, c): writes.append(c.crc)

    class Sub:
        def __init__(self, *a): pass
        def Init(self, cb, n): self.cb = cb

    class MSC:
        def SetTimeout(self, t): pass
        def Init(self): pass
        def CheckMode(self): return 0, {"name": ""}

    class MC:
        mode = q = dq = tau = kp = kd = 0

    class Cmd:
        def __init__(self): self.motor_cmd = [MC() for _ in range(35)]; self.crc = 0

    class CRC:
        def Crc(self, c): return 1234

    mods = {
        "unitree_sdk2py": types.ModuleType("unitree_sdk2py"),
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": types.SimpleNamespace(MotionSwitcherClient=MSC),
        "unitree_sdk2py.core.channel": types.SimpleNamespace(ChannelFactoryInitialize=lambda *a: None,
                                                             ChannelPublisher=Pub, ChannelSubscriber=Sub),
        "unitree_sdk2py.idl.default": types.SimpleNamespace(unitree_hg_msg_dds__LowCmd_=Cmd),
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": types.SimpleNamespace(LowCmd_=object, LowState_=object),
        "unitree_sdk2py.utils.crc": types.SimpleNamespace(CRC=CRC),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    import backends

    z = np.zeros(29)
    for dry in (True, False):
        writes.clear()
        b = backends.G1Backend("lo", dry)
        b.mode_machine = 5
        b.enter_custom(z, z, z, lambda: False)
        assert b.send(z, z, z)
        b.damp("test")
        assert not b.send(z, z, z)
        b.close()
        if dry:
            assert b.pub is None and writes == []
        else:
            assert writes and all(c == 1234 for c in writes)


def test_g1_refuses_with_controller_active(monkeypatch):
    import backends

    b = backends.G1Backend.__new__(backends.G1Backend)
    b.controller = lambda: "ai_sport"
    with pytest.raises(RuntimeError, match="controller is active"):
        b.enter_custom(np.zeros(29), np.zeros(29), np.zeros(29), lambda: False)
