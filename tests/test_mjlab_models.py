"""Training models match the canonical models (AGENTS rule 8: report differences, never fix silently)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mjlab")

from xembody.robots import model_path  # noqa: E402


def _dyn(m):
    out = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:
            continue
        b = m.jnt_bodyid[j]
        out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = np.concatenate(
            [m.jnt_axis[j], m.jnt_range[j], m.body_pos[b], m.body_quat[b], [m.body_mass[b]], m.body_ipos[b], m.body_inertia[b]])
    return out


def test_g1_training_model_equals_rev_1_0():
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

    a, b = _dyn(mujoco.MjModel.from_xml_path(str(G1_XML))), _dyn(mujoco.MjModel.from_xml_path(str(model_path("g1"))))
    assert a.keys() == b.keys()
    for n in a:
        np.testing.assert_allclose(a[n], b[n], atol=1e-5, err_msg=n)


def test_k1_training_spec_keeps_official_dynamics():
    from xembody.envs.robots_mjlab import k1_spec

    a = _dyn(k1_spec().compile())
    b = _dyn(mujoco.MjModel.from_xml_path(str(model_path("k1"))))
    assert a.keys() == b.keys()
    for n in a:
        np.testing.assert_allclose(a[n], b[n], atol=1e-9, err_msg=n)
