"""V5 body randomization against live mjlab envs (CPU)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from xembody.envs import body_dr as bd  # noqa: E402
from xembody.envs import robots_mjlab as rm  # noqa: E402

N = 16


def _env(robot, body_dr):
    from xembody.envs.velocity import make_env
    from xembody.envs.wrappers import MaskedVecEnv

    return MaskedVecEnv(make_env(robot, N, "cpu", seed=0, play=True, body_dr=body_dr), robot=robot)


@pytest.fixture(scope="module", params=["g1", "k1"])
def dr_env(request):
    e = _env(request.param, True)
    yield request.param, e
    e.close()


@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_descriptor_matches_nominal_without_dr(robot):
    from xembody.envs import slot_terms as st

    e = _env(robot, False)
    u = e.unwrapped
    d_dr = bd.body_descriptor_dr(u, robot)
    d = st.body_descriptor(u, robot)
    e.close()
    # mass: model sum vs RobotSpec (Phase 0 value), within 0.1 %
    assert torch.allclose(d_dr[:, 0], d[:, 0], rtol=1e-3)
    assert torch.allclose(d_dr[:, 1:], d[:, 1:], atol=1e-5)


def test_ranges_and_descriptor(dr_env):
    robot, e = dr_env
    u = e.unwrapped
    s = bd._size(u)
    assert s.min() >= 0.9 and s.max() <= 1.1 and s.std() > 0.01
    d = bd.body_descriptor_dr(u, robot)
    spec = rm.SPECS[robot]
    assert torch.allclose(d[:, 1], spec.leg_length * s / rm.G1_LEG, atol=1e-6)
    ratio = d[:, 0] * bd.st.G1_MASS / spec.mass
    assert ratio.min() > 0.8 - 1e-3 and ratio.max() < 1.2 + 1e-3 and ratio.std() > 1e-3
    # each world's link offsets are one uniform scale of the defaults
    _, child = bd._robot_body_gids(u)
    bp = u.sim.model.body_pos[:, child]
    dflt = u.sim.get_default_field("body_pos")[child]
    nz = dflt.abs() > 1e-4
    r = bp[:, nz] / dflt[nz]
    assert torch.allclose(r, s[:, None].expand_as(r), atol=1e-5)
    # obs uses the per-world descriptor
    obs = e.get_observations()["actor"]
    assert torch.allclose(obs[:, -33:], d, atol=1e-5)


def test_scaled_robots_start_on_ground(dr_env):
    robot, e = dr_env
    u = e.unwrapped
    e.reset()
    a = u.scene["robot"]
    sid = [a.site_names.index(n) for n in rm.SPECS[robot].foot_sites]
    z = a.data.site_pos_w[:, sid, 2].min(-1).values
    # reset_base adds +1..5 cm (scaled); feet must not start below the floor nor far above it
    assert z.min() > -0.01, z
    assert z.max() < 0.08, z
