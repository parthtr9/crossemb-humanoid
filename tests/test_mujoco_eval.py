"""CPU MuJoCo test-sim eval: training params copied by name, nominal robot stands, obs layout matches mjlab."""

import numpy as np
import pytest

pytest.importorskip("mjlab")
torch = pytest.importorskip("torch")

from xembody.envs import robots_mjlab as rm  # noqa: E402
from xembody.evaluation import mujoco_eval as me  # noqa: E402

K1_DEPLOY = {"Hip_Pitch": 30, "Hip_Roll": 35, "Hip_Yaw": 20, "Knee": 40, "Ankle_Pitch": 20, "Ankle_Roll": 20}


@pytest.fixture(scope="module", params=["g1", "k1"])
def tp(request):
    return request.param, me.training_params(request.param)


def test_training_params(tp):
    robot, p = tp
    n = len(p.joint_names)
    assert n == (29 if robot == "g1" else 22)
    assert np.all(p.kp > 0) and np.all(p.kd > 0) and np.all(p.action_scale > 0)
    # action scale rule 0.25 * effort / kp
    assert np.allclose(p.action_scale, 0.25 * p.effort / p.kp, rtol=1e-4)
    if robot == "k1":
        for j, e in zip(p.joint_names, p.effort):
            for key, lim in K1_DEPLOY.items():
                if key.lower() in j.lower():
                    assert e == pytest.approx(lim), (j, e)


def test_zero_action_tracks_mjlab_short(tp):
    """Neither sim holds a pose without a policy (both fall after ~1 s). Over the first 0.4 s of zero
    action the test sim must follow mjlab: same root height within 3 cm, both still upright."""
    robot, p = tp
    from xembody.envs.velocity import make_env
    from xembody.envs.wrappers import MaskedVecEnv

    env = MaskedVecEnv(make_env(robot, 1, "cpu", seed=0, play=True), robot=robot)
    u = env.unwrapped
    a = u.scene["robot"]
    env.reset()
    a.write_joint_state_to_sim(a.data.default_joint_pos.clone(), torch.zeros_like(a.data.default_joint_vel))
    rs = a.data.default_root_state.clone()
    a.write_root_link_pose_to_sim(rs[:, :7])
    a.write_root_link_velocity_to_sim(torch.zeros_like(rs[:, 7:]))
    for _ in range(20):
        env.step(torch.zeros(1, 31))
    z_ref = float(a.data.root_link_pose_w[0, 2])
    env.close()

    sim = me.TestSim(robot, p, delay_ms=20.0)
    assert not sim.model_force_cap
    sim.reset()
    for _ in range(20):
        sim.step(np.zeros(31))
    assert not sim.fallen()
    assert abs(sim.d.qpos[2] - z_ref) < 0.03, (sim.d.qpos[2], z_ref)


def test_obs_layout_matches_mjlab(tp):
    """At the default pose with zero velocity the test-sim obs equals the noise-free mjlab actor obs."""
    robot, p = tp
    from xembody.envs.velocity import make_env
    from xembody.envs.wrappers import MaskedVecEnv

    env = MaskedVecEnv(make_env(robot, 1, "cpu", seed=0, play=True), robot=robot)
    u = env.unwrapped
    a = u.scene["robot"]
    a.write_joint_state_to_sim(a.data.default_joint_pos.clone(), torch.zeros_like(a.data.default_joint_vel))
    rs = a.data.default_root_state.clone()
    a.write_root_link_pose_to_sim(rs[:, :7])
    a.write_root_link_velocity_to_sim(torch.zeros_like(rs[:, 7:]))
    u.sim.forward()
    cmd = np.array([0.3, -0.1, 0.2], dtype=np.float32)
    u.command_manager.get_term("twist").vel_command_b[:] = torch.as_tensor(cmd)
    ref = u.observation_manager.compute_group("actor")[0].numpy()
    env.close()

    sim = me.TestSim(robot, p)
    sim.reset()
    o = sim.obs(cmd.astype(np.float64))[0]
    assert o.shape == ref.shape == (166,)
    # joint pos are exactly 0 at the default pose; encoder bias is a startup DR in mjlab, so allow it
    assert np.allclose(o[6:37], ref[6:37], atol=0.03)
    assert np.allclose(o[3:6], ref[3:6], atol=1e-4)  # gravity
    assert np.allclose(o[37:], ref[37:], atol=1e-4)  # vel, action, command, mask, descriptor
