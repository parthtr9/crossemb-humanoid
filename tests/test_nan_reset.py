"""nan_detection termination: a world whose physics state goes NaN is reset (as a failure), not propagated."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")


@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_nan_world_resets_as_failure(robot):
    from xembody.training.train_velocity import build_env

    env = build_env([robot], 2, "cpu", seed=0)
    try:
        env.get_observations()
        u = env.unwrapped
        assert "nan_detection" in u.termination_manager.active_terms
        assert u.cfg.observations["critic"].nan_policy == "sanitize"
        assert u.cfg.observations["actor"].nan_policy == "disabled"  # actor NaN must still surface, not be hidden
        u.sim.data.qpos[0, 7] = float("nan")  # corrupt world 0 only
        obs, rew, dones, extras = env.step(torch.zeros(2, 31))
        assert bool(dones[0]) and not bool(extras["time_outs"][0])  # failure, not timeout -> eval counts a fall
        assert not bool(dones[1])  # healthy world untouched
        assert all(torch.isfinite(v).all() for v in obs.values())
        assert torch.isfinite(rew).all()
        assert torch.isfinite(u.sim.data.qpos).all()
    finally:
        env.close()
