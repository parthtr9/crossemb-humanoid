"""MultiRobotVecEnv: shapes, robot routing and log prefixes (CPU, 2 worlds per robot)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")


def test_multi_robot_concat():
    from xembody.joint_map import load
    from xembody.training.train_velocity import build_env

    env = build_env(["g1", "k1"], 2, "cpu", seed=0)
    try:
        obs = env.get_observations()
        assert obs["actor"].shape == (4, 166)
        assert torch.equal(obs["robot_id"][:, 0], torch.tensor([1.0, 1.0, 0.0, 0.0]))
        jm = load()
        assert torch.equal(obs["slot_mask"][3], torch.as_tensor(jm.mask("k1"), dtype=torch.float32))
        obs, rew, dones, extras = env.step(torch.zeros(4, 31))
        assert rew.shape == (4,) and dones.shape == (4,)
        assert all(k.split("/")[0] in ("g1", "k1") for k in extras["log"])
        assert env.episode_length_buf.shape == (4,)
    finally:
        env.close()
