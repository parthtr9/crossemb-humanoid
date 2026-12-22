"""Slot-space env terms against live mjlab envs (CPU, 2 worlds)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from xembody.joint_map import load  # noqa: E402

JM = load()


@pytest.fixture(scope="module", params=["g1", "k1"])
def env(request):
    from xembody.envs.velocity import make_env
    from xembody.envs.wrappers import MaskedVecEnv

    e = MaskedVecEnv(make_env(request.param, 2, "cpu", seed=0, play=True), robot=request.param)
    yield request.param, e
    e.close()


def test_joint_obs_match_joint_map(env):
    robot, e = env
    from xembody.envs import slot_terms as st

    u = e.unwrapped
    a = u.scene["robot"]
    names = list(a.joint_names)
    q = a.data.joint_pos.clone()
    rel = (q - a.data.default_joint_pos).numpy()
    got = st.slot_joint_pos(u, robot).numpy()
    # joint_map.to_slots uses absolute angles with offsets; relative obs use sign only.
    want = JM.to_slots(JM.from_names(rel, robot, names), robot, kind="vel")
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert np.all(got[:, ~JM.mask(robot)] == 0)


def test_action_maps_to_joint_targets(env):
    robot, e = env
    u = e.unwrapped
    term = u.action_manager.get_term("joint_pos")
    names = list(term.target_names)
    slot, sign, _ = JM.slot_index(robot, names)
    for s in np.where(JM.mask(robot))[0][:6]:
        act = torch.zeros(2, 31)
        act[:, s] = 1.0
        term.process_actions(act)
        delta = (term._processed_actions - term._offset)[0].numpy()
        j = int(np.where(slot == s)[0][0])
        scale = term._scale[0, j].item() if torch.is_tensor(term._scale) else term._scale
        assert delta[j] == pytest.approx(sign[j] * scale, rel=1e-5)
        assert np.count_nonzero(np.abs(delta) > 1e-9) == 1


def test_masked_actions_do_not_reach_env(env):
    robot, e = env
    e.reset()
    act = torch.zeros(2, 31)
    act[:, ~torch.as_tensor(JM.mask(robot))] = 3.0
    e.step(act)
    assert torch.all(e.unwrapped.action_manager.action == 0)


def test_observation_dims(env):
    robot, e = env
    obs = e.get_observations()
    assert obs["actor"].shape[-1] == 166
    assert torch.all(obs["slot_mask"][0] == torch.as_tensor(JM.mask(robot), dtype=torch.float32))
