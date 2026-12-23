"""rsl_rl VecEnv wrappers.

MaskedVecEnv: one mjlab env; zeroes masked action slots before the env sees them, so masked dims never
  reach the robot, the action-rate penalty or the previous-action observation.
MultiRobotVecEnv: several MaskedVecEnvs (one robot each, all on one device) concatenated along the batch
  axis into one VecEnv. Slot space makes their observation and action shapes identical. Episode logs are
  prefixed with the robot name.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict


def _masked_wrapper_cls():
    from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper

    class MaskedVecEnv(RslRlVecEnvWrapper):
        def __init__(self, env, robot: str, clip_actions: float | None = None, n_sources: int = 0):
            super().__init__(env, clip_actions=clip_actions)
            from xembody.joint_map import load

            self.robot = robot
            self.action_mask = torch.as_tensor(load().mask(robot), device=self.device, dtype=torch.float32)
            # Translator with several source policies (X2): constant one-hot obs group `source_id`,
            # env i -> source i % n_sources. Absent (n_sources < 2) for every other method.
            self.source_id = None
            if n_sources > 1:
                idx = torch.arange(self.num_envs, device=self.device) % n_sources
                self.source_id = torch.nn.functional.one_hot(idx, n_sources).float()

        def _tag(self, obs):
            if self.source_id is not None:
                obs["source_id"] = self.source_id
            return obs

        def get_observations(self):
            return self._tag(super().get_observations())

        def reset(self):
            obs, extras = super().reset()
            return self._tag(obs), extras

        def step(self, actions: torch.Tensor):
            obs, rew, dones, extras = super().step(actions * self.action_mask)
            return self._tag(obs), rew, dones, extras

    return MaskedVecEnv


MaskedVecEnv = _masked_wrapper_cls()


class MultiRobotVecEnv:
    """Concatenate per-robot VecEnvs along the env axis (rsl_rl VecEnv interface)."""

    def __init__(self, envs: list):
        from rsl_rl.env import VecEnv  # noqa: F401  (interface reference)

        self.envs = envs
        self.robots = [e.robot for e in envs]
        self.sizes = [e.num_envs for e in envs]
        self.num_envs = sum(self.sizes)
        self.device = envs[0].device
        assert all(e.device == self.device for e in envs)
        self.num_actions = envs[0].num_actions
        assert all(e.num_actions == self.num_actions for e in envs)
        self.max_episode_length = envs[0].max_episode_length
        assert all(e.max_episode_length == self.max_episode_length for e in envs), "episode lengths must match"
        self.cfg = envs[0].cfg
        self._splits = list(torch.cumsum(torch.tensor([0] + self.sizes), 0).tolist())

    # --- helpers ---
    def _cat(self, tds: list[TensorDict]) -> TensorDict:
        return TensorDict({k: torch.cat([td[k] for td in tds], 0) for k in tds[0].keys()}, batch_size=[self.num_envs])

    def _merge_extras(self, extras: list[dict]) -> dict:
        out: dict = {}
        log = {}
        for robot, ex in zip(self.robots, extras):
            for k, v in ex.get("log", {}).items():
                log[f"{robot}/{k}"] = v
        out["log"] = log
        if "time_outs" in extras[0]:
            out["time_outs"] = torch.cat([ex["time_outs"] for ex in extras], 0)
        return out

    def slice(self, i: int) -> slice:
        return slice(self._splits[i], self._splits[i + 1])

    # --- VecEnv interface ---
    @property
    def episode_length_buf(self) -> torch.Tensor:
        return torch.cat([e.episode_length_buf for e in self.envs], 0)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        for i, e in enumerate(self.envs):
            e.episode_length_buf = value[self.slice(i)]

    @property
    def unwrapped(self):
        return self.envs[0].unwrapped

    def get_observations(self) -> TensorDict:
        return self._cat([e.get_observations() for e in self.envs])

    def reset(self):
        res = [e.reset() for e in self.envs]
        return self._cat([r[0] for r in res]), self._merge_extras([r[1] for r in res])

    def step(self, actions: torch.Tensor):
        res = [e.step(actions[self.slice(i)]) for i, e in enumerate(self.envs)]
        obs = self._cat([r[0] for r in res])
        rew = torch.cat([r[1] for r in res], 0)
        dones = torch.cat([r[2] for r in res], 0)
        return obs, rew, dones, self._merge_extras([r[3] for r in res])

    def seed(self, seed: int = -1) -> int:
        return self.envs[0].seed(seed)

    def close(self) -> None:
        for e in self.envs:
            e.close()
