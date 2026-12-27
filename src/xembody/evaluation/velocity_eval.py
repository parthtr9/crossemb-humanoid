"""Phase 1 velocity evaluation in mjlab (the training simulator).

Held-out command set (seed 7, never used in training): 56 commands uniform in the robot's own command
range plus 8 standing commands. Each world tracks one fixed command for 12 s; error is measured over
t in [2, 12] s. A world that falls (fell_over termination) scores error = |cmd| for the rest of the
window, so falls are never dropped. No observation noise, no pushes; startup randomization (friction,
PD gains, COM, encoder bias) is sampled with the eval seed.

Metrics per robot: lin_err (mean |v_xy - cmd_xy| / speed scale), yaw_err (mean |w_z - cmd_z|),
fall_rate, torque_sat (fraction of actuator-steps at >= 99% of the effort limit).
"""

from __future__ import annotations

import numpy as np
import torch

N_CMD, N_STAND, CMD_SEED = 64, 8, 7
SETTLE_S, HOLD_S = 2.0, 10.0


def command_set(robot: str) -> np.ndarray:
    from xembody.envs import robots_mjlab as rm
    from xembody.envs.velocity import ANG_Z, G1_LIN_X, G1_LIN_Y

    k = rm.speed_scale(robot)
    rng = np.random.default_rng(CMD_SEED)  # same unit draws for both robots, scaled per robot
    u = rng.uniform(size=(N_CMD - N_STAND, 3))
    lo = np.array([G1_LIN_X[0] * k, G1_LIN_Y[0] * k, ANG_Z[0]])
    hi = np.array([G1_LIN_X[1] * k, G1_LIN_Y[1] * k, ANG_Z[1]])
    return np.concatenate([lo + u * (hi - lo), np.zeros((N_STAND, 3))], 0).astype(np.float32)


def eval_cfg(robot: str, delay_steps: int, actor_lin_vel: bool = False):
    import dataclasses

    from xembody.envs.velocity import make_cfg

    return apply_eval_overrides(make_cfg(robot, play=True, actor_lin_vel=actor_lin_vel), delay_steps)


def apply_eval_overrides(cfg, delay_steps: int):
    """Fixed commands (set by the eval loop) and a fixed actuator delay. Also used for stock mjlab tasks."""
    import dataclasses

    tw = cfg.commands["twist"]
    tw.resampling_time_range = (1e9, 1e9)
    tw.rel_standing_envs = tw.rel_heading_envs = tw.rel_forward_envs = 0.0
    tw.heading_command = False
    tw.ranges.heading = None
    ent = cfg.scene.entities["robot"]
    acts = tuple(dataclasses.replace(a, delay_min_lag=delay_steps, delay_max_lag=delay_steps, delay_hold_prob=0.0)
                 for a in ent.articulation.actuators)
    ent.articulation = dataclasses.replace(ent.articulation, actuators=acts)
    return cfg


@torch.no_grad()
def evaluate(robot: str, policy, num_envs: int, device: str, seed: int, delay_ms: float, cfg=None, wrap=None,
             actor_lin_vel: bool = False) -> dict:
    """`cfg`/`wrap` default to our slot-space task; pass a stock task cfg (already through
    `apply_eval_overrides`) and its VecEnv wrapper to score a stock policy with the same protocol."""
    from mjlab.envs import ManagerBasedRlEnv

    from xembody.envs import robots_mjlab as rm
    from xembody.envs.wrappers import MaskedVecEnv

    delay_steps = int(round(delay_ms / 5.0))  # 200 Hz physics
    cfg = cfg if cfg is not None else eval_cfg(robot, delay_steps, actor_lin_vel)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    wrap = wrap or (lambda e: MaskedVecEnv(e, robot=robot))
    env = wrap(ManagerBasedRlEnv(cfg=cfg, device=device))
    u = env.unwrapped
    tw = u.command_manager.get_term("twist")
    cmds = torch.as_tensor(command_set(robot), device=device)
    cmd = cmds[torch.arange(num_envs, device=device) % len(cmds)]
    robot_ent = u.scene["robot"]
    ctrl = robot_ent.indexing.ctrl_ids
    fr = u.sim.model.actuator_forcerange
    limit = (fr[:, ctrl, 1] if fr.dim() == 3 else fr[ctrl, 1].expand(num_envs, -1)).abs()

    obs, _ = env.reset()
    tw.vel_command_b[:] = cmd
    obs = env.get_observations()
    dt = u.step_dt
    n_settle, n_hold = int(SETTLE_S / dt), int(HOLD_S / dt)
    k = rm.speed_scale(robot)
    fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    lin_sum = torch.zeros(num_envs, device=device)
    yaw_sum = torch.zeros(num_envs, device=device)
    sat_sum, sat_n = 0.0, 0
    for t in range(n_settle + n_hold):
        act = policy(obs)
        obs, _, dones, extras = env.step(act)
        tw.vel_command_b[:] = cmd  # resets resample the command; keep it fixed
        fell = dones.bool() & ~extras["time_outs"].bool() if "time_outs" in extras else dones.bool()
        fallen |= fell
        if t < n_settle:
            continue
        v = robot_ent.data.root_link_lin_vel_b[:, :2]
        w = robot_ent.data.root_link_ang_vel_b[:, 2]
        e_lin = torch.linalg.norm(v - cmd[:, :2], dim=-1) / k
        e_yaw = (w - cmd[:, 2]).abs()
        lin_sum += torch.where(fallen, torch.linalg.norm(cmd[:, :2], dim=-1) / k, e_lin)
        yaw_sum += torch.where(fallen, cmd[:, 2].abs(), e_yaw)
        if True:
            f = robot_ent.data.actuator_force.abs()
            sat = (f >= 0.99 * limit).float()[~fallen]
            sat_sum += float(sat.sum())
            sat_n += sat.numel()
    env.close()
    lin = (lin_sum / n_hold).cpu().numpy()
    yaw = (yaw_sum / n_hold).cpu().numpy()
    return {"robot": robot, "delay_ms": delay_ms, "seed": seed, "num_envs": num_envs,
            "lin_err": float(lin.mean()), "yaw_err": float(yaw.mean()),
            "fall_rate": float(fallen.float().mean()),
            "torque_sat": (sat_sum / sat_n) if sat_n else None,
            "lin_err_standing": (float(lin[st].mean()) if (st := (np.arange(num_envs) % N_CMD) >= N_CMD - N_STAND).any() else None)}
