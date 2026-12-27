"""Phase 1 velocity evaluation in CPU MuJoCo (the test simulator; AGENTS: train in one sim, test in another).

Differences from training (mjlab + mujoco-warp on mjlab's own model files):
- the canonical robot files (G1 unitree_ros g1_29dof_rev_1_0.xml, K1 booster_assets K1_22dof.xml) with
  their own collision geometry, contact and solver settings and timestep (G1 2 ms, K1 1 ms);
- CPU MuJoCo (C), not mujoco-warp;
- explicit PD every physics step, torque clipped to the training effort limit;
- no domain randomization (nominal friction, gains, COM, encoder bias).

Kept equal to training, by joint name: kp, kd, effort limit, armature, joint damping and frictionloss
(read from the nominal training model), default joint pose and root height, action scale, and the
actor observation layout (slot space through `JointMap.slot_index`). The policy runs from ONNX.

Protocol and metrics match `velocity_eval` (mjlab): the same 64 held-out commands, 2 s settle and 10 s
hold, fall = root tilt > 70 deg (then error = |cmd| for the rest of the window), lin_err normalized by
the speed scale. One episode per command. Delay is applied to the joint targets in time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from xembody.evaluation.velocity_eval import HOLD_S, N_CMD, N_STAND, SETTLE_S, command_set

POLICY_DT = 0.02
FALL_ANGLE = math.radians(70.0)


@dataclass
class TrainParams:
    joint_names: list[str]
    kp: np.ndarray
    kd: np.ndarray
    effort: np.ndarray
    armature: np.ndarray
    damping: np.ndarray
    frictionloss: np.ndarray
    default_q: np.ndarray
    root_z: float
    action_scale: np.ndarray


def training_params(robot: str) -> TrainParams:
    """Nominal actuator and joint dynamics of the training model, by joint name (1-world CPU mjlab env)."""
    import mujoco
    import torch

    from xembody.envs.velocity import make_env

    env = make_env(robot, 1, "cpu", seed=0, play=True)
    u = env.unwrapped if hasattr(env, "unwrapped") else env
    m = u.sim.mj_model
    a = u.scene["robot"]
    names = list(a.joint_names)
    prefix = "robot/"
    kp, kd, eff = (np.zeros(len(names)) for _ in range(3))
    for i in range(m.nu):
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[i, 0]).removeprefix(prefix)
        j = names.index(jn)
        kp[j], kd[j], eff[j] = m.actuator_gainprm[i, 0], -m.actuator_biasprm[i, 2], m.actuator_forcerange[i, 1]
    dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + n)] for n in names]
    am = u.action_manager.get_term("joint_pos")
    sc = am._scale
    tnames = list(am._target_names)
    sc = sc[0].cpu().numpy() if torch.is_tensor(sc) else np.full(len(tnames), float(sc))
    scale = np.array([sc[tnames.index(n)] for n in names])  # action-term order -> joint order, by name
    tp = TrainParams(
        joint_names=names, kp=kp, kd=kd, effort=eff,
        armature=m.dof_armature[dof].copy(), damping=m.dof_damping[dof].copy(),
        frictionloss=m.dof_frictionloss[dof].copy(),
        default_q=a.data.default_joint_pos[0].cpu().numpy().copy(),
        root_z=float(a.data.default_root_state[0, 2]), action_scale=scale.copy())
    env.close()
    assert (tp.kp > 0).all() and (tp.effort > 0).all(), "missing actuator params"
    return tp


class TestSim:
    """One canonical robot in CPU MuJoCo, driven by slot-space actions."""

    def __init__(self, robot: str, tp: TrainParams, delay_ms: float = 0.0, lin_vel: bool = False):
        import mujoco

        from xembody.envs import robots_mjlab as rm
        from xembody.envs import slot_terms as st
        from xembody.joint_map import NUM_SLOTS, load as load_joint_map
        from xembody.robots import load_model

        self.robot, self.tp, self.mj = robot, tp, mujoco
        self.lin_vel = lin_vel  # append true lin vel / speed_scale (sim-only; translators with stock sources)
        m = self.m = load_model(robot)
        self.d = mujoco.MjData(m)
        spec = rm.SPECS[robot]
        J = mujoco.mjtObj.mjOBJ_JOINT
        jid = [mujoco.mj_name2id(m, J, n) for n in tp.joint_names]
        assert min(jid) >= 0, f"{robot}: training joint missing in canonical model"
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        m.dof_armature[self.vadr] = tp.armature
        m.dof_damping[self.vadr] = tp.damping
        m.dof_frictionloss[self.vadr] = tp.frictionloss
        # ctrl index per training joint (motor actuators, gear 1)
        act_j = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        self.ctrl = np.array([act_j[j] for j in jid])
        assert np.allclose(m.actuator_gear[self.ctrl, 0], 1.0)
        fl = m.actuator_forcelimited[self.ctrl].astype(bool)
        lim = m.actuator_forcerange[self.ctrl, 1]
        self.model_force_cap = bool(np.any(fl & (lim < tp.effort - 1e-6)))  # canonical clips below training

        jm = load_joint_map()
        slot, sign, _ = jm.slot_index(robot, tp.joint_names)
        self.slot, self.sign = np.asarray(slot), np.asarray(sign, dtype=np.float64)
        self.mask = np.asarray(jm.mask(robot), dtype=np.float32)
        self.nslot = NUM_SLOTS
        eff_slots = np.zeros(NUM_SLOTS)
        eff_slots[self.slot] = tp.effort
        self.descriptor = np.concatenate([[spec.mass / st.G1_MASS, spec.leg_length / rm.G1_LEG],
                                          eff_slots / 100.0]).astype(np.float32)
        self.speed = rm.speed_scale(robot)
        self.root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec.root_body)
        self.imu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec.imu_site)
        assert self.root >= 0 and self.imu >= 0
        self.dt = m.opt.timestep
        self.substeps = int(round(POLICY_DT / self.dt))
        self.delay_n = int(round(delay_ms / 1000.0 / self.dt))

    def reset(self):
        mj, m, d = self.mj, self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:3] = [0.0, 0.0, self.tp.root_z]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.qadr] = self.tp.default_q
        mj.mj_forward(m, d)
        self.last_action = np.zeros(self.nslot, dtype=np.float32)
        self.targets = [self.tp.default_q.copy() for _ in range(self.delay_n + 1)]

    def _root_rot(self) -> np.ndarray:
        return self.d.xmat[self.root].reshape(3, 3)

    def projected_gravity(self) -> np.ndarray:
        return self._root_rot().T @ np.array([0.0, 0.0, -1.0])

    def root_vel_b(self) -> tuple[np.ndarray, np.ndarray]:
        v = np.zeros(6)
        self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_BODY, self.root, v, 1)
        return v[3:], v[:3]  # lin, ang (root frame)

    def obs(self, cmd: np.ndarray) -> np.ndarray:
        v = np.zeros(6)
        self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_SITE, self.imu, v, 1)
        q = self.d.qpos[self.qadr] - self.tp.default_q
        qd = self.d.qvel[self.vadr]
        jp, jv = np.zeros(self.nslot), np.zeros(self.nslot)
        jp[self.slot] = self.sign * q
        jv[self.slot] = self.sign * qd
        parts = [v[:3], self.projected_gravity(), jp, jv, self.last_action * self.mask,
                 cmd / np.array([self.speed, self.speed, 1.0]), self.mask, self.descriptor]
        if self.lin_vel:
            parts.append(v[3:] / self.speed)
        return np.concatenate(parts).astype(np.float32)[None]

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply one 50 Hz action; return per-joint |torque| / effort at the last physics step (as mjlab eval)."""
        a = np.asarray(action, dtype=np.float64).reshape(-1) * self.mask
        self.last_action = a.astype(np.float32)
        target = self.tp.default_q + self.tp.action_scale * self.sign * a[self.slot]
        sat = np.zeros(len(target))  # overwritten each substep
        for _ in range(self.substeps):
            self.targets.append(target)
            tgt = self.targets.pop(0)
            q, qd = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
            tau = np.clip(self.tp.kp * (tgt - q) - self.tp.kd * qd, -self.tp.effort, self.tp.effort)
            sat = np.abs(tau) / self.tp.effort
            self.d.ctrl[self.ctrl] = tau
            self.mj.mj_step(self.m, self.d)
        return sat

    def fallen(self) -> bool:
        g = self.projected_gravity()
        return math.acos(max(-1.0, min(1.0, -g[2]))) > FALL_ANGLE or not np.isfinite(self.d.qpos).all()


def onnx_policy(path: str):
    import onnxruntime as ort

    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name

    def pi(o):
        return s.run(None, {name: o})[0]

    pi.in_dim = int(s.get_inputs()[0].shape[-1])  # 166, or 169 with lin vel
    return pi


def evaluate(robot: str, policy, delay_ms: float, tp: TrainParams | None = None) -> dict:
    from xembody.policies.foreign import ACTOR_DIM

    tp = tp or training_params(robot)
    sim = TestSim(robot, tp, delay_ms, lin_vel=getattr(policy, "in_dim", ACTOR_DIM) > ACTOR_DIM)
    cmds = command_set(robot).astype(np.float64)
    n_settle, n_hold = int(SETTLE_S / POLICY_DT), int(HOLD_S / POLICY_DT)
    lin, yaw, fell, sat_steps, sat_n = [], [], [], 0, 0
    for cmd in cmds:
        sim.reset()
        fallen, ls, ys = False, 0.0, 0.0
        for t in range(n_settle + n_hold):
            if not fallen:
                sat = sim.step(policy(sim.obs(cmd)))
                fallen = sim.fallen()
            if t < n_settle:
                continue
            if fallen:
                ls += np.linalg.norm(cmd[:2]) / sim.speed
                ys += abs(cmd[2])
                continue
            v, w = sim.root_vel_b()
            ls += np.linalg.norm(v[:2] - cmd[:2]) / sim.speed
            ys += abs(w[2] - cmd[2])
            sat_steps += int((sat >= 0.99).sum())
            sat_n += sat.size
        lin.append(ls / n_hold)
        yaw.append(ys / n_hold)
        fell.append(fallen)
    lin, yaw = np.array(lin), np.array(yaw)
    standing = np.arange(N_CMD) >= N_CMD - N_STAND
    return {"robot": robot, "delay_ms": delay_ms, "episodes": len(cmds), "sim": "mujoco-cpu",
            "lin_err": float(lin.mean()), "yaw_err": float(yaw.mean()), "fall_rate": float(np.mean(fell)),
            "torque_sat": (sat_steps / sat_n) if sat_n else None,
            "lin_err_standing": float(lin[standing].mean()),
            "model_force_cap_below_training": sim.model_force_cap}
