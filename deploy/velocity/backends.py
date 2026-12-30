"""Robot backends for run_velocity.py, one interface (joint arrays in SDK motor order):

    read()                     -> State or None
    enter_custom(q, kp, kd, cancelled)   start commanding: hold q with (kp, kd)
    send(q, kp, kd)            -> False once damped (nothing is sent after damp())
    damp(reason)               stop commanding, robot limp + damped. Any thread, any time, idempotent.
    now() / advance(t_next)    clock and wait for the next control tick (sim: step the physics)
    close()

Dry run (--dry-run): read state and run the policy, never publish a joint command, never change a mode.

K1Backend wraps the SONIC-K1 kit's BoosterK1 (robot.py, copied next to this file by make_kit.sh).
G1Backend is unitree_sdk2py low level (rt/lowstate in, rt/lowcmd out). It never changes the robot's mode:
it refuses to start while a Unitree controller is active (put the G1 in debug mode with the remote).
SimBackend (dev machine only) is the MuJoCo test sim with the robot driver's PD at the physics rate.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from runtime import gravity_from_quat, gravity_from_rpy

G1_DAMP_KD = 8.0  # unitree_rl_gym deploy_real create_damping_cmd: kp 0, kd 8


class State:
    __slots__ = ("gravity", "gyro", "q", "dq", "tau", "stamp")

    def __init__(self, gravity, gyro, q, dq, tau, stamp):
        self.gravity, self.gyro, self.q, self.dq, self.tau, self.stamp = gravity, gyro, q, dq, tau, stamp


# ----------------------------------------------------------------------------------------------- K1
class K1Backend:
    name = "k1 robot"

    def __init__(self, net: str, dry_run: bool):
        from robot import BoosterK1  # SONIC-K1 kit backend (dry-run gating verified 2026-12-30)

        self.b = BoosterK1(net, dry_run)
        self.dry = dry_run
        self.on_remote = None  # Booster remote damping goes through the firmware, not through us
        self._odom = None
        try:  # Booster's own odometry (read-only subscription on the kit's node), logged as a speed estimate
            from nav_msgs.msg import Odometry
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

            self.b.node.create_subscription(Odometry, "/odom", self._on_odom, QoSProfile(
                depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST))
        except Exception as e:  # noqa: BLE001
            print(f"[k1] no /odom logging: {e}")
        self._btn_prev = False
        try:  # Booster remote buttons -> damp (A/B/X/Y/back/start, rising edge), so the person holding the robot can stop it
            from booster_interface.msg import RemoteControllerState
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

            self.b.node.create_subscription(RemoteControllerState, "/remote_controller_state", self._on_remote, QoSProfile(
                depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST))
            self.remote_ok = True
        except Exception as e:  # noqa: BLE001
            self.remote_ok = False
            print(f"[k1] !! remote buttons will NOT damp: {e}")

    def _on_remote(self, m):
        pressed = bool(m.a or m.b or m.x or m.y or m.back or m.start)
        if pressed and not self._btn_prev and self.on_remote is not None:
            self.on_remote("remote button")
        self._btn_prev = pressed

    def _on_odom(self, m):
        import math as _m

        q = m.pose.pose.orientation
        yaw = _m.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        tw = m.twist.twist
        self._odom = (m.pose.pose.position.x, m.pose.pose.position.y, yaw, tw.linear.x, tw.linear.y, tw.angular.z, time.monotonic())

    def odom(self):
        o = self._odom
        if o is None:
            return None
        return np.array([*o[:6], time.monotonic() - o[6]])

    @property
    def mode(self):
        return self.b.mode

    def read(self):
        st = self.b.read()
        if st is None:
            return None
        return State(gravity_from_rpy(st.rpy), st.gyro, st.q, st.dq, st.tau, st.stamp)

    def enter_custom(self, q, kp, kd, cancelled):
        self.b.enter_custom(q, kp, kd, cancelled)

    def send(self, q, kp, kd):
        return self.b.send(q, kp, kd)

    def damp(self, reason):
        return self.b.damp(reason)

    def walk(self):
        """Hand the robot to Booster's own walking controller (it stands in place). Kit robot.py: stop commanding, kWalking."""
        return self.b.walk()

    def now(self):
        return time.monotonic()

    def advance(self, t_next):
        self.b.advance(t_next)

    def close(self):
        self.b.close()


# ----------------------------------------------------------------------------------------------- G1
class G1Backend:
    """Unitree G1 29-DoF (mode_machine read from lowstate; mode_pr 0 = PR ankle mode, as the SDK G1 example)."""

    name = "g1 robot"
    N = 29

    def __init__(self, iface: str, dry_run: bool):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.dry = dry_run
        ChannelFactoryInitialize(0, iface)
        self._state, self._lock = None, threading.Lock()
        self.mode_machine = None
        self.on_remote = None
        self._remote_prev = False
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)
        self.pub = None if dry_run else ChannelPublisher("rt/lowcmd", LowCmd_)
        if self.pub is not None:
            self.pub.Init()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.crc = CRC()
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()
        self._cmd_lock = threading.RLock()
        self.active = False
        self.damped = False
        self.mode = "unknown (not touched)"
        self._damp_thread = None

    def _on_state(self, m):
        st = State(gravity_from_quat(m.imu_state.quaternion), np.array(m.imu_state.gyroscope, float),
                   np.array([m.motor_state[i].q for i in range(self.N)], float),
                   np.array([m.motor_state[i].dq for i in range(self.N)], float),
                   np.array([m.motor_state[i].tau_est for i in range(self.N)], float), time.monotonic())
        with self._lock:
            self._state = st
            if self.mode_machine is None:
                self.mode_machine = int(m.mode_machine)
        # remote: select (byte 2 bit 3) or B (byte 3 bit 1), layout of unitree_sdk2py utils/joystick.py
        r = m.wireless_remote
        pressed = bool((r[2] >> 3) & 1) or bool((r[3] >> 1) & 1)
        if pressed and not self._remote_prev and self.on_remote is not None:
            self.on_remote("remote select/B")
        self._remote_prev = pressed

    def read(self):
        with self._lock:
            return self._state

    def controller(self) -> str:
        """Name of the active Unitree high-level controller, '' in debug mode. Read-only RPC."""
        try:
            code, result = self.msc.CheckMode()
            if code != 0 or result is None:
                return f"?? CheckMode returned code {code}"
            return result.get("name", "") or ""
        except Exception as e:  # noqa: BLE001
            return f"?? CheckMode failed: {e}"

    def _publish(self, q, kp, kd):
        c = self.cmd
        c.mode_pr = 0
        c.mode_machine = self.mode_machine
        for i in range(self.N):
            mc = c.motor_cmd[i]
            mc.mode, mc.q, mc.dq, mc.tau, mc.kp, mc.kd = 1, float(q[i]), 0.0, 0.0, float(kp[i]), float(kd[i])
        c.crc = self.crc.Crc(c)
        self.pub.Write(c)

    def enter_custom(self, q, kp, kd, cancelled):
        name = self.controller()
        if name:
            raise RuntimeError(f"a Unitree controller is active ({name!r}): with the G1 in the gantry, put it in "
                               "damping, then debug mode with the remote (L2+R2). This program never switches modes.")
        if self.mode_machine is None:
            raise RuntimeError("no rt/lowstate yet")
        with self._cmd_lock:
            if cancelled() or self.damped:
                raise RuntimeError("cancelled")
            self.active = True
            if self.dry:
                self.mode = "debug (dry run: nothing sent)"
                return
            self._publish(q, kp, kd)
            self.mode = "LOW-LEVEL (commanding)"

    def send(self, q, kp, kd):
        with self._cmd_lock:
            if not self.active:
                return False
            if not self.dry:
                self._publish(q, kp, kd)
            return True

    def damp(self, reason):
        with self._cmd_lock:
            was = self.active
            self.active = False
            if self.damped:
                return was
            self.damped = True
            if self.dry:
                self.mode = "DAMPING (dry run: nothing sent)"
                return was
            self.mode = f"DAMPING kp 0 kd {G1_DAMP_KD:g}"
        if self.pub is not None and self.mode_machine is not None:
            def loop():  # keep sending damping until close(); the drivers hold the last command after that
                kp0, kd = np.zeros(self.N), np.full(self.N, G1_DAMP_KD)
                while not getattr(self, "_closing", False):
                    st = self.read()
                    self._publish(st.q if st is not None else np.zeros(self.N), kp0, kd)
                    time.sleep(0.02)
            self._damp_thread = threading.Thread(target=loop, daemon=True)
            self._damp_thread.start()
        return was

    def now(self):
        return time.monotonic()

    def advance(self, t_next):
        while True:
            dt = t_next - time.monotonic()
            if dt <= 0:
                return
            time.sleep(min(dt, 0.002) if dt > 0.003 else 0.0002)

    def close(self):
        if self.active:
            self.damp("close")
        time.sleep(0.2)
        self._closing = True
        if self._damp_thread is not None:
            self._damp_thread.join(timeout=1.0)


# ----------------------------------------------------------------------------------------------- sim
class SimBackend:
    """MuJoCo test sim (canonical robot file, training dynamics by name), robot driver PD at the physics rate, torque
    capped at the training effort. Fixed gantry: a rope from a point 1 m above an attachment 0.2 m above the root
    body origin, with `belt_slack` of play (None = no gantry); it holds the robot upright when limp, like the
    real rig. Before enter_custom the drivers hold the default pose; damp() = kp 0, kd 2. Sim clock."""

    name = "sim"

    def __init__(self, robot: str, params, realtime: bool = False, viewer: bool = False, dry_run: bool = False,
                 belt_slack: float | None = 0.08):
        from xembody.evaluation.mujoco_eval import TestSim, training_params

        self.tp = training_params(robot)
        self.ts = TestSim(robot, self.tp)
        self.ts.reset()
        self.p = params
        self.i_tp = np.array([self.tp.joint_names.index(n) for n in params.names])  # SDK j -> TestSim index
        self.dry = dry_run
        self.realtime = realtime
        self.t = 0.0
        self.target, self.kp, self.kd = params.default_q.copy(), params.kp.copy(), params.kd.copy()
        self.active, self.damped, self.mode = False, False, "standing (sim)"
        self.on_remote = None
        self.viewer = None
        if viewer:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.ts.m, self.ts.d)
        self.belt_slack = belt_slack
        if belt_slack is not None:
            self.ts.mj.mj_forward(self.ts.m, self.ts.d)
            self.anchor = self._attach() + np.array([0.0, 0.0, 1.0])
            self.rope = 1.0 + belt_slack
        self.belt_force_max = 0.0
        self.wall0 = time.monotonic()

    def _attach(self):
        d, r = self.ts.d, self.ts.root
        return d.xpos[r] + d.xmat[r].reshape(3, 3) @ np.array([0.0, 0.0, 0.2])

    def _belt(self):
        ts, mj, d = self.ts, self.ts.mj, self.ts.d
        d.qfrc_applied[:] = 0
        if self.belt_slack is None:
            return
        p = self._attach()
        r = self.anchor - p
        dist = float(np.linalg.norm(r))
        if dist > self.rope:
            u = r / dist
            v = np.zeros(6)
            mj.mj_objectVelocity(ts.m, d, mj.mjtObj.mjOBJ_BODY, ts.root, v, 0)
            vp = v[3:] + np.cross(v[:3], p - d.xpos[ts.root])
            f = max(0.0, 4000.0 * (dist - self.rope) + 150.0 * float(vp @ -u)) * u
            if self.active:
                self.belt_force_max = max(self.belt_force_max, float(np.linalg.norm(f)))
            mj.mj_applyFT(ts.m, d, f, np.zeros(3), p, ts.root, d.qfrc_applied)

    def _q(self):
        d = self.ts.d
        return d.qpos[self.ts.qadr][self.i_tp].copy(), d.qvel[self.ts.vadr][self.i_tp].copy()

    def read(self):
        ts = self.ts
        v = np.zeros(6)
        ts.mj.mj_objectVelocity(ts.m, ts.d, ts.mj.mjtObj.mjOBJ_SITE, ts.imu, v, 1)
        q, dq = self._q()
        return State(ts.projected_gravity(), v[:3].copy(), q, dq, np.zeros(len(q)), self.t)

    def enter_custom(self, q, kp, kd, cancelled):
        if cancelled():
            raise RuntimeError("cancelled")
        self.active, self.mode = True, "CUSTOM (sim)"
        if not self.dry:
            self.target, self.kp, self.kd = np.asarray(q, float), np.asarray(kp, float), np.asarray(kd, float)

    def send(self, q, kp, kd):
        if not self.active:
            return False
        if not self.dry:
            self.target, self.kp, self.kd = np.asarray(q, float), np.asarray(kp, float), np.asarray(kd, float)
        return True

    def damp(self, reason):
        was = self.active
        self.active, self.damped, self.mode = False, True, "DAMPING (sim)"
        if not self.dry:
            self.kp, self.kd = np.zeros(self.p.n), np.full(self.p.n, 2.0)
        return was

    def now(self):
        return self.t

    def advance(self, t_next):
        ts, mj = self.ts, self.ts.mj
        while self.t < t_next - 1e-9:
            q, dq = self._q()
            tau = np.clip(self.kp * (self.target - q) - self.kd * dq, -self.p.effort, self.p.effort)
            ctrl = np.zeros(len(q))
            ctrl[:] = tau
            ts.d.ctrl[ts.ctrl[self.i_tp]] = ctrl
            self._belt()
            mj.mj_step(ts.m, ts.d)
            self.t += ts.dt
        if self.viewer is not None:
            self.viewer.sync()
        if self.realtime:
            dt = self.wall0 + self.t - time.monotonic()
            if dt > 0:
                time.sleep(dt)

    def odom(self):
        """Ground-truth root pose / body-frame velocity (sim), same layout as K1Backend.odom()."""
        ts = self.ts
        lv, av = ts.root_vel_b()
        R = ts._root_rot()
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        x, y = ts.d.xpos[ts.root][:2]
        return np.array([x, y, yaw, lv[0], lv[1], av[2], 0.0])

    def root_height(self):
        return float(self.ts.d.xpos[self.ts.root][2])

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
