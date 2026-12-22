"""Forward-kinematics helpers for joint-map derivation, tests and renders.

The root is fixed at the origin with identity orientation. Joint vectors are in
MuJoCo order (the model file's hinge order).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Body names per robot, by role. Taken from the official model files.
BODIES = {
    "g1": {
        "root": "pelvis",
        "torso": "torso_link",
        "shoulder": {"left": "left_shoulder_pitch_link", "right": "right_shoulder_pitch_link"},
        "upper_arm_top": {"left": "left_shoulder_roll_link", "right": "right_shoulder_roll_link"},
        "elbow": {"left": "left_elbow_link", "right": "right_elbow_link"},
        "hand": {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"},
        "hip": {"left": "left_hip_pitch_link", "right": "right_hip_pitch_link"},
        "foot": {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"},
    },
    "k1": {
        "root": "trunk",
        "torso": "trunk",
        "shoulder": {"left": "aaleft_shoulder_pitch_link", "right": "aaright_shoulder_pitch_link"},
        "upper_arm_top": {"left": "left_shoulder_roll_link", "right": "right_shoulder_roll_link"},
        "elbow": {"left": "left_elbow_yaw_link", "right": "right_elbow_yaw_link"},
        "hand": {"left": "left_elbow_yaw_link", "right": "right_elbow_yaw_link"},
        "hip": {"left": "left_hip_pitch_link", "right": "right_hip_pitch_link"},
        "foot": {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"},
    },
}

SIDES = ("left", "right")


@dataclass
class Kin:
    robot: str
    model: object = field(repr=False)
    data: object = field(repr=False)
    joint_names: list[str] = field(default_factory=list)
    lower: np.ndarray = field(default=None, repr=False)
    upper: np.ndarray = field(default=None, repr=False)
    hand_local: dict = field(default_factory=dict, repr=False)
    sole_local: dict = field(default_factory=dict, repr=False)
    _leg_length: float = 0.0

    @classmethod
    def load(cls, robot: str) -> "Kin":
        import mujoco

        from xembody.robots import load_model

        m = load_model(robot)
        d = mujoco.MjData(m)
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        names = [m.joint(j).name for j in hinges]
        assert [m.jnt_qposadr[j] for j in hinges] == list(range(7, 7 + len(hinges))), "unexpected qpos layout"
        k = cls(robot, m, d, names, m.jnt_range[hinges, 0].copy(), m.jnt_range[hinges, 1].copy())
        k.set_q(np.zeros(len(names)))
        b = BODIES[robot]
        k._leg_length = float(np.linalg.norm(k.pos(b["hip"]["left"]) - k.pos("left_ankle_pitch_link")))
        for s in SIDES:
            k.hand_local[s] = k._farthest_vertex_local(b["hand"][s], k.pos(b["elbow"][s]))
            k.sole_local[s] = k._sole_local(b["foot"][s])
        return k

    # ---- pose -------------------------------------------------------------
    def set_q(self, q: np.ndarray) -> None:
        import mujoco

        self.data.qpos[:] = 0
        self.data.qpos[3] = 1.0
        self.data.qpos[7:] = q
        mujoco.mj_kinematics(self.model, self.data)

    def bid(self, name: str) -> int:
        return self.model.body(name).id

    def pos(self, body: str) -> np.ndarray:
        return self.data.xpos[self.bid(body)].copy()

    def rot(self, body: str) -> np.ndarray:
        return self.data.xmat[self.bid(body)].reshape(3, 3).copy()

    def point(self, body: str, local: np.ndarray) -> np.ndarray:
        return self.pos(body) + self.rot(body) @ local

    def in_frame(self, frame_body: str, v: np.ndarray) -> np.ndarray:
        """Express a world-frame vector in a body's frame."""
        return self.rot(frame_body).T @ v

    def joint_axis_world(self, joint: str) -> np.ndarray:
        return self.data.xaxis[self.model.joint(joint).id].copy()

    def jidx(self, joint: str) -> int:
        return self.joint_names.index(joint)

    # ---- landmarks --------------------------------------------------------
    def hand_tip(self, side: str) -> np.ndarray:
        return self.point(BODIES[self.robot]["hand"][side], self.hand_local[side])

    def sole(self, side: str) -> np.ndarray:
        return self.point(BODIES[self.robot]["foot"][side], self.sole_local[side])

    def leg_length(self) -> float:
        """Hip-pitch origin to ankle-pitch origin at q=0 (AGENTS.md definition). Cached at load."""
        return self._leg_length

    def arm_vectors(self, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit vectors in the torso frame: upper arm, forearm, shoulder->hand."""
        b = BODIES[self.robot]
        top, el, sh, tip = self.pos(b["upper_arm_top"][side]), self.pos(b["elbow"][side]), self.pos(b["shoulder"][side]), self.hand_tip(side)
        f = b["torso"]
        return tuple(_unit(self.in_frame(f, v)) for v in (el - top, tip - el, tip - sh))

    def foot_vectors(self, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit vectors in the root frame: hip->sole, foot forward (x), foot up (z)."""
        b = BODIES[self.robot]
        f = b["root"]
        R = self.in_frame(f, self.rot(b["foot"][side]))
        return _unit(self.in_frame(f, self.sole(side) - self.pos(b["hip"][side]))), R[:, 0], R[:, 2]

    # ---- internals --------------------------------------------------------
    def _mesh_vertices_world(self, body: str) -> np.ndarray:
        import mujoco

        m, d, bid = self.model, self.data, self.bid(body)
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            out.append(m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        return np.concatenate(out)

    def _farthest_vertex_local(self, body: str, ref: np.ndarray) -> np.ndarray:
        v = self._mesh_vertices_world(body)
        tip = v[np.linalg.norm(v - ref, axis=1).argmax()]
        return self.rot(body).T @ (tip - self.pos(body))

    def _sole_local(self, body: str) -> np.ndarray:
        """Centre of the foot mesh footprint at its lowest height, in the foot frame."""
        v = self._mesh_vertices_world(body)
        p = np.array([v[:, 0].mean(), v[:, 1].mean(), v[:, 2].min()])
        return self.rot(body).T @ (p - self.pos(body))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1.0, 1.0))))
