"""T2: a pretrained G1 SONIC policy driving the Booster K1 through the fixed joint map only.

Per control step (50 Hz), all conversions by joint name through xembody.joint_map (slots use G1 angles):
  K1 reference clip  -> G1 reference: dof pos/vel mapped joint by joint (G1-only waist/wrists at 0 = G1
                        default), root orientation unchanged, root height scaled by G1/K1 nominal root height;
  K1 robot state     -> G1 proprio: joint pos/vel mapped the same way, minus the G1 default; base angular
                        velocity and gravity unchanged; last action rebuilt from the K1 action actually sent
                        (K1 target -> G1 target -> G1 action; G1-only joints 0), so the policy is a function of
                        the K1 obs only, exactly like the T5f translator at init;
  G1 action          -> G1 joint targets (default + scale * a) -> K1 joint targets by the map (clipped to K1
                        limits; K1-only head joints at their default) -> K1 normalized action.
No learning. The frozen translator (T5f) adds residual adapters around exactly this mapping.
"""
from __future__ import annotations

import numpy as np

from xembody import joint_map as jm
from xembody.sonic import g1_source as gs

# Nominal standing root heights: InitialStateCfg pos z in sonic-k1 robots/g1.py (0.76) and robots/k1.py (0.57).
G1_ROOT_Z, K1_ROOT_Z = 0.76, 0.57


class K1ToG1:
    """Joint conversions between K1 (IsaacLab order) and G1 (IsaacLab order), absolute angles."""

    def __init__(self, k1_il_joints: list[str], k1_default_il: np.ndarray, k1_scale_il: np.ndarray,
                 spec: gs.G1SonicSpec):
        self.m = jm.load()
        if list(k1_il_joints) != self.m.joint_names("k1", "isaaclab"):
            raise ValueError("K1 IsaacLab joint order differs from configs/joint_map.yaml")
        self.k1_def, self.k1_scale = np.asarray(k1_default_il), np.asarray(k1_scale_il)
        self.spec = spec

    def k1_to_g1(self, q_k1_il, kind: str = "pos"):
        s = self.m.to_slots(np.asarray(q_k1_il, dtype=np.float64), "k1", order="isaaclab", kind=kind)
        return self.m.from_slots(s, "g1", order="isaaclab", kind=kind, clip=False)

    def g1_to_k1(self, q_g1_il, kind: str = "pos", clip: bool = True):
        s = self.m.to_slots(np.asarray(q_g1_il, dtype=np.float64), "g1", order="isaaclab", kind=kind)
        q = self.m.from_slots(s, "k1", order="isaaclab", kind=kind, clip=clip)
        if kind == "pos":                                    # K1-only joints (head): hold their default
            k1_only = ~self.m.shared_mask()[self.m.slot_index("k1", self.m.joint_names("k1", "isaaclab"))[0]]
            q = np.where(k1_only, self.k1_def, q)
        return q

    def reference(self, clip: dict) -> dict:
        """G1-format reference from a K1 clip (sonic-k1 MotionLib arrays: dof_pos/dof_vel IsaacLab order)."""
        return {"dof_pos": self.k1_to_g1(clip["dof_pos"], "pos"),
                "dof_vel": self.k1_to_g1(clip["dof_vel"], "vel"),
                "root_quat": clip["body_quat"][:, 0],
                "root_z": clip["body_pos"][:, 0, 2] * (G1_ROOT_Z / K1_ROOT_Z)}

    def action_to_g1(self, a_k1: np.ndarray) -> np.ndarray:
        """K1 normalized action -> G1 normalized action on shared joints; G1-only joints 0 (their default)."""
        q_g1 = self.k1_to_g1(self.k1_def + self.k1_scale * np.asarray(a_k1, dtype=np.float64), "pos")
        a = (q_g1 - self.spec.default_il) / self.spec.action_scale_il
        g1_only = ~self.m.shared_mask()[self.m.slot_index("g1", self.m.joint_names("g1", "isaaclab"))[0]]
        return np.where(g1_only, 0.0, a).astype(np.float32)

    def action_to_k1(self, a_g1: np.ndarray) -> np.ndarray:
        q_g1 = self.spec.default_il + self.spec.action_scale_il * a_g1
        q_k1 = self.g1_to_k1(q_g1, "pos", clip=True)
        return ((q_k1 - self.k1_def) / self.k1_scale).astype(np.float32)


class T2Policy:
    """Stateful per-rollout policy: call reset(clip), then step(...) every control step."""

    def __init__(self, variant: str, k1_il_joints, k1_default_il, k1_scale_il):
        self.spec = gs.load_spec(variant)
        self.net = gs.G1SonicOnnx(self.spec)
        self.map = K1ToG1(k1_il_joints, k1_default_il, k1_scale_il, self.spec)
        self.hist = gs.G1Proprio()

    def reset(self, clip: dict):
        self.ref = self.map.reference(clip)
        self.hist.reset()
        self.last = np.zeros(29, dtype=np.float32)

    def step(self, n: int, q_k1_il, qd_k1_il, base_quat, ang_vel_b, gravity_b) -> np.ndarray:
        q_g1 = self.map.k1_to_g1(q_k1_il, "pos")
        self.hist.append(ang_vel=ang_vel_b, jpos=q_g1 - self.spec.default_il,
                         jvel=self.map.k1_to_g1(qd_k1_il, "vel"), action=self.last, gravity=gravity_b)
        a = self.net(gs.encoder_input(self.spec, self.ref, n, base_quat), self.hist.flat())
        a_k1 = self.map.action_to_k1(np.asarray(a, dtype=np.float32))
        self.last = self.map.action_to_g1(a_k1)
        return a_k1
