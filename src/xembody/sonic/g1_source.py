"""Pretrained G1 SONIC policies as frozen sources (deploy ONNX: encoder + decoder).

Everything about a SONIC variant's interface is read from the files that define it, never typed in:
  - observation_config.yaml (HF nvidia/GEAR-SONIC, next to the ONNX): encoder feature names and order,
  - gear_sonic_deploy/.../policy_parameters.hpp (GR00T-WholeBodyControl): default angles, action scale and
    the lower-body / wrist index lists, all evaluated from the header.
Feature semantics follow the C++ gatherers in g1_deploy_onnx_ref.cpp (GetObservationRegistry):
  joint positions are absolute reference angles in IsaacLab order, frames t + k*step clamped to the clip end;
  anchor orientation is the first two columns of R(conj(left) * ref_root), flattened row-wise, with left =
  robot base quat (full) or its yaw-only part (heading); robot joint history is q - default, IsaacLab order,
  oldest first. Features the g1 encoder mode does not read (VR, SMPL) are zero.
"""
from __future__ import annotations

import ast
import operator
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from xembody import joint_map as jm

REPO = Path(__file__).resolve().parents[3]
GR00T = Path(os.environ.get("XEMBODY_GR00T_DIR", REPO / "third_party" / "GR00T-WholeBodyControl"))
PARAMS_HPP = GR00T / "gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp"
CKPT_DIR = Path(os.environ.get("XEMBODY_SONIC_CKPT", REPO / "checkpoints" / "gear-sonic"))
VARIANTS = {"release": "", "sonic_v1_1": "sonic_v1_1", "low_latency": "low_latency"}
HIST = 10

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(expr: str, ns: dict) -> float:
    """Arithmetic over numbers and earlier constants only."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            return ns[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(f"unsupported expression: {expr}")
    return ev(ast.parse(expr.strip(), mode="eval"))


def _strip_comments(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def load_deploy_params(path: Path = PARAMS_HPP) -> dict:
    """Constants and arrays of policy_parameters.hpp, evaluated (arrays as numpy, MuJoCo order as written)."""
    txt = _strip_comments(path.read_text())
    ns: dict = {}
    for name, expr in re.findall(r"const double (\w+)\s*=\s*([^;{]+);", txt):
        ns[name] = _eval(expr, ns)
    out = {}
    for m in re.finditer(r"const std::(array|vector)<(\w+)(?:,\s*\d+)?>\s+(\w+)\s*=\s*\{(.*?)\};", txt, flags=re.S):
        kind, name, body = m.group(2), m.group(3), m.group(4)
        items = [x for x in body.replace("\n", " ").split(",") if x.strip()]
        if kind == "int":
            out[name] = np.array([int(x) for x in items], dtype=np.int64)
        else:
            out[name] = np.array([_eval(x, ns) for x in items], dtype=np.float64)
    out["_constants"] = ns
    return out


# ---------------------------------------------------------------------------------------------- features
_FEAT = re.compile(r"^(?P<base>[a-z_0-9]+?)(?:_(?P<F>\d+)frame_step(?P<S>\d+))?$")


@dataclass
class Feature:
    name: str
    kind: str          # mode | jpos | jvel | rootz | ori | zeros
    frames: int = 1
    step: int = 1
    joints: np.ndarray | None = None   # IsaacLab indices (None = all 29)
    heading: bool = False
    size: int = 0


def parse_feature(name: str, params: dict) -> Feature:
    m = _FEAT.match(name)
    base, F, S = m.group("base"), int(m.group("F") or 1), int(m.group("S") or 1)
    lower = params["lower_body_joint_mujoco_order_in_isaaclab_index"]
    wrist = params["wrist_joint_isaaclab_order_in_isaaclab_index"]
    if base == "encoder_mode_4":
        return Feature(name, "mode", size=4)
    for prefix, kind in (("motion_joint_positions", "jpos"), ("motion_joint_velocities", "jvel")):
        if base.startswith(prefix):
            sub = base[len(prefix):]
            joints = {"": None, "_lowerbody": lower, "_wrists": wrist}[sub]
            n = 29 if joints is None else len(joints)
            return Feature(name, kind, F, S, joints, size=F * n)
    if base == "motion_root_z_position":
        return Feature(name, "rootz", F, S, size=F)
    if base in ("motion_anchor_orientation", "motion_anchor_orientation_heading"):
        return Feature(name, "ori", F, S, heading=base.endswith("heading"), size=F * 6)
    sizes = {"vr_3point_local_target": 9, "vr_3point_local_orn_target": 12, "smpl_joints": F * 72,
             "smpl_anchor_orientation": F * 6, "smpl_anchor_orientation_heading": F * 6}
    if base in sizes:
        return Feature(name, "zeros", F, S, size=sizes[base])
    raise KeyError(f"unknown SONIC encoder feature {name}")


@dataclass
class G1SonicSpec:
    variant: str
    features: list[Feature]
    default_il: np.ndarray          # G1 default angles, IsaacLab order
    action_scale_il: np.ndarray     # 0.25 * effort / kp, IsaacLab order
    encoder_path: Path = field(default=None)
    decoder_path: Path = field(default=None)

    @property
    def encoder_dim(self) -> int:
        return sum(f.size for f in self.features)


def g1_joint_constants(params: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """G1 default angles and action scale, IsaacLab order (from the deploy params; no ONNX files needed)."""
    params = params or load_deploy_params()
    perm = jm.load().perm("g1", "mujoco", "isaaclab")
    return params["default_angles"][perm], params["g1_action_scale"][perm]


def load_spec(variant: str = "release", ckpt_dir: Path = CKPT_DIR, params: dict | None = None) -> G1SonicSpec:
    d = Path(ckpt_dir) / VARIANTS[variant]
    cfg = yaml.safe_load((d / "observation_config.yaml").read_text())
    names = [o["name"] for o in cfg["encoder"]["encoder_observations"] if o.get("enabled", True)]
    params = params or load_deploy_params()
    m = jm.load()
    perm = m.perm("g1", "mujoco", "isaaclab")                  # x_il = x_mj[perm]
    return G1SonicSpec(variant, [parse_feature(n, params) for n in names],
                       params["default_angles"][perm], params["g1_action_scale"][perm],
                       d / "model_encoder.onnx", d / "model_decoder.onnx")


# --------------------------------------------------------------------------------------------- quaternions
def quat_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_to_mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def heading_quat(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def encoder_input(spec: G1SonicSpec, ref: dict, step: int, base_quat: np.ndarray) -> np.ndarray:
    """ref: dof_pos/dof_vel (T, 29, IsaacLab order, G1 angles), root_quat (T, 4 wxyz), root_z (T,)."""
    T = ref["dof_pos"].shape[0]
    parts = []
    for f in spec.features:
        idx = np.minimum(step + np.arange(f.frames) * f.step, T - 1)
        if f.kind == "mode":
            parts.append(np.zeros(4))                                   # mode_id 0 (g1), then 3 zeros
        elif f.kind in ("jpos", "jvel"):
            x = ref["dof_pos" if f.kind == "jpos" else "dof_vel"][idx]
            parts.append((x if f.joints is None else x[:, f.joints]).reshape(-1))
        elif f.kind == "rootz":
            parts.append(ref["root_z"][idx])
        elif f.kind == "ori":
            left = heading_quat(base_quat) if f.heading else base_quat
            rel = quat_mul(np.repeat(quat_conj(left)[None], len(idx), 0), ref["root_quat"][idx])
            parts.append(quat_to_mat(rel)[..., :2].reshape(-1))
        else:
            parts.append(np.zeros(f.size))
    x = np.concatenate(parts).astype(np.float32)
    assert x.shape[0] == spec.encoder_dim
    return x


class G1Proprio:
    """Decoder proprio: ang vel, joint pos rel, joint vel, last action, gravity; 10 frames each, oldest first.
    The first sample after reset fills every slot (IsaacLab CircularBuffer)."""

    TERMS = ("ang_vel", "jpos", "jvel", "action", "gravity")

    def __init__(self):
        self.buf = None

    def reset(self):
        self.buf = None

    def append(self, **t):
        new = [np.asarray(t[k], dtype=np.float32) for k in self.TERMS]
        if self.buf is None:
            self.buf = [np.repeat(x[None], HIST, 0) for x in new]
        else:
            self.buf = [np.concatenate([b[1:], x[None]], 0) for b, x in zip(self.buf, new)]

    def flat(self) -> np.ndarray:
        return np.concatenate([b.reshape(-1) for b in self.buf]).astype(np.float32)


class G1SonicOnnx:
    def __init__(self, spec: G1SonicSpec):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        mk = lambda p: ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])  # noqa
        self.enc, self.dec = mk(spec.encoder_path), mk(spec.decoder_path)
        w = self.enc.get_inputs()[0].shape[-1]
        if w != spec.encoder_dim:
            raise ValueError(f"{spec.variant}: encoder expects {w} inputs, observation_config gives "
                             f"{spec.encoder_dim}")

    def __call__(self, enc_in: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        tok = self.enc.run(None, {self.enc.get_inputs()[0].name: enc_in[None].astype(np.float32)})[0]
        x = np.concatenate([tok, proprio[None]], -1).astype(np.float32)
        return self.dec.run(None, {self.dec.get_inputs()[0].name: x})[0][0]
