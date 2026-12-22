"""Phase 0 joint-map tests (AGENTS.md "Required tests").

Run: uv run pytest tests -q -s     (-s prints the measured numbers)
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from xembody.joint_map import DEFAULT_PATH, NUM_SLOTS, load

jm = load()
RNG_SEED = 0

# ---------------------------------------------------------------------------
# Upstream index arrays, copied verbatim (independent of configs/joint_map.yaml)
# ---------------------------------------------------------------------------
# GR00T-WholeBodyControl gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp:100,103
G1_ISAACLAB_TO_MUJOCO = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]
G1_MUJOCO_TO_ISAACLAB = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
# sonic-k1 gear_sonic/envs/manager_env/robots/k1.py:84,88
K1_ISAACLAB_TO_MUJOCO = [0, 5, 1, 6, 10, 14, 2, 7, 11, 15, 3, 8, 12, 16, 18, 20, 4, 9, 13, 17, 19, 21]
K1_MUJOCO_TO_ISAACLAB = [0, 2, 6, 10, 16, 1, 3, 7, 11, 17, 4, 8, 12, 18, 5, 9, 13, 19, 14, 20, 15, 21]
# unitree_sdk2 example/g1/low_level/g1_ankle_swing_example.cpp:89 G1JointIndex (0..28)
G1_SDK = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
          "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
          "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
          "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
          "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
          "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


def _rand_q(robot, n=256, seed=RNG_SEED):
    lo, hi = jm.limits(robot)
    return np.random.default_rng(seed).uniform(lo, hi, size=(n, len(lo)))


def _intersection_slots(n=256, seed=RNG_SEED):
    """Random slots inside the range both robots reach (no clipping on either)."""
    lg, hg = jm.slot_limits("g1")
    lk, hk = jm.slot_limits("k1")
    sh, mg, mk = jm.shared_mask(), jm.mask("g1"), jm.mask("k1")
    lo = np.where(sh, np.maximum(lg, lk), np.where(mg, lg, lk))
    hi = np.where(sh, np.minimum(hg, hk), np.where(mg, hg, hk))
    assert (lo < hi).all()
    return np.random.default_rng(seed).uniform(lo, hi, size=(n, NUM_SLOTS))


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------
def test_slot_counts():
    assert NUM_SLOTS == 31
    assert jm.shared_mask().sum() == 20
    assert (jm.mask("g1") & ~jm.mask("k1")).sum() == 9
    assert (jm.mask("k1") & ~jm.mask("g1")).sum() == 2
    assert jm.num_joints("g1") == 29 and jm.num_joints("k1") == 22


# 1. Round trip on shared joints ---------------------------------------------
@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_round_trip_same_robot(robot):
    q = _rand_q(robot)
    np.testing.assert_allclose(jm.from_slots(jm.to_slots(q, robot), robot), q, atol=1e-12)
    dq = np.random.default_rng(1).normal(size=q.shape)
    np.testing.assert_allclose(jm.from_slots(jm.to_slots(dq, robot, kind="vel"), robot, kind="vel"), dq, atol=1e-12)


def test_round_trip_cross_robot_shared():
    s = _intersection_slots()
    sh = jm.shared_mask()
    qk = jm.from_slots(s, "k1")
    qg = jm.from_slots(jm.to_slots(qk, "k1"), "g1")
    np.testing.assert_allclose(jm.to_slots(qg, "g1")[:, sh], s[:, sh], atol=1e-12)


# 2. Masked slots stay zero and get no gradient -------------------------------
@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_masked_slots_zero_numpy(robot):
    s = jm.to_slots(_rand_q(robot), robot)
    assert np.all(s[:, ~jm.mask(robot)] == 0.0)


@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_masked_slots_zero_and_no_grad_torch(robot):
    torch = pytest.importorskip("torch")
    m = torch.as_tensor(jm.mask(robot))
    q = torch.tensor(_rand_q(robot, 8), dtype=torch.float32, requires_grad=True)
    s = jm.to_slots(q, robot)
    assert torch.all(s[:, ~m] == 0)
    # gradient into slots from a loss on the robot's joints
    s_in = torch.randn(8, NUM_SLOTS, requires_grad=True)
    jm.from_slots(s_in, robot, clip=False).pow(2).sum().backward()
    assert torch.all(s_in.grad[:, ~m] == 0) and torch.any(s_in.grad[:, m] != 0)
    # masked loss on slot predictions
    pred = torch.randn(8, NUM_SLOTS, requires_grad=True)
    jm.masked_mse(pred, torch.randn(8, NUM_SLOTS), robot).backward()
    assert torch.all(pred.grad[:, ~m] == 0) and torch.all(pred.grad[:, m] != 0)
    # zero_masked
    pred.grad = None
    jm.zero_masked(pred, robot).sum().backward()
    assert torch.all(pred.grad[:, ~m] == 0)


def test_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    for robot in ("g1", "k1"):
        q = _rand_q(robot, 16)
        for order in ("mujoco", "isaaclab", "sdk"):
            qo = jm.reorder(q, robot, "mujoco", order)
            a = jm.to_slots(qo, robot, order=order)
            b = jm.to_slots(torch.as_tensor(qo, dtype=torch.float64), robot, order=order).numpy()
            np.testing.assert_allclose(a, b, atol=1e-12)
            np.testing.assert_allclose(jm.from_slots(a, robot, order=order),
                                       jm.from_slots(torch.as_tensor(a), robot, order=order).numpy(), atol=1e-12)


# 6. Joint order conversion ---------------------------------------------------
@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_order_round_trips(robot):
    q = _rand_q(robot, 4)
    for a in ("mujoco", "isaaclab", "sdk"):
        for b in ("mujoco", "isaaclab", "sdk"):
            np.testing.assert_array_equal(jm.reorder(jm.reorder(q, robot, a, b), robot, b, a), q)
    # slots are independent of the order the joints arrive in
    for o in ("isaaclab", "sdk"):
        np.testing.assert_array_equal(jm.to_slots(jm.reorder(q, robot, "mujoco", o), robot, order=o), jm.to_slots(q, robot))


def test_orders_match_upstream_arrays():
    for robot, il2mj, mj2il in (("g1", G1_ISAACLAB_TO_MUJOCO, G1_MUJOCO_TO_ISAACLAB), ("k1", K1_ISAACLAB_TO_MUJOCO, K1_MUJOCO_TO_ISAACLAB)):
        # upstream: isaaclab[i] = mujoco[mj2il[i]] and mujoco[j] = isaaclab[il2mj[j]]
        np.testing.assert_array_equal(jm.perm(robot, "mujoco", "isaaclab"), mj2il)
        np.testing.assert_array_equal(jm.perm(robot, "isaaclab", "mujoco"), il2mj)
    assert jm.joint_names("g1", "sdk") == G1_SDK
    assert jm.joint_names("k1", "sdk") == jm.joint_names("k1", "mujoco")


def test_aliases():
    k1 = jm.joint_names("k1")
    assert jm.canonical("k1", "Left_Elbow_Pitch") == "left_elbow_pitch_joint"          # booster_mjlab
    assert jm.canonical("k1", "left_shoulder_pitch_joint") == "aaleft_shoulder_pitch_joint"  # booster_assets motions.py
    assert jm.canonical("k1", "AAHead_yaw") == "aahead_yaw_joint"                      # GMR
    titled = [n.replace("aaleft_", "left_").replace("aaright_", "right_") for n in k1]  # booster_assets motions.py names
    x = np.arange(22.0)[::-1]
    names = list(reversed([jm.canonical("k1", n) for n in titled]))
    np.testing.assert_array_equal(jm.from_names(x, "k1", names), np.arange(22.0))
    with pytest.raises(KeyError):
        jm.canonical("k1", "left_wrist_roll_joint")


# 7. Mapped targets stay inside joint limits ----------------------------------
def test_mapped_targets_inside_limits():
    torch = pytest.importorskip("torch")
    s = np.random.default_rng(2).uniform(-4, 4, size=(4096, NUM_SLOTS))
    for robot in ("g1", "k1"):
        lo, hi = jm.limits(robot)
        for x in (s, torch.as_tensor(s)):
            q = np.asarray(jm.from_slots(x, robot))
            assert np.all(q >= lo) and np.all(q <= hi)
        frac = np.mean(np.any(jm.from_slots(s, robot, clip=False) != jm.from_slots(s, robot), axis=1))
        print(f"\n[limits] {robot}: {frac:.1%} of uniform(-4,4) slot vectors clipped")


# ---------------------------------------------------------------------------
# Kinematic tests (need third_party/ models)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kin():
    try:
        from xembody.kinematics import Kin

        return {"g1": Kin.load("g1"), "k1": Kin.load("k1")}
    except FileNotFoundError as e:
        pytest.skip(f"robot models missing: {e}")


def test_yaml_mujoco_order_matches_model(kin):
    for r in ("g1", "k1"):
        assert jm.joint_names(r) == kin[r].joint_names
        lo, hi = jm.limits(r)
        np.testing.assert_allclose(lo, kin[r].lower, atol=1e-4)
        np.testing.assert_allclose(hi, kin[r].upper, atol=1e-4)


def test_k1_zero_pose_arms_sideways(kin):
    """AGENTS.md: K1 zero pose has the arms straight out sideways."""
    k = kin["k1"]
    k.set_q(np.zeros(22))
    for s, sgn in (("left", 1), ("right", -1)):
        ua, fa, _ = k.arm_vectors(s)
        assert ua[1] * sgn > 0.99 and fa[1] * sgn > 0.99


# 3. Left/right symmetry -------------------------------------------------------
def _mirror_body(name):
    return name.replace("left", "@").replace("right", "left").replace("@", "right")


@pytest.mark.parametrize("robot", ["g1", "k1"])
def test_left_right_symmetry(kin, robot):
    k = kin[robot]
    M = np.diag([1.0, -1.0, 1.0])
    names = [k.model.body(b).name for b in range(1, k.model.nbody)]
    k.set_q(np.zeros(k.model.nq - 7))
    sym = [n for n in names if np.linalg.norm(k.pos(_mirror_body(n)) - M @ k.pos(n)) < 2e-3]
    skipped = sorted(set(names) - set(sym))
    s_all = _intersection_slots(64, seed=3)
    worst = 0.0
    for s in s_all:
        k.set_q(jm.from_slots(s, robot, clip=False))
        p = {n: k.pos(n) for n in sym}
        k.set_q(jm.from_slots(jm.mirror_slots(s), robot, clip=False))
        worst = max(worst, max(np.linalg.norm(k.pos(_mirror_body(n)) - M @ p[n]) for n in sym))
    print(f"\n[symmetry] {robot}: worst body-position mirror error {worst*1000:.2f} mm over 64 poses; "
          f"bodies not symmetric at q=0 (excluded): {skipped}")
    assert worst < 5e-3


# 4. +0.1 rad on each shared slot moves the limb the same way --------------------
def _rotvec(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a)) * a


def _distal(k, slot):
    from xembody.kinematics import BODIES

    b, side = BODIES[k.robot], ("left" if slot.startswith("left") else "right")
    if any(t in slot for t in ("hip", "knee", "ankle")):
        return b["foot"][side], k.sole(side), b["root"]
    return b["hand"][side], k.hand_tip(side), b["torso"]


def _ref_slots(name):
    s = np.zeros(NUM_SLOTS)
    if name != "zero":
        poses = yaml.safe_load(open(DEFAULT_PATH.parent / "reference_poses.yaml"))["poses"]
        for k_, v in poses[name].items():
            s[jm.slots.index(k_)] = v
    return s


@pytest.mark.parametrize("ref", ["zero", "p1_neutral_stand"])
def test_plus_0p1_rad_same_direction(kin, ref):
    """Tip displacement and distal-body rotation agree. Bound: largest axis error is 16 deg, so cos > cos(20 deg)."""
    s0, lines, bad = _ref_slots(ref), [], []
    for i, name in enumerate(jm.slots):
        if not jm.shared_mask()[i]:
            continue
        d = []
        for r in ("g1", "k1"):
            k = kin[r]
            k.set_q(jm.from_slots(s0, r))
            body, p0, fr = _distal(k, name)
            p0, R0 = k.in_frame(fr, p0), k.in_frame(fr, k.rot(body))
            s1 = s0.copy()
            s1[i] += 0.1
            k.set_q(jm.from_slots(s1, r))
            body, p1, fr = _distal(k, name)
            d.append((k.in_frame(fr, p1) - p0, _rotvec(k.in_frame(fr, k.rot(body)) @ R0.T)))
        c = [float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(d[0], d[1])]
        lines.append(f"  {name:22s} tip_cos {c[0]:+.3f}  rot_cos {c[1]:+.3f}")
        if min(c) < np.cos(np.radians(20)):
            bad.append(name)
    print(f"\n[+0.1 rad] ref={ref}\n" + "\n".join(lines))
    assert not bad, bad


# 5. Hand and foot directions in the 5 reference poses -------------------------
def test_reference_pose_directions(kin):
    """Bounds come from the derived axis errors: a hinge whose axis is off by a can turn a
    segment up to 2a away, and errors add along the chain. Upper arm: shoulder pitch/roll.
    Forearm (= hand direction; K1 has no hand): + twist + elbow. Foot axes: hip roll/yaw.
    Shoulder->hand and hip->sole vectors also depend on segment proportions, so they are
    printed but not bounded."""
    import json
    from pathlib import Path

    deriv = json.loads((Path(DEFAULT_PATH).parents[1] / "experiments/phase0_jointmap/derivation.json").read_text())
    axis_err = deriv["axis_err_deg"]
    bound = {
        "upper_arm": 2 * (axis_err["left_shoulder_pitch"] + axis_err["left_shoulder_roll"]) + 2,
        "forearm": 2 * sum(axis_err[f"left_{j}"] for j in ("shoulder_pitch", "shoulder_roll", "shoulder_twist", "elbow")) + 2,
        "foot_fwd": 2 * (axis_err["left_hip_roll"] + axis_err["left_hip_yaw"]) + 2,
        "foot_up": 2 * (axis_err["left_hip_roll"] + axis_err["left_hip_yaw"]) + 2,
    }
    from xembody.kinematics import SIDES, angle_deg

    poses = yaml.safe_load(open(DEFAULT_PATH.parent / "reference_poses.yaml"))["poses"]
    assert len(poses) == 5
    lines, fails = [], []
    for name in poses:
        s = _ref_slots(name)
        for r in ("g1", "k1"):
            kin[r].set_q(jm.from_slots(s, r))
        for side in SIDES:
            ag, ak = kin["g1"].arm_vectors(side), kin["k1"].arm_vectors(side)
            fg, fk = kin["g1"].foot_vectors(side), kin["k1"].foot_vectors(side)
            e = {"upper_arm": angle_deg(ag[0], ak[0]), "forearm": angle_deg(ag[1], ak[1]), "foot_fwd": angle_deg(fg[1], fk[1]),
                 "foot_up": angle_deg(fg[2], fk[2]), "shoulder_hand*": angle_deg(ag[2], ak[2]), "hip_sole*": angle_deg(fg[0], fk[0])}
            lines.append(f"  {name:28s} {side:5s} " + "  ".join(f"{k} {v:5.1f}" for k, v in e.items()))
            fails += [(name, side, k) for k, b in bound.items() if e[k] > b]
    print("\n[reference poses] degrees; bounds " + ", ".join(f"{k}<{v:.1f}" for k, v in bound.items()) +
          "; * = proportion-dependent, not bounded\n" + "\n".join(lines))
    assert not fails, fails
