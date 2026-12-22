"""Derive the G1<->K1 joint map from forward kinematics and write it out.

Outputs (deterministic; rerun must give no diff):
  configs/joint_map.yaml           slot layout, per-robot sign/offset, orders, limits
  docs/joint_table.md              per-joint table for both robots
  experiments/phase0_jointmap/derivation.json   matching residuals and random-pose error

Run: uv run python scripts/derive_joint_map.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xembody.kinematics import SIDES, Kin, angle_deg  # noqa: E402
from xembody.robots import MODEL_RELPATHS, third_party_dir  # noqa: E402

# ---------------------------------------------------------------------------
# Slot layout: (slot name, G1 joint or None, K1 joint or None)
# ---------------------------------------------------------------------------
def _leg(s):
    return [
        (f"{s}_hip_pitch", f"{s}_hip_pitch_joint", f"{s}_hip_pitch_joint"),
        (f"{s}_hip_roll", f"{s}_hip_roll_joint", f"{s}_hip_roll_joint"),
        (f"{s}_hip_yaw", f"{s}_hip_yaw_joint", f"{s}_hip_yaw_joint"),
        (f"{s}_knee", f"{s}_knee_joint", f"{s}_knee_pitch_joint"),
        (f"{s}_ankle_pitch", f"{s}_ankle_pitch_joint", f"{s}_ankle_pitch_joint"),
        (f"{s}_ankle_roll", f"{s}_ankle_roll_joint", f"{s}_ankle_roll_joint"),
    ]


def _arm(s):
    # K1 arms are NOT mapped by name (AGENTS.md): elbow_pitch is the upper-arm twist.
    return [
        (f"{s}_shoulder_pitch", f"{s}_shoulder_pitch_joint", f"aa{s}_shoulder_pitch_joint"),
        (f"{s}_shoulder_roll", f"{s}_shoulder_roll_joint", f"{s}_shoulder_roll_joint"),
        (f"{s}_shoulder_twist", f"{s}_shoulder_yaw_joint", f"{s}_elbow_pitch_joint"),
        (f"{s}_elbow", f"{s}_elbow_joint", f"{s}_elbow_yaw_joint"),
    ]


def _wrist(s):
    return [(f"{s}_wrist_{j}", f"{s}_wrist_{j}_joint", None) for j in ("roll", "pitch", "yaw")]


SLOTS = (
    _leg("left") + _leg("right")
    + [("waist_yaw", "waist_yaw_joint", None), ("waist_roll", "waist_roll_joint", None), ("waist_pitch", "waist_pitch_joint", None)]
    + _arm("left") + _wrist("left") + _arm("right") + _wrist("right")
    + [("head_yaw", None, "aahead_yaw_joint"), ("head_pitch", None, "aahead_pitch_joint")]
)
assert len(SLOTS) == 31

# ---------------------------------------------------------------------------
# Orders and facts copied from upstream sources (cited)
# ---------------------------------------------------------------------------
# GR00T-WholeBodyControl gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp:103
G1_MUJOCO_TO_ISAACLAB = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
# booster_deploy booster_deploy/robots/k1.py:45 (sim_joint_names)
K1_ISAACLAB = [
    "aahead_yaw_joint", "aaleft_shoulder_pitch_joint", "aaright_shoulder_pitch_joint", "left_hip_pitch_joint",
    "right_hip_pitch_joint", "aahead_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "left_elbow_yaw_joint", "right_elbow_yaw_joint",
    "left_knee_pitch_joint", "right_knee_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
# booster_deploy booster_deploy/robots/k1.py:41 effort_limit, MuJoCo order. G1 deploy = model limits.
K1_DEPLOY_EFFORT = [6, 6, 14, 14, 14, 14, 14, 14, 14, 14, 30, 35, 20, 40, 20, 20, 30, 35, 20, 40, 20, 20]
# Alias lists, all in K1 MuJoCo order (verified same order as K1_22dof.xml):
K1_ALIAS_LISTS = {
    # booster_mjlab src/booster_mjlab/robots/booster_k1/k1_constants.py:344
    "booster_mjlab": ["Head_Yaw", "Head_Pitch", "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
                      "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
                      "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
                      "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll"],
    # GMR assets/booster_k1/K1_serial.xml (different model; names only)
    "gmr": ["AAHead_yaw", "Head_pitch", "ALeft_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
            "ARight_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
            "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
            "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll"],
}
# booster_assets src/booster_assets/motions.py:3 drops the "aa" prefix on shoulder pitch only.
K1_ALIAS_LISTS["booster_assets_motions"] = None  # filled below from the MuJoCo order


class _Dumper(yaml.SafeDumper):
    """Block-style mappings, flow-style lists."""


_Dumper.add_representer(list, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=True))


def git_head(repo: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(third_party_dir() / repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
def match_k1_arms(g1: Kin, k1: Kin) -> tuple[np.ndarray, dict]:
    """K1 pose whose upper-arm and forearm directions match G1 at q=0 (torso frame)."""
    g1.set_q(np.zeros(len(g1.joint_names)))
    q = np.zeros(len(k1.joint_names))
    report = {}
    for s in SIDES:
        ug, fg, _ = g1.arm_vectors(s)
        idx = [k1.jidx(f"{s}_shoulder_roll_joint"), k1.jidx(f"{s}_elbow_pitch_joint"), k1.jidx(f"{s}_elbow_yaw_joint")]
        lo, hi = k1.lower[idx], k1.upper[idx]

        def cost(x):
            qq = q.copy()
            qq[idx] = x
            k1.set_q(qq)
            uk, fk, _ = k1.arm_vectors(s)
            return angle_deg(uk, ug) ** 2 + angle_deg(fk, fg) ** 2

        # coarse grid, then bounded local refinement
        grid = [np.linspace(l, h, 41) for l, h in zip(lo, hi)]
        best = min(((cost(np.array([a, b, c])), (a, b, c)) for a in grid[0] for b in grid[1][::4] for c in grid[2]))
        res = minimize(cost, np.array(best[1]), method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"ftol": 1e-12, "gtol": 1e-10})
        q[idx] = res.x
        k1.set_q(q)
        uk, fk, _ = k1.arm_vectors(s)
        report[s] = {"upper_arm_err_deg": angle_deg(uk, ug), "forearm_err_deg": angle_deg(fk, fg), "x": res.x.tolist()}
    k1.set_q(q)
    return q, report


def derive(g1: Kin, k1: Kin):
    q_k1_ref, match = match_k1_arms(g1, k1)
    g1.set_q(np.zeros(len(g1.joint_names)))
    k1.set_q(q_k1_ref)

    rows = []
    for name, jg, jk in SLOTS:
        row = {"slot": name, "g1": jg, "k1": jk, "k1_sign": 1, "k1_offset": 0.0, "axis_err_deg": None}
        if jg and jk:
            ag, ak = g1.joint_axis_world(jg), k1.joint_axis_world(jk)
            c = float(ag @ ak)
            row["k1_sign"] = int(np.sign(c))
            row["axis_err_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(c))))), 2)
            row["k1_offset"] = float(q_k1_ref[k1.jidx(jk)])  # slot = 0 at the matched pose
        rows.append(row)

    # Symmetrise left/right offsets when they differ only by optimiser noise.
    sym = {}
    for r in rows:
        if r["slot"].startswith("left_"):
            rr = next(x for x in rows if x["slot"] == "right_" + r["slot"][5:])
            if abs(r["k1_offset"] + rr["k1_offset"]) < 0.01 and abs(r["k1_offset"]) > 1e-9:
                m = 0.5 * (abs(r["k1_offset"]) + abs(rr["k1_offset"]))
                sym[r["slot"][5:]] = [r["k1_offset"], rr["k1_offset"]]
                r["k1_offset"], rr["k1_offset"] = float(np.sign(r["k1_offset"]) * m), float(np.sign(rr["k1_offset"]) * m)
    for r in rows:
        r["k1_offset"] = round(r["k1_offset"], 3) + 0.0
    return rows, match, sym, q_k1_ref


def mirror_table(g1: Kin, k1: Kin):
    """Partner slot and sign so that mirroring a pose reflects it through the x-z plane.

    A hinge axis is a pseudo-vector: under reflection M = diag(1,-1,1) it maps to -M a.
    Sign = sign(dot(a_partner, -M a_self)), using G1 axes (K1 axes for K1-only slots).
    """
    g1.set_q(np.zeros(len(g1.joint_names)))
    k1.set_q(np.zeros(len(k1.joint_names)))
    M = np.diag([1.0, -1.0, 1.0])
    names = [s[0] for s in SLOTS]
    out = []
    for name, jg, jk in SLOTS:
        partner = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        kin, j_self = (g1, jg) if jg else (k1, jk)
        pj = SLOTS[names.index(partner)][1 if jg else 2]
        a, b = kin.joint_axis_world(j_self), kin.joint_axis_world(pj)
        c = float(b @ (-M @ a))
        assert abs(abs(c) - 1) < 1e-3, (name, c)
        out.append({"slot": name, "partner": partner, "sign": int(np.sign(c))})
    return out


def random_pose_error(g1: Kin, k1: Kin, rows, mode: str, n=2000, seed=0):
    """Map random G1 poses to K1 and compare hand and foot directions."""
    rng = np.random.default_rng(seed)
    gi = {r["slot"]: g1.jidx(r["g1"]) for r in rows if r["g1"]}
    shared = [r for r in rows if r["g1"] and r["k1"]]
    errs = {"hand_dir": [], "upper_arm": [], "forearm": [], "hip_sole_dir": [], "foot_fwd": [], "foot_up": []}
    clipped = 0
    # mode "g1_full": uniform over G1 limits, K1 clipped (includes limit mismatch).
    # mode "intersection": shared slots uniform over the range both robots can reach (no clipping),
    #                      so the error is the joint-by-joint map error alone.
    lo, hi = g1.lower.copy(), g1.upper.copy()
    if mode == "intersection":
        for r in shared:
            j, i = k1.jidx(r["k1"]), gi[r["slot"]]
            a = r["k1_sign"] * (k1.lower[j] - r["k1_offset"])
            b = r["k1_sign"] * (k1.upper[j] - r["k1_offset"])
            lo[i], hi[i] = max(lo[i], min(a, b)), min(hi[i], max(a, b))
            assert lo[i] < hi[i], r["slot"]
    for _ in range(n):
        qg = rng.uniform(lo, hi)
        # G1-only joints held at 0 so the comparison isolates the shared map
        for r in rows:
            if r["g1"] and not r["k1"]:
                qg[gi[r["slot"]]] = 0.0
        qk = np.zeros(len(k1.joint_names))
        anyclip = False
        for r in shared:
            j = k1.jidx(r["k1"])
            v = r["k1_sign"] * qg[gi[r["slot"]]] + r["k1_offset"]
            if v < k1.lower[j] or v > k1.upper[j]:
                anyclip = True
            qk[j] = np.clip(v, k1.lower[j], k1.upper[j])
        clipped += anyclip
        g1.set_q(qg)
        k1.set_q(qk)
        for s in SIDES:
            ag, ak = g1.arm_vectors(s), k1.arm_vectors(s)
            errs["upper_arm"].append(angle_deg(ag[0], ak[0]))
            errs["forearm"].append(angle_deg(ag[1], ak[1]))
            errs["hand_dir"].append(angle_deg(ag[2], ak[2]))
            fg, fk = g1.foot_vectors(s), k1.foot_vectors(s)
            errs["hip_sole_dir"].append(angle_deg(fg[0], fk[0]))
            errs["foot_fwd"].append(angle_deg(fg[1], fk[1]))
            errs["foot_up"].append(angle_deg(fg[2], fk[2]))
    stats = {k: {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)), "max": float(np.max(v))} for k, v in errs.items()}
    return {"mode": mode, "n": n, "seed": seed, "frac_samples_with_k1_clip": clipped / n, "deg": stats}


def main():
    g1, k1 = Kin.load("g1"), Kin.load("k1")
    rows, match, sym, q_k1_ref = derive(g1, k1)
    mirror = mirror_table(g1, k1)
    err = {m: random_pose_error(g1, k1, rows, m) for m in ("intersection", "g1_full")}

    g1_mj = list(g1.joint_names)
    k1_mj = list(k1.joint_names)
    g1_il = [g1_mj[i] for i in G1_MUJOCO_TO_ISAACLAB]
    assert sorted(g1_il) == sorted(g1_mj) and sorted(K1_ISAACLAB) == sorted(k1_mj)
    K1_ALIAS_LISTS["booster_assets_motions"] = [n.replace("aaleft_", "left_").replace("aaright_", "right_") for n in k1_mj]

    def limits(kin):
        return {n: [round(float(l), 4), round(float(u), 4)] for n, l, u in zip(kin.joint_names, kin.lower, kin.upper)}

    jm = {
        "version": 1,
        "generated_by": "scripts/derive_joint_map.py",
        "convention": "slot = sign * (q - offset). G1 is the identity map (slots are G1 joint angles). "
                      "Velocities use sign only. Masked slots are 0.",
        "sources": {
            "g1_model": f"unitreerobotics/unitree_ros@{git_head('unitree_ros')}:{MODEL_RELPATHS['g1'][1]}",
            "k1_model": f"BoosterRobotics/booster_assets@{git_head('booster_assets')}:{MODEL_RELPATHS['k1'][1]}",
            "g1_isaaclab_order": "GR00T-WholeBodyControl policy_parameters.hpp:103 mujoco_to_isaaclab",
            "k1_isaaclab_order": "booster_deploy booster_deploy/robots/k1.py:45 sim_joint_names",
            "g1_sdk_order": "unitree_sdk2 example/g1/low_level/g1_ankle_swing_example.cpp:89 G1JointIndex (== MuJoCo order)",
            "k1_sdk_order": "booster_deploy booster_deploy/robots/k1.py:7 joint_names; sonic_k1_deploy/sonic_k1.py:8 (== MuJoCo order)",
        },
        "slots": [s[0] for s in SLOTS],
        "mirror": {m["slot"]: [m["partner"], m["sign"]] for m in mirror},
        "robots": {
            "g1": {
                "orders": {"mujoco": g1_mj, "isaaclab": g1_il, "sdk": g1_mj},
                "limits": limits(g1),
                "map": {r["slot"]: [r["g1"], 1, 0.0] for r in rows if r["g1"]},
                "aliases": {},
            },
            "k1": {
                "orders": {"mujoco": k1_mj, "isaaclab": K1_ISAACLAB, "sdk": k1_mj},
                "limits": limits(k1),
                "map": {r["slot"]: [r["k1"], r["k1_sign"], r["k1_offset"]] for r in rows if r["k1"]},
                "aliases": {src: dict(zip(lst, k1_mj)) for src, lst in K1_ALIAS_LISTS.items()},
            },
        },
    }
    header = ("# GENERATED by scripts/derive_joint_map.py from forward kinematics. Do not edit by hand.\n"
              "# map entries: slot: [joint, sign, offset]   slot = sign * (q - offset)\n")
    (ROOT / "configs").mkdir(exist_ok=True)
    with open(ROOT / "configs/joint_map.yaml", "w") as f:
        f.write(header)
        yaml.dump(jm, f, Dumper=_Dumper, sort_keys=False, width=200)

    # ---- joint table ------------------------------------------------------
    import mujoco

    lines = ["# Joint table (generated by scripts/derive_joint_map.py)", ""]
    for kin in (g1, k1):
        kin.set_q(np.zeros(len(kin.joint_names)))
        m = kin.model
        mass = float(m.body_subtreemass[1])
        lines += [f"## {kin.robot.upper()}  ({jm['sources'][kin.robot + '_model']})", "",
                  f"Mass {mass:.3f} kg. Hip-pitch to ankle-pitch {kin.leg_length():.3f} m. {len(kin.joint_names)} hinge joints.", "",
                  "| # MuJoCo | # IsaacLab | joint | axis (world, q=0) | range (rad) | torque model (Nm) | torque deploy (Nm) | slot | sign | offset | axis err (deg) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        rmap = {(r["g1"] if kin.robot == "g1" else r["k1"]): r for r in rows}
        il = jm["robots"][kin.robot]["orders"]["isaaclab"]
        for i, n in enumerate(kin.joint_names):
            jid = m.joint(n).id
            act = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid]
            if kin.robot == "g1":
                tq = float(m.actuator_ctrlrange[act[0], 1]) if act else float("nan")
                dep = tq
            else:
                tq = float(m.actuator_forcerange[act[0], 1]) if act else float("nan")
                dep = K1_DEPLOY_EFFORT[i]
            ax = np.round(kin.joint_axis_world(n), 3).tolist()
            r = rmap.get(n)
            slot = r["slot"] if r else "-"
            sign = (1 if kin.robot == "g1" else r["k1_sign"]) if r else "-"
            off = (0.0 if kin.robot == "g1" else r["k1_offset"]) if r else "-"
            ae = r["axis_err_deg"] if r and r["axis_err_deg"] is not None else "-"
            lines.append(f"| {i} | {il.index(n)} | {n} | {ax} | [{kin.lower[i]:.3f}, {kin.upper[i]:.3f}] | {tq:g} | {dep:g} | {slot} | {sign} | {off} | {ae} |")
        lines.append("")
    lines += ["## Slot map (31 slots)", "", "| slot | idx | G1 joint | K1 joint | K1 sign | K1 offset (rad) | axis err (deg) | mirror |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows):
        mr = jm["mirror"][r["slot"]]
        lines.append(f"| {r['slot']} | {i} | {r['g1'] or 'masked'} | {r['k1'] or 'masked'} | {r['k1_sign'] if r['k1'] else '-'} | "
                     f"{r['k1_offset'] if r['k1'] else '-'} | {r['axis_err_deg'] if r['axis_err_deg'] is not None else '-'} | {mr[0]} x{mr[1]:+d} |")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/joint_table.md").write_text("\n".join(lines) + "\n")

    out = {"axis_err_deg": {r["slot"]: r["axis_err_deg"] for r in rows if r["axis_err_deg"] is not None},
           "arm_match": match, "symmetrised_offsets": sym, "k1_reference_pose": dict(zip(k1_mj, np.round(q_k1_ref, 4).tolist())),
           "random_pose_error": err}
    d = ROOT / "experiments/phase0_jointmap"
    d.mkdir(parents=True, exist_ok=True)
    (d / "derivation.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
