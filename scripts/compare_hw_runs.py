"""Compare deploy runs of one velocity policy on two robots (native vs translated), or a hardware run vs its sim rehearsal.

Each run is a run_velocity.py log folder (log.npz + meta.json). Joint signals are mapped to slot space
(slot = sign * (q - default), deploy/velocity/params_<robot>.json) and compared on the slots both robots have.
Per schedule segment (stand / forward / stand / turn / stand):
- tilt mean and max, body angular-rate std;
- per shared joint: motion amplitude (std of slot position), and the correlation of the amplitude pattern across
  joints between the two runs (are the same joints doing the moving);
- leg step frequency (peak of hip/knee pitch velocity spectrum, 0.5-4 Hz) and leg power share above 4 Hz;
- torque use: |kp (target - q) - kd dq| / effort (from the commanded PD; tau_est on hardware is also reported),
  torque-capped and range-clamped tick fractions.
No velocity tracking: on a fixed gantry there is no ground-truth body velocity.

    PYTHONPATH=src python scripts/compare_hw_runs.py --a <run_dir> --b <run_dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "velocity"))

import runtime as rt  # noqa: E402

LEG_KEYS = ("hip_pitch", "knee")


def slot_names():
    from xembody.joint_map import load

    jm = load()
    names = [None] * 31
    for r in ("g1", "k1"):
        p = rt.Params(ROOT / "deploy/velocity" / f"params_{r}.json")
        for n, s in zip(p.names, p.slot):
            if names[s] is None:
                names[s] = n.replace("aa", "").replace("_joint", "")
    return jm, names


def load_run(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    L = dict(np.load(d / "log.npz"))
    p = rt.Params(ROOT / "deploy/velocity" / f"params_{meta['robot']}.json")
    m = L["phase"] == 2
    q, dq, tg = L["q"][m], L["dq"][m], L["target"][m]
    sq = np.zeros((m.sum(), p.nslot))
    sdq = np.zeros_like(sq)
    sq[:, p.slot] = p.sign * (q - p.default_q)
    sdq[:, p.slot] = p.sign * dq
    tau_pd = np.abs(p.kp * (tg - q) - p.kd * dq) / p.effort
    t = np.arange(m.sum()) * rt.POLICY_DT
    return dict(meta=meta, p=p, t=t, sq=sq, sdq=sdq, grav=L["gravity"][m], gyro=L["gyro"][m], flags=L["flags"][m].astype(int),
                tau_pd=tau_pd, tau_est=np.abs(L["tau"][m]) / p.effort, mask=p.mask > 0)


def segments(schedule=None):
    out, t0 = [], 0.0
    for dur, vx, vy, wz in (schedule or rt.SCHEDULE):
        lab = "stand" if vx == vy == wz == 0 else ("forward" if vx else ("turn" if wz else "side"))
        out.append((lab, t0, t0 + dur))
        t0 += dur
    return out


def seg_stats(r, sl, leg_slots):
    tilt = np.degrees(np.arccos(np.clip(-r["grav"][sl, 2], -1, 1)))
    x = r["sdq"][sl][:, leg_slots]
    x = x - x.mean(0)
    F = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), rt.POLICY_DT)
    band = (f >= 0.5) & (f <= 4.0)
    tot = F[f > 0.2].sum()
    step_f = float(f[band][F[band].sum(1).argmax()]) if band.any() and F[band].sum() > 1e-9 else float("nan")
    return dict(tilt_mean=float(tilt.mean()), tilt_max=float(tilt.max()),
                gyro_std_dps=[float(v) for v in np.degrees(r["gyro"][sl].std(0))],
                amp=r["sq"][sl].std(0), step_hz=step_f, hf_share=float(F[f > 4.0].sum() / tot) if tot > 1e-12 else 0.0,
                tau_pd_mean=float(r["tau_pd"][sl].mean()), tau_pd_max=float(r["tau_pd"][sl].max()),
                tau_est_max=float(r["tau_est"][sl].max()),
                capped=float(np.mean(r["flags"][sl] & 2 > 0)), clamped=float(np.mean(r["flags"][sl] & 1 > 0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jm, names = slot_names()
    A, B = load_run(Path(a.a)), load_run(Path(a.b))
    shared = A["mask"] & B["mask"]
    sh = np.where(shared)[0]
    leg = [s for s in sh if any(k in (names[s] or "") for k in LEG_KEYS)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"a": {"dir": a.a, **{k: A["meta"][k] for k in ("robot", "policy", "policy_md5", "backend", "end_reason", "policy_seconds_run")}},
           "b": {"dir": a.b, **{k: B["meta"][k] for k in ("robot", "policy", "policy_md5", "backend", "end_reason", "policy_seconds_run")}},
           "shared_slots": [names[s] for s in sh], "segments": []}
    n = min(len(A["t"]), len(B["t"]))
    for lab, t0, t1 in segments(A["meta"].get("schedule")):
        i0, i1 = int(round(t0 / rt.POLICY_DT)), min(int(round(t1 / rt.POLICY_DT)), n)
        if i1 - i0 < 25:
            continue
        sl = slice(i0, i1)
        sa, sb = seg_stats(A, sl, leg), seg_stats(B, sl, leg)
        amp_a, amp_b = sa.pop("amp")[sh], sb.pop("amp")[sh]
        corr = float(np.corrcoef(amp_a, amp_b)[0, 1]) if amp_a.std() > 1e-9 and amp_b.std() > 1e-9 else float("nan")
        res["segments"].append({"segment": lab, "t": [t0, t1], "a": sa, "b": sb,
                                "amplitude_pattern_corr": corr,
                                "amp_a_mean_rad": float(amp_a.mean()), "amp_b_mean_rad": float(amp_b.mean()),
                                "top_moving_a": [names[sh[j]] for j in np.argsort(-amp_a)[:4]],
                                "top_moving_b": [names[sh[j]] for j in np.argsort(-amp_b)[:4]]})
    (out / "compare.json").write_text(json.dumps(res, indent=1))
    # plot: shared leg pitch joints, slot space
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [s for s in sh if any(k in (names[s] or "") for k in ("hip_pitch", "knee", "ankle_pitch", "hip_roll"))]
    fig, ax = plt.subplots(len(show) + 1, 1, figsize=(11, 1.6 * (len(show) + 1)), sharex=True)
    la = f"{A["meta"]["robot"].upper()} {A["meta"]["backend"]}: {Path(A["meta"]["policy"]).stem}"
    lb = f"{B["meta"]["robot"].upper()} {B["meta"]["backend"]}: {Path(B["meta"]["policy"]).stem}"
    for k, s in enumerate(show):
        ax[k].plot(A["t"][:n], A["sq"][:n, s], lw=1, label=la)
        ax[k].plot(B["t"][:n], B["sq"][:n, s], lw=1, label=lb)
        ax[k].set_ylabel(names[s].replace("_", " "), fontsize=7, rotation=0, ha="right")
    for r_, lab_ in ((A, la), (B, lb)):
        ax[-1].plot(r_["t"][:n], np.degrees(np.arccos(np.clip(-r_["grav"][:n, 2], -1, 1))), lw=1, label=lab_)
    ax[-1].set_ylabel("tilt deg", fontsize=7, rotation=0, ha="right")
    for _, t0, t1 in segments(A["meta"].get("schedule")):
        for x in ax:
            x.axvline(t0, color="0.85", lw=0.8)
    ax[0].legend(fontsize=7, loc="upper right")
    ax[-1].set_xlabel("s since policy start (slot space: rad from default, sign-aligned)")
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=110)
    for s in res["segments"]:
        print(f"{s['segment']:8s} corr {s['amplitude_pattern_corr']:+.2f}  amp {s['amp_a_mean_rad']:.3f}/{s['amp_b_mean_rad']:.3f} rad  "
              f"step {s['a']['step_hz']:.2f}/{s['b']['step_hz']:.2f} Hz  tilt {s['a']['tilt_mean']:.1f}/{s['b']['tilt_mean']:.1f}  "
              f"torque {s['a']['tau_pd_mean']:.2f}/{s['b']['tau_pd_mean']:.2f}  >4Hz {s['a']['hf_share']:.2f}/{s['b']['hf_share']:.2f}")
    print(f"-> {out}/compare.json, compare.png")


if __name__ == "__main__":
    main()
