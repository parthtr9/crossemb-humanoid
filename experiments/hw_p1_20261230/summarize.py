"""Per-segment summary of one run_velocity.py log (hardware or sim). Usage: python summarize.py <run_dir>..."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/velocity"))
import runtime as rt  # noqa: E402



def segs(schedule):
    out, t0 = [], 0.0
    for dur, vx, vy, wz in schedule:
        out.append(("stand" if vx == vy == wz == 0 else "fwd" if vx else ("turn+" if wz > 0 else "turn-"), t0, t0 + dur))
        t0 += dur
    return out


for d in sys.argv[1:]:
    d = Path(d); L = np.load(d / "log.npz"); j = json.loads((d / "meta.json").read_text())
    p = rt.Params(ROOT / "deploy/velocity" / f"params_{j['robot']}.json")
    N = [n.replace("aa", "").replace("_joint", "") for n in p.names]
    legs = [i for i, n in enumerate(N) if any(k in n for k in ("hip", "knee", "ankle"))]
    ph = L["phase"]; p2 = ph == 2
    tilt = np.degrees(np.arccos(np.clip(-L["gravity"][:, 2], -1, 1)))
    print(f"\n== {d.name}: {j['end_reason']}, policy {j['policy_seconds_run']} s, md5 {j['policy_md5'][:8]}")
    if not p2.any():
        continue
    t = L["t"][p2] - L["t"][p2][0]
    tau = np.abs(L["tau"][p2]) / p.effort if np.abs(L["tau"][p2]).max() > 0 else np.abs(p.kp * (L["target"][p2] - L["q"][p2]) - p.kd * L["dq"][p2]) / p.effort
    od = L["odom"][p2] if "odom" in L.files else None
    for lab, a, b in segs(j.get("schedule", rt.SCHEDULE)):
        s = (t >= a) & (t < b)
        g = L["gyro"][p2][s]; q = L["q"][p2][s]; fl = L["flags"][p2][s].astype(int)
        print(f"  {lab:6s} yaw {g[:,2].mean():+.2f} rad/s  tilt {tilt[p2][s].mean():.1f}/{tilt[p2][s].max():.1f} deg  "
              f"leg std {q[:, legs].std(0).mean():.3f} rad  tau/cap max {tau[s].max():.2f} ({N[int(tau[s].max(0).argmax())]})  "
              f"capped {100*np.mean(fl & 2 > 0):.0f}%  range {100*np.mean(fl & 1 > 0):.0f}%")
        if od is not None and np.isfinite(od[s][:, 0]).any():
            o = od[s]; dist = float(np.hypot(o[-1, 0] - o[0, 0], o[-1, 1] - o[0, 1]))
            print(f"         odom: moved {dist:.2f} m in {b - a:.0f} s ({dist / (b - a):.2f} m/s), mean vx {np.nanmean(o[:, 3]):+.2f}, "
                  f"wz {np.nanmean(o[:, 5]):+.2f}, age max {np.nanmax(o[:, 6]) * 1000:.0f} ms")
    x = L["dq"][p2][:, legs]; x = x - x.mean(0); F = np.abs(np.fft.rfft(x, axis=0)) ** 2; f = np.fft.rfftfreq(len(x), 0.02)
    band = (f > 0.5) & (f < 4)
    print(f"  loop {L['loop_ms'][p2].mean():.1f}/{L['loop_ms'][p2].max():.1f} ms, tick gap max {1000*np.diff(L['t'][p2]).max():.0f} ms | "
          f"leg vel >4 Hz share {F[f>4].sum()/F[f>0.2].sum():.2f} | step peak {f[band][F[band].sum(1).argmax()]:.2f} Hz | "
          f"max |dq| {np.abs(L['dq'][p2]).max():.1f} ({N[int(np.abs(L['dq'][p2]).max(0).argmax())]})")
