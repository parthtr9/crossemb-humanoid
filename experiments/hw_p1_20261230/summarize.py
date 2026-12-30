"""Per-segment summary of one run_velocity.py log (hardware or sim). Usage: python summarize.py <run_dir>..."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/velocity"))
import runtime as rt  # noqa: E402

SEGS = [("stand", 0, 4), ("turn+", 4, 7), ("stand", 7, 10), ("turn-", 10, 13), ("stand", 13, 16)]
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
    for lab, a, b in SEGS:
        s = (t >= a) & (t < b)
        g = L["gyro"][p2][s]; q = L["q"][p2][s]; fl = L["flags"][p2][s].astype(int)
        print(f"  {lab:6s} yaw {g[:,2].mean():+.2f} rad/s  tilt {tilt[p2][s].mean():.1f}/{tilt[p2][s].max():.1f} deg  "
              f"leg std {q[:, legs].std(0).mean():.3f} rad  tau/cap max {tau[s].max():.2f} ({N[int(tau[s].max(0).argmax())]})  "
              f"capped {100*np.mean(fl & 2 > 0):.0f}%  range {100*np.mean(fl & 1 > 0):.0f}%")
    x = L["dq"][p2][:, legs]; x = x - x.mean(0); F = np.abs(np.fft.rfft(x, axis=0)) ** 2; f = np.fft.rfftfreq(len(x), 0.02)
    band = (f > 0.5) & (f < 4)
    print(f"  loop {L['loop_ms'][p2].mean():.1f}/{L['loop_ms'][p2].max():.1f} ms, tick gap max {1000*np.diff(L['t'][p2]).max():.0f} ms | "
          f"leg vel >4 Hz share {F[f>4].sum()/F[f>0.2].sum():.2f} | step peak {f[band][F[band].sum(1).argmax()]:.2f} Hz | "
          f"max |dq| {np.abs(L['dq'][p2]).max():.1f} ({N[int(np.abs(L['dq'][p2]).max(0).argmax())]})")
