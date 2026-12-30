"""Walk + stop stats for --end stand runs: walk distance, distance and time until stopped after the zero command."""
import json, sys
from pathlib import Path
import numpy as np

for d in sys.argv[1:]:
    d = Path(d); L = np.load(d / "log.npz"); j = json.loads((d / "meta.json").read_text())
    ph, t, o = L["phase"], L["t"], L["odom"]
    p2 = np.where(ph == 2)[0]
    if len(p2) == 0:
        print(f"{d.name}: no policy ticks ({j['end_reason']})"); continue
    tp = t - t[p2[0]]
    sch = j.get("schedule", [[3, 0, 0, 0], [4, 0.5, 0, 0], [3, 0, 0, 0]])
    w0 = sch[0][0]; w1 = w0 + sch[1][0]
    walk = (ph == 2) & (tp >= w0) & (tp < w1)
    after = np.where(((ph == 2) & (tp >= w1)) | (ph == 3))[0]
    w = np.where(walk)[0]
    walk_m = float(np.linalg.norm(o[w[-1], :2] - o[w[0], :2]))
    sp = np.abs(o[after, 3]); ta = tp[after] - w1
    win = 50
    m = np.convolve(sp, np.ones(win) / win, "valid") if len(sp) > win else sp
    moving = np.where(m >= 0.05)[0]
    stop_s = float(ta[moving[-1] + win - 1]) if len(moving) and moving[-1] + win - 1 < len(ta) else (0.0 if not len(moving) else float("nan"))
    still = bool(len(m) and m[-1] < 0.05)
    after_m = float(np.linalg.norm(o[after[-1], :2] - o[after[0], :2]))
    lean = np.degrees(np.arcsin(np.clip(L["gravity"][:, 0], -1, 1)))  # + = leaning forward
    prof = "  ".join(f"{o[m, 3].mean():+.2f}|{lean[m].mean():+.1f}" for w in range(0, 14, 2)
                     for m in [after[(ta >= w) & (ta < w + 2)]] if len(m) > 10)
    print(f"{d.name}: {j['end_reason']} | policy {j['policy_seconds_run']} s | walk {sch[1][0]:.0f} s {walk_m:.2f} m | after stop cmd "
          f"{after_m:.2f} m over {ta[-1]:.1f} s | stopped after {stop_s:.1f} s{'' if still else ' (STILL MOVING at end)'} | "
          f"total {walk_m + after_m:.2f} m | md5 {j['policy_md5'][:8]} commit {j['commit']}\n    after stop, 2 s windows (speed m/s|lean deg): {prof}")
