"""Per-clip summary of a headless G1 SONIC sim2sim run (output of run_sim2sim.sh).

For each played clip: min/mean pelvis height and whether their sim's fall check (pelvis z < 0.2 m,
which resets the sim) fired during the clip window. Also writes clip_frames.png: one frame
from the middle of each clip.

Run: uv run python scripts/sonic_g1_sim/analyze_run.py experiments/phase0_stock_g1/g1run2
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def main(run_dir: str):
    d = Path(run_dir)
    log = list(csv.DictReader(open(d / "sim_log.csv")))
    ev = list(csv.DictReader(open(d / "events.csv")))
    t = np.array([float(r["epoch_s"]) for r in log])
    z = np.array([float(r["pelvis_z"]) for r in log])
    reset = np.array([r["reset_event"] == "1" for r in log])
    get = lambda name: [(float(e["epoch_s"]), e["arg"]) for e in ev if e["event"] == name]
    release = get("band_release")[0][0]
    starts, ends = get("motion_start"), get("motion_end")
    stop = get("key")
    stop_t = [s for s, k in stop if k == "O"][0]

    out = {"band_release": {}, "clips": [], "after_stop_resets": int(reset[t >= stop_t].sum())}
    w = (t >= release) & (t < starts[0][0])
    out["band_release"] = {"mode": get("band_release")[0][1], "resets": int(reset[w].sum()),
                           "min_z": float(z[w & ~reset].min()) if (w & ~reset).any() else None}
    for (ts, name), (te, _) in zip(starts, ends):
        w = (t >= ts) & (t <= te)
        out["clips"].append({"clip": name, "seconds": round(te - ts, 1), "resets": int(reset[w].sum()),
                             "min_pelvis_z": round(float(z[w & ~reset].min()), 3), "mean_pelvis_z": round(float(z[w & ~reset].mean()), 3)})
    out["clips_without_fall"] = sum(c["resets"] == 0 for c in out["clips"])
    (d / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    # one mid-clip frame per clip
    try:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw

        ft = np.loadtxt(d / "frame_epoch_s.txt")
        r = imageio.get_reader(d / "sim.mp4")
        tiles = []
        for (ts, name), (te, _) in zip(starts, ends):
            i = int(np.abs(ft - (ts + 0.55 * (te - ts - 2.5))).argmin())
            im = Image.fromarray(r.get_data(i)).resize((288, 216))
            ImageDraw.Draw(im).text((4, 4), name[:40], fill=(255, 255, 0))
            tiles.append(np.asarray(im))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
        rows = [np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)]
        Image.fromarray(np.concatenate(rows, 0)).save(d / "clip_frames.png")
    except FileNotFoundError:
        pass
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
