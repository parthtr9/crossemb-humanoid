import json, sys, glob
rows = {}
for f in sorted(glob.glob("experiments/p1_b1_k1_s*/eval_src_*.json")):
    d = json.load(open(f)); tag = f.split("eval_src_")[1][:-5]; run = f.split("/")[1]
    for r in d["results"]:
        if r["robot"] == "k1": rows.setdefault((tag, int(r["delay_ms"])), {})[run] = (r["lin_err"], r["fall_rate"], r.get("seed"))
for (tag, dl), v in sorted(rows.items()):
    xs = [v[k] for k in sorted(v)]
    print(f"{tag:8s} {dl:2d}ms", " | ".join(f"{e:.3f}/{fr*100:.1f}%" for e, fr, _ in xs), f"mean {sum(e for e,_,_ in xs)/len(xs):.3f}", "seeds", [s for *_, s in xs])
