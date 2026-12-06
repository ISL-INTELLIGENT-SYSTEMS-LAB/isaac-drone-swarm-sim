"""Writes <data>/splits.json and <data>/summary.json from the finished sequences (meta.json present)."""
import os, sys, json, glob
d = sys.argv[1]; seqs = sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.exists(os.path.join(p, "meta.json")))
splits = {"train": [], "val": [], "test": []}; rows = []
for p in seqs:
    m = json.load(open(os.path.join(p, "meta.json"))); splits[m["split"]].append(m["seq_id"])
    pr = json.load(open(os.path.join(p, "pairs.json")))["pairs"] if os.path.exists(os.path.join(p, "pairs.json")) else []
    dc = {}
    for x in m["distractors"]: dc[x["class"]] = dc.get(x["class"], 0) + 1
    rows.append({"seq_id": m["seq_id"], "split": m["split"], "view": m["view"], "density": m["density"], "n_drones": m["n_drones"], "frames": m["frames"],
                 "sky": m["lighting"]["sky"], "hdri": m["lighting"]["hdri"], "sun_elevation_deg": m["lighting"]["sun_elevation_deg"], "weather_overlay": m["weather"]["overlay"],
                 "visibility_m": m["weather"].get("visibility_m"), "distractor_level": m["distractor_level"], "edge_mode": m.get("edge_mode", "none"), "distractors": dc, "events": [e["type"] for e in m["events"]],
                 "pair_overlap_levels": {f'{q["ref"]}->{q["mov"]}': q["overlap_level"] for q in pr}})
json.dump({"rule": "split by sequence (seed), never by frame", **splits}, open(os.path.join(d, "splits.json"), "w"), indent=1)
json.dump(rows, open(os.path.join(d, "summary.json"), "w"), indent=1)
print({k: len(v) for k, v in splits.items()}, "sequences", len(rows))
