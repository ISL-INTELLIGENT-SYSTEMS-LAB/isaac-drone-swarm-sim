"""One index over all clips of an output folder for per-stratum reporting (spec 6a / 6b: report every metric per stratum).
usage: python eval_index.py <out_dir>  -> <out_dir>/splits/eval_index.json: per clip strata + event latency summary + counts; per stratum clip lists."""
import os, sys, json
out = sys.argv[1]; cdir = os.path.join(out, "clips"); rows = []
for c in sorted(os.listdir(cdir)):
    g = os.path.join(cdir, c, "gt_eval")
    if not os.path.exists(os.path.join(g, "strata.json")): continue
    st = json.load(open(os.path.join(g, "strata.json"))); lat = json.load(open(os.path.join(g, "event_latency.json")))["summary"]
    sm = json.load(open(os.path.join(g, "summary.json")))
    rows.append(dict(st, latency=lat, duration_s=sm["duration_s"]))
by = {}
for r in rows:
    for k in ("condition", "density", "motion", "event_frequency", "pattern", "starts_out_of_view", "tree_line_camera"):
        by.setdefault(k, {}).setdefault(str(r[k]), []).append(r["clip"])
    by.setdefault("tree_line_overlap", {}).setdefault(str((r.get("tree_line_overlap") or {}).get("cls")), []).append(r["clip"])
os.makedirs(os.path.join(out, "splits"), exist_ok=True)
json.dump(dict(n_clips=len(rows), clips=rows, strata={k: {a: b for a, b in v.items()} for k, v in by.items()},
               known_gaps=["sun glare: no sky has a sun disc in view (by design), so the 'sun glare' stratum is empty"]), open(os.path.join(out, "splits", "eval_index.json"), "w"), indent=1)
print("EVAL_INDEX", len(rows), "clips")
