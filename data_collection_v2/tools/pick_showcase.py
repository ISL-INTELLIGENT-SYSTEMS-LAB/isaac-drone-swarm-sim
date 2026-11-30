"""Picks showcase stills from already rendered fma_dataset_v2 sequences (no GPU needed).
python pick_showcase.py <data_dir> <out_dir>"""
import os, sys, json, glob
import numpy as np, cv2
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
seqs = sorted(p for p in glob.glob(os.path.join(D, "*")) if os.path.exists(os.path.join(p, "meta.json")))
M = {p: json.load(open(os.path.join(p, "meta.json"))) for p in seqs}
def frames(sd, i): return [json.loads(l) for l in open(os.path.join(sd, f"cam{i}", "frames.jsonl"))]
def rd(sd, i, rel): return cv2.imread(os.path.join(sd, f"cam{i}", rel))
CAP = []
def save(img, name, cap): cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92]); CAP.append((name, cap)); print(name)
def label(img, txt):
    img = img.copy(); s = img.shape[1] / 1280; cv2.rectangle(img, (0, 0), (int((15 * len(txt) + 20) * s), int(40 * s)), (0, 0, 0), -1)
    cv2.putText(img, txt, (int(8 * s), int(28 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA); return img
# scan all cameras / frames once
best_park = {}; best_drone = {}; best_dx = {}
for sd, m in M.items():
    model = {d["id"]: d["model"] for d in m["drones"]}; dtype = {d["id"]: (d["type"] if d["class"] == "bird" else d["class"]) for d in m["distractors"]}
    for i in range(4):
        for fr in frames(sd, i):
            nv = fr["n_visible"] + fr.get("n_visible_distractors", 0)
            if m["weather"]["overlay"] == "none":
                sc = -nv; k = m["view"]
                if k not in best_park or sc > best_park[k][0]: best_park[k] = (sc, sd, i, fr)
            for d in fr["drones"]:
                if d["bbox_tight"] and not d.get("centre_occluded"):
                    k = model[d["id"]]
                    if k not in best_drone or d["mask_px"] > best_drone[k][0]: best_drone[k] = (d["mask_px"], sd, i, fr, d)
            for d in fr["distractors"]:
                if d["bbox_tight"]:
                    k = dtype[d["id"]]
                    if k not in best_dx or d["mask_px"] > best_dx[k][0]: best_dx[k] = (d["mask_px"], sd, i, fr, d)
for k, (sc, sd, i, fr) in sorted(best_park.items()):
    m = M[sd]; img = rd(sd, i, fr["rgb_clean"])
    save(img, f"park_{k}_view.jpg", f"Park, `{k}` view ({os.path.basename(sd)} cam{i} frame {fr['frame']}, sky {m['lighting']['sky']}); frame with the fewest drones / distractors in view ({-sc} visible).")
def crop(sd, i, fr, d, key="rgb_clean", out=640):
    img = rd(sd, i, fr[key]); x1, y1, x2, y2 = d["bbox_tight"]; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = max(24, 1.6 * max(x2 - x1, (y2 - y1) * 16 / 9)); hh = hw * 9 / 16; H, W = img.shape[:2]
    xa, ya = int(np.clip(cx - hw, 0, W - 2 * hw)), int(np.clip(cy - hh, 0, H - 2 * hh)); c = img[ya:ya + int(2 * hh), xa:xa + int(2 * hw)]
    return cv2.resize(c, (out, int(out * 9 / 16)), interpolation=cv2.INTER_CUBIC), (int(2 * hw), int(2 * hh))
NAMES = {"cf2x": "Crazyflie 2.x", "quad": "Isaac Quadcopter", "arl": "ARL-Robot-1"}
for k, (px, sd, i, fr, d) in sorted(best_drone.items()):
    c, wh = crop(sd, i, fr, d); save(c, f"drone_{k}.jpg", f"{NAMES.get(k, k)} (crop of {os.basename if False else os.path.basename(sd)} cam{i} frame {fr['frame']}, {wh[0]}x{wh[1]} px region enlarged; random paint as in the dataset).")
for k, (px, sd, i, fr, d) in sorted(best_dx.items()):
    c, wh = crop(sd, i, fr, d); cls = "bird" if k not in ("plane", "helicopter") else k
    save(c, f"distractor_{'bird_' + k if cls == 'bird' else k}.jpg", f"Distractor {cls}{' (' + k + ')' if cls == 'bird' else ''}, id {d['id']} (crop of {os.path.basename(sd)} cam{i} frame {fr['frame']}, {wh[0]}x{wh[1]} px region enlarged).")
# mixed swarm: frame with most distractor classes + drones
best = None
for sd, m in M.items():
    for i in range(4):
        for fr in frames(sd, i):
            cl = {d["class"] for d in fr["distractors"] if d["bbox_tight"]}; sc = 1000 * len(cl) + fr["n_visible"] + 3 * fr.get("n_visible_distractors", 0)
            if best is None or sc > best[0]: best = (sc, sd, i, fr)
_, sd, i, fr = best; save(rd(sd, i, fr["rgb_clean"]), "mixed_swarm_with_distractors.jpg", f"Drones with distractors ({os.path.basename(sd)} cam{i} frame {fr['frame']}: {fr['n_visible']} drones and {fr['n_visible_distractors']} distractors visible).")
# weather: one frame per sky and per overlay, horizon views preferred
seen = {}
for sd, m in M.items():
    for key in (("sky", m["lighting"]["sky"]), ("overlay", m["weather"]["overlay"])):
        if key == ("overlay", "none"): continue
        pref = (m["view"] == "horizon") * 2 + (5 * (m["weather"]["overlay"] == "none") if key[0] == "sky" else 0)
        if key not in seen or pref > seen[key][0]: seen[key] = (pref, sd)
tiles = []
ORDER = [("sky", "clear"), ("sky", "cloudy"), ("sky", "overcast"), ("sky", "dusk"), ("overlay", "haze"), ("overlay", "fog"), ("overlay", "rain_light"), ("overlay", "rain_heavy")]
for key in ORDER:
    if key not in seen: continue
    sd = seen[key][1]; m = M[sd]; F = frames(sd, 0); fr = F[len(F) // 2]; img = rd(sd, 0, fr["rgb"]); w = m["weather"]
    txt = f"{m['lighting']['sky']} sky" + (f" + {w['overlay']}" if w["overlay"] != "none" else "") + (f" (vis {w['visibility_m']:.0f} m)" if w.get("visibility_m") else "")
    save(img, f"weather_{key[1]}.jpg", f"Weather `{key[1]}`: {txt}, sun {m['lighting']['sun_elevation_deg']:.0f} deg ({os.path.basename(sd)} cam0 frame {fr['frame']}).")
    tiles.append(label(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), txt))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
g = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]); save(g, "weather_grid_labeled.jpg", "Labeled grid of the sky categories and weather overlays.")
json.dump(CAP, open(os.path.join(OUT, "captions.json"), "w"), indent=1)
with open(os.path.join(OUT, "README.md"), "w") as f:
    f.write("# fma_dataset_v2 pictures\n\nStills taken from rendered v2 sequences (rgb_clean unless it is a weather image).\n\n| file | caption |\n|---|---|\n")
    for n, c in CAP: f.write(f"| {n} | {c} |\n")
