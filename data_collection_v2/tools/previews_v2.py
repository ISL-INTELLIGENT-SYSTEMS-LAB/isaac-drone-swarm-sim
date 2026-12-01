"""Preview images for fma_dataset_v2 (numpy, Pillow, opencv-python).
python previews_v2.py <data_dir> <out_dir>  -> park_views.png, distractor_overlay.png, weather_grid.png (+ validate.py writes the per-sequence warp checks)"""
import os, sys, json, glob
import numpy as np, cv2
from PIL import Image
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
seqs = sorted(p for p in glob.glob(os.path.join(D, "*")) if os.path.exists(os.path.join(p, "meta.json")))
metas = {os.path.basename(p): json.load(open(os.path.join(p, "meta.json"))) for p in seqs}
def frames(sd, i): return [json.loads(l) for l in open(os.path.join(sd, f"cam{i}", "frames.jsonl"))]
def im(sd, i, fr, key="rgb"): return np.asarray(Image.open(os.path.join(sd, f"cam{i}", fr[key])).convert("RGB"))
def label(img, txt, scale=0.8):
    img = img.copy(); cv2.rectangle(img, (0, 0), (min(img.shape[1], int(15 * scale / 0.8 * len(txt)) + 20), int(40 * scale / 0.8)), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, int(28 * scale / 0.8)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA); return img
def grid(tiles, cols, w=640):
    h = int(w * 9 / 16); tiles = [cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA) for t in tiles]
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)])
# 1) park scene views: clean renders, one per view type x a few sequences
pick = []
for v in ("up", "horizon", "canopy"):
    c = [s for s, m in metas.items() if m["view"] == v]
    pick += c[:2]
tiles = []
for s in pick:
    sd = os.path.join(D, s); F = frames(sd, 0); fr = F[len(F) // 2]; m = metas[s]
    tiles.append(label(im(sd, 0, fr, "rgb_clean"), f"{s} cam0 | {m['view']} | sky {m['lighting']['sky']} (clean)", 0.6))
Image.fromarray(grid(tiles, 2)).save(os.path.join(OUT, "park_views.png"))
# 2) distractor class overlay: sequence with most visible distractors
COL = {"drone": (0, 255, 0), "bird": (255, 200, 0), "plane": (0, 180, 255), "helicopter": (255, 60, 200)}
best = None
for s in metas:
    sd = os.path.join(D, s)
    for i in range(4):
        for fi, fr in enumerate(frames(sd, i)):
            k = sum(1 for d in fr["distractors"] if d["bbox_tight"] is not None); cl = len({d["class"] for d in fr["distractors"] if d["bbox_tight"] is not None})
            sc = cl * 100 + k + (5 if fr["n_visible"] else 0)
            if best is None or sc > best[0]: best = (sc, s, i, fi)
if best:
    _, s, i, fi = best; sd = os.path.join(D, s); fr = frames(sd, i)[fi]; img = im(sd, i, fr, "rgb_clean"); ma = np.asarray(Image.open(os.path.join(sd, f"cam{i}", fr["mask_all"])))
    ov = img.copy(); cls = np.zeros(ma.shape, np.int32); cls[(ma > 0) & (ma < 1000)] = 1; cls[(ma > 1000) & (ma < 2000)] = 2; cls[(ma > 2000) & (ma < 3000)] = 3; cls[ma > 3000] = 4
    for c, nm in enumerate(("drone", "bird", "plane", "helicopter"), 1): m_ = cls == c; ov[m_] = (0.3 * ov[m_] + 0.7 * np.array(COL[nm])).astype(np.uint8)
    for d in fr["drones"]:
        if d["bbox_tight"]: x1, y1, x2, y2 = d["bbox_tight"]; cv2.rectangle(ov, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), COL["drone"], 1)
    for d in fr["distractors"]:
        if d["bbox_tight"]:
            x1, y1, x2, y2 = d["bbox_tight"]; cv2.rectangle(ov, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), COL[d["class"]], 2)
            cv2.putText(ov, f"{d['class']} {d['id']}", (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[d["class"]], 2, cv2.LINE_AA)
    leg = "green = drone (ids 1..N, in drone labels) | yellow = bird | blue = plane | pink = helicopter (distractor ids, never in drone labels)"
    top = np.hstack([label(img, f"{s} cam{i} frame {fi + 1} rgb_clean", 0.6), label(ov, "masks_all classes + boxes", 0.6)])
    # zoom on distractor boxes
    bb = [d["bbox_tight"] for d in fr["distractors"] if d["bbox_tight"]] + [d["bbox_tight"] for d in fr["drones"] if d["bbox_tight"]]
    zt = []
    for b in sorted(bb, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:4]:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; hw = max(40, (b[2] - b[0]) * 1.5, (b[3] - b[1]) * 1.5 * 16 / 9); hh = hw * 9 / 16
        x0, y0 = int(np.clip(cx - hw, 0, 1280 - 2 * hw)), int(np.clip(cy - hh, 0, 720 - 2 * hh)); zt.append(cv2.resize(ov[y0:y0 + int(2 * hh), x0:x0 + int(2 * hw)], (320, 180), interpolation=cv2.INTER_NEAREST))
    while len(zt) < 4: zt.append(np.zeros((180, 320, 3), np.uint8))
    bot = cv2.resize(np.hstack(zt), (top.shape[1], int(top.shape[1] / 1280 * 180)))
    out = np.vstack([top, bot]); out = np.vstack([out, np.zeros((40, out.shape[1], 3), np.uint8)]); cv2.putText(out, leg, (10, out.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    Image.fromarray(out).save(os.path.join(OUT, "distractor_overlay.png"))
# 3) weather grid: one tile per (sky, overlay) combination found
seen = {}; 
for s, m in metas.items():
    key = (m["lighting"]["sky"], m["weather"]["overlay"])
    if key not in seen or m["view"] == "horizon": seen[key] = s
tiles = []
for (sky, ovl), s in sorted(seen.items()):
    sd = os.path.join(D, s); F = frames(sd, 0); fr = F[len(F) // 2]; m = metas[s]; vis = m["weather"].get("visibility_m")
    tiles.append(label(im(sd, 0, fr, "rgb"), f"{sky} + {ovl}" + (f" (vis {vis:.0f} m)" if vis else "") + f" | sun {m['lighting']['sun_elevation_deg']:.0f} deg", 0.6))
Image.fromarray(grid(tiles, 3, 520)).save(os.path.join(OUT, "weather_grid.png"))
print("previews", os.listdir(OUT))
