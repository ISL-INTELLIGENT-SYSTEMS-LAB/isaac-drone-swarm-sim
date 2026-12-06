"""Overlay the cluster ground truth on rendered frames (numpy + Pillow only): per-drone boxes (white), cluster polygons with their
ids, distractor boxes with their class (orange; distractors are never in a cluster) and the lineage event of the frame.
python tools/preview_clusters.py <seq_dir> [--cam 0] [--frames 1,60,90,150] [--out <dir>] [--clean]
-> <out>/<seq>_cam<k>_f<frame>.jpg (default out: <seq_dir>/preview_clusters)"""
import os, sys, json, argparse, colorsys
from PIL import Image, ImageDraw, ImageFont

def colour(cid):
    r, g, b = colorsys.hsv_to_rgb((cid * 0.381966) % 1.0, 0.85, 1.0); return int(255 * r), int(255 * g), int(255 * b)

def font(sz):
    for f in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try: return ImageFont.truetype(f, sz)
        except OSError: pass
    return ImageFont.load_default()

def draw(sd, cam, frames, out, clean=False, crop=None):
    cd = os.path.join(sd, f"cam{cam}"); fr = {json.loads(l)["frame"]: json.loads(l) for l in open(os.path.join(cd, "frames.jsonl"))}
    cl = {json.loads(l)["frame"]: json.loads(l) for l in open(os.path.join(cd, "clusters_gt.jsonl"))}
    lin = json.load(open(os.path.join(cd, "cluster_lineage.json"))); evs = {}
    for e in lin["events"]: evs.setdefault(e["frame"], []).append(e)
    os.makedirs(out, exist_ok=True); paths = []
    for f in frames:
        rec = fr[f]; im = Image.open(os.path.join(cd, rec["rgb_clean" if clean else "rgb"])).convert("RGB"); W, H = im.size
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); fs = max(12, H // 40); F1, F2 = font(fs), font(int(fs * 0.8))
        for c in cl[f]["clusters"]:
            col = colour(c["cluster_id"]); P = [tuple(p) for p in c["polygon_px"]]
            if len(P) >= 3: d.polygon(P, fill=col + (50,), outline=col + (255,), width=max(2, H // 360))
            x, y = c["bbox_px"][0], c["bbox_px"][1] - fs - 4
            d.text((x, max(0, y)), f"C{c['cluster_id']} n={c['count']}", fill=col + (255,), font=F1, stroke_width=2, stroke_fill=(0, 0, 0, 255))
        for dr in rec["drones"]:
            if dr["bbox_tight"]:
                x1, y1, x2, y2 = dr["bbox_tight"]; d.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=(255, 255, 255, 230), width=1)
        for dx in rec.get("distractors", []):   # distractors: orange boxes + class, never part of a cluster
            if dx["bbox_tight"]:
                x1, y1, x2, y2 = dx["bbox_tight"]; d.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=(255, 140, 0, 230), width=1)
                d.text((x2 + 5, y1 - 4), dx["class"], fill=(255, 160, 40, 255), font=F2, stroke_width=1, stroke_fill=(0, 0, 0, 255))
        lab = [f"frame {f}", f"clusters {len(cl[f]['clusters'])}", f"stragglers {len(cl[f]['stragglers'])}"]
        for e in evs.get(f, []):
            lab.append(e["event"] + (f" C{e['parent']} -> " + ",".join(f"C{x}" for x in e["children"]) if e["event"] == "split" else f" C{e.get('cluster_id', e.get('child'))}"))
        d.rectangle([0, 0, int(fs * 15), int(len(lab) * fs * 1.1 + 8)], fill=(0, 0, 0, 140))
        for k, t in enumerate(lab): d.text((6, 4 + k * fs * 1.1), t, fill=(255, 255, 255, 255), font=F2)
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        if crop: im = im.crop(crop)
        p = os.path.join(out, f"{os.path.basename(os.path.normpath(sd))}_cam{cam}_f{f:03d}.jpg"); im.save(p, quality=92); paths.append(p)
    return paths

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("seq"); ap.add_argument("--cam", type=int, default=0); ap.add_argument("--frames", default="")
    ap.add_argument("--out", default=None); ap.add_argument("--clean", action="store_true"); a = ap.parse_args()
    fr = [int(x) for x in a.frames.split(",") if x] or [json.loads(l)["frame"] for l in open(os.path.join(a.seq, f"cam{a.cam}", "frames.jsonl"))][::30]
    for p in draw(a.seq, a.cam, fr, a.out or os.path.join(a.seq, "preview_clusters"), a.clean): print(p)
