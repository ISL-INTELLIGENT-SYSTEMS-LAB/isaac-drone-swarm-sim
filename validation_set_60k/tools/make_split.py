"""Validation split manifest: out/splits/validation.json (+ validation_frames.txt, one 'rgb mask' pair per line; masks are uint32 .npz, key 'ids', paths relative to out/).
Lists every clip under out/clips/ that has a manifest.json; clips whose label check failed are listed under 'excluded'.
usage: python make_split.py <out_dir>"""
import os, sys, json, glob, datetime

out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "out"); os.makedirs(os.path.join(out, "splits"), exist_ok=True)
clips, excluded, lines = [], [], []
for mp in sorted(glob.glob(os.path.join(out, "clips", "*", "manifest.json"))):
    m = json.load(open(mp)); d = os.path.dirname(mp); cid = m["clip_id"]
    frames = sorted(int(os.path.basename(p)[:6]) for p in glob.glob(os.path.join(d, "rgb", "*.png")))
    rec = dict(clip_id=cid, pattern=m["pattern"], camera=m["camera"]["name"], camera_family=m["camera"]["family"], weather=(m.get("weather") or {}).get("name"), seed=m["seed"], n_drones=m["n_drones"],
               n_distractors=m["n_distractors"], resolution=m["resolution"], frames=len(frames), frames_total=m["frames_total"],
               rgb=f"clips/{cid}/rgb", masks=f"clips/{cid}/masks", mask_format=m.get("mask_format"), mask_dtype=m.get("mask_dtype"), masks_dx=f"clips/{cid}/masks_dx", frames_jsonl=f"clips/{cid}/frames.jsonl",
               drones=f"clips/{cid}/drones", gt_v2=f"clips/{cid}/gt_v2", manifest=f"clips/{cid}/manifest.json", label_check=m.get("label_check"))
    if m.get("label_check") and not m["label_check"]["PASS"]: excluded.append(dict(rec, reason="label check failed")); continue
    if not frames: excluded.append(dict(rec, reason="no post-processed rgb frames")); continue
    clips.append(rec); lines += [f"clips/{cid}/rgb/{f:06d}.png clips/{cid}/masks/{f:06d}.npz" for f in frames]
split = dict(split="validation", purpose="U-Net validation (held-out: separate seeds, cameras and motion patterns; no training use)", created=datetime.datetime.now().isoformat(timespec="seconds"),
             n_clips=len(clips), n_frames=len(lines), patterns=sorted({c["pattern"] for c in clips}), cameras=sorted({c["camera"] for c in clips}), clips=clips, excluded=excluded,
             pairs_file="splits/validation_frames.txt")
json.dump(split, open(os.path.join(out, "splits", "validation.json"), "w"), indent=1)
open(os.path.join(out, "splits", "validation_frames.txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
print("split:", len(clips), "clips,", len(lines), "frames; excluded", [e["clip_id"] for e in excluded], "->", os.path.join(out, "splits", "validation.json"))
