"""Write the mp4 videos of every finished sequence under an output folder into <out>/videos/.
python tools/make_videos.py <out_dir> [--fps 10]
For each <out_dir>/<seq>/ with a meta.json: <out_dir>/videos/<seq>_cam<k>.mp4 (rendered frames) and
<out_dir>/videos/<seq>_cam<k>_gt.mp4 (same frames with the ground truth drawn: per-drone boxes, cluster polygons and ids, lineage events).
Videos that are newer than the sequence's meta.json are kept (resumable). VIDEOS=0 skips this step in the run scripts.
Needs ffmpeg (system, or `python -m pip install --user imageio-ffmpeg`)."""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import make_video as MV

def sequences(out):
    res = []
    for name in sorted(os.listdir(out)):
        sd = os.path.join(out, name)
        if name == "videos" or name.endswith("_tmp") or not os.path.isdir(sd): continue
        if os.path.exists(os.path.join(sd, "meta.json")): res.append(sd)
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--fps", type=int, default=10); a = ap.parse_args()
    out = os.path.normpath(a.out); vdir = os.path.join(out, "videos"); os.makedirs(vdir, exist_ok=True)
    MV.ffmpeg()   # fail early with a clear message if there is no ffmpeg
    made, kept, failed = 0, 0, 0
    for sd in sequences(out):
        seq = os.path.basename(sd); mt = os.path.getmtime(os.path.join(sd, "meta.json"))
        meta = json.load(open(os.path.join(sd, "meta.json"))); ncam = int(meta.get("n_cameras", 4))
        for k in range(ncam):
            if not os.path.isdir(os.path.join(sd, f"cam{k}", "rgb")): continue
            outs = [os.path.join(vdir, f"{seq}_cam{k}.mp4"), os.path.join(vdir, f"{seq}_cam{k}_gt.mp4")]
            if all(os.path.exists(p) and os.path.getmtime(p) >= mt for p in outs): kept += 1; continue
            try:
                MV.run(sd, k, vdir, a.fps); made += 1; print("video", seq, f"cam{k}")
            except Exception as e:
                failed += 1; print("video failed", seq, f"cam{k}", repr(e))
    print(f"videos -> {vdir}: {made} written, {kept} already up to date, {failed} failed")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()