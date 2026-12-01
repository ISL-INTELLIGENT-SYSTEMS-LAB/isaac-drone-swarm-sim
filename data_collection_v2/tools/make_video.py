"""mp4 videos of one camera of a rendered sequence: the rgb frames, and the same frames with the ground truth drawn on
(per-drone boxes, cluster polygons + ids, lineage events; distractors are not part of clusters).
python tools/make_video.py <seq_dir> [--cam 0] [--out <dir>] [--fps 10]
-> <out>/<seq>_cam<k>.mp4 and <out>/<seq>_cam<k>_gt.mp4 (default out: the sequence folder)
Needs an ffmpeg binary: the system one, or `python -m pip install --user imageio-ffmpeg` (bundles one)."""
import os, sys, json, shutil, argparse, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import preview_clusters as PC

def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe: return exe
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError: sys.exit("no ffmpeg: install one, or run  <python> -m pip install --user imageio-ffmpeg")

def encode(pattern, out, fps):
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", out], check=True)

def run(sd, cam=0, out=None, fps=10):
    sd = os.path.normpath(sd); out = out or sd; os.makedirs(out, exist_ok=True); name = f"{os.path.basename(sd)}_cam{cam}"
    frames = [json.loads(l)["frame"] for l in open(os.path.join(sd, f"cam{cam}", "frames.jsonl"))]
    encode(os.path.join(sd, f"cam{cam}", "rgb", "%06d.jpg"), os.path.join(out, name + ".mp4"), fps)
    with tempfile.TemporaryDirectory() as tmp:
        for p in PC.draw(sd, cam, frames, tmp): os.replace(p, os.path.join(tmp, "%06d.jpg" % int(p[-7:-4])))
        encode(os.path.join(tmp, "%06d.jpg"), os.path.join(out, name + "_gt.mp4"), fps)
    return [os.path.join(out, name + ".mp4"), os.path.join(out, name + "_gt.mp4")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("seq"); ap.add_argument("--cam", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args(); print("\n".join(run(a.seq, a.cam, a.out, a.fps)))
