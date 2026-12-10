"""Label check for validation-set clips (resolution-aware, any drone count; reads saved files only, no Isaac).
Per frame (all frames, or an even sample with --sample K):
  - masks/<fo>.npz ('ids') is uint32 of the clip resolution; every value is 0 or a drone id 1..N (no overflow / no id outside 1..N);
    if masks16/<fo>.png exists (only allowed when N + M <= 65,535) it is identical to the 32-bit mask
  - per-id pixel counts == drones/<fo>.npz mask_px (mask / label consistency); frames/<fo>.json n_visible (>= 4 px, GT v2 rule),
    n_ignore (1-3 px) and n_any_px == recount; frames.jsonl (if assembled) == frames/<fo>.json
  - unique ids: every pixel with id k lies within R_k = 0.8 x span_px(k) + 3 px of drone k's projected centre, so an id painted
    on another drone's pixels (id collision / wrap-around / wrong mapping) fails; drones with pixels whose centre projects outside
    the image must be within R_k of the border
  - masks_dx/<fo>.npz: uint32, values 0..M (distractors), no pixel is both drone and distractor, counts == frames json
usage: python label_check.py <clip_dir> [--sample K] [--out <json>]   (exit 1 on any failure)"""
import os, sys, json, argparse
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idmap as IDM


def check_clip(clip, sample=0):
    ri = json.load(open(os.path.join(clip, "render_info.json"))); W, H = ri["resolution"]; N = int(ri["build"]["n_drones"]); M = int(ri.get("n_distractors", 0))
    st = np.load(os.path.join(clip, "drones_static.npz")); span = st["span_m"]; ids_ok = bool(np.array_equal(st["id"], np.arange(1, N + 1)))
    frames = sorted(int(f[:6]) for f in os.listdir(os.path.join(clip, "frames")) if f.endswith(".json"))
    if sample and len(frames) > sample: frames = [frames[i] for i in np.linspace(0, len(frames) - 1, sample).round().astype(int)]
    jl = {}
    if os.path.exists(os.path.join(clip, "frames.jsonl")):
        for ln in open(os.path.join(clip, "frames.jsonl")): r = json.loads(ln); jl[r["frame"]] = r
    out = dict(clip=os.path.basename(os.path.normpath(clip)), n_drones=N, n_distractors=M, resolution=[W, H], static_ids_are_1_to_N=ids_ok, frames={})
    for fo in frames:
        fr = json.load(open(os.path.join(clip, "frames", f"{fo:06d}.json"))); dr = np.load(os.path.join(clip, "drones", f"{fo:06d}.npz"))
        m32 = IDM.read(clip, fo); m = m32.astype(np.int64); md32 = IDM.read(clip, fo, "masks_dx"); md = md32.astype(np.int64)
        p16 = os.path.join(clip, "masks16", f"{fo:06d}.png"); png16 = None
        if os.path.exists(p16): png16 = bool(IDM.png16_allowed(N, M) and np.array_equal(np.asarray(Image.open(p16)).astype(np.int64), m))
        K = np.asarray(fr["camera"]["K"], float); fx = K[0, 0]
        uv = dr["center_px"].astype(np.float64); z = dr["depth_m"].astype(np.float64); mp = dr["mask_px"]
        ys, xs = np.nonzero(m); v = m[ys, xs]; bad_range = int(((v < 1) | (v > N)).sum())
        vv = np.clip(v, 1, N); cnt = np.bincount(vv, minlength=N + 1)[1:N + 1]
        R = 0.8 * fx * span / np.maximum(z, 1e-3) + 3.0
        dpx = np.hypot(xs - uv[vv - 1, 0], ys - uv[vv - 1, 1]); far = dpx > R[vv - 1]
        present = cnt > 0; inimg = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        edge = present & ~inimg; bd = np.maximum.reduce([-uv[:, 0], uv[:, 0] - (W - 1), -uv[:, 1], uv[:, 1] - (H - 1)])
        edge_bad = int((edge & ((bd > R) | (z <= 0))).sum())
        dvals = md[md > 0]; cntd = np.bincount(dvals, minlength=M + 1)[1:M + 1] if M else np.zeros(0, int)
        dx_json = np.array([d["mask_px"] for d in fr.get("distractors", [])], int)
        r = dict(mask_dtype=str(m32.dtype), mask_shape=list(m.shape), dx_mask_dtype=str(md32.dtype), mask_bytes=os.path.getsize(IDM.mask_path(clip, fo)), png16_matches=png16, ids_out_of_range_px=bad_range, max_id=int(m.max()), unique_ids=int(present.sum()),
                 mask_px_mismatch_vs_npz=int((cnt != mp).sum()), n_visible_json=fr["n_visible"], n_visible_recount=int((cnt >= 4).sum()),
                 n_ignore_json=fr.get("n_ignore"), n_ignore_recount=int(((cnt >= 1) & (cnt <= 3)).sum()), n_any_px_json=fr.get("n_any_px"),
                 pixels_far_from_own_drone=int(far.sum()), drones_with_far_pixels=int(len(np.unique(vv[far]))), edge_drones=int(edge.sum()), edge_drones_bad=edge_bad,
                 max_dist_over_R=round(float((dpx / R[vv - 1]).max()), 3) if len(vv) else 0.0,
                 dx_out_of_range_px=int(((dvals < 1) | (dvals > M)).sum()), drone_and_dx_same_pixel=int(((m > 0) & (md > 0)).sum()),
                 dx_px_mismatch=int((cntd != dx_json).sum()) if len(dx_json) == M else -1, n_visible_ge4=int((cnt >= 4).sum()), n_px_1to3=int(((cnt >= 1) & (cnt <= 3)).sum()))
        r["jsonl_match"] = (jl.get(fo, {}).get("n_visible") == fr["n_visible"] and jl.get(fo, {}).get("camera") == fr["camera"]) if jl else None
        r["PASS"] = bool(m32.dtype == np.uint32 and md32.dtype == np.uint32 and list(m.shape) == [H, W] and list(md.shape) == [H, W] and bad_range == 0 and int(m.max()) <= N
                         and png16 in (None, True)
                         and r["mask_px_mismatch_vs_npz"] == 0 and r["n_visible_json"] == r["n_visible_recount"] and r["n_ignore_json"] == r["n_ignore_recount"]
                         and r["n_any_px_json"] == r["unique_ids"] and r["drones_with_far_pixels"] == 0 and edge_bad == 0 and r["dx_out_of_range_px"] == 0
                         and r["drone_and_dx_same_pixel"] == 0 and r["dx_px_mismatch"] == 0 and r["jsonl_match"] in (None, True) and ids_ok)
        out["frames"][fo] = r
    out["frames_checked"] = len(frames); out["frames_failed"] = [f for f, r in out["frames"].items() if not r["PASS"]]
    out["PASS"] = bool(frames) and not out["frames_failed"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--out", default=None)
    a = ap.parse_args(); res = check_clip(a.clip, a.sample)
    for fo, r in res["frames"].items():
        print(fo, json.dumps({k: r[k] for k in ("PASS", "mask_dtype", "mask_bytes", "max_id", "unique_ids", "n_visible_recount", "n_px_1to3", "mask_px_mismatch_vs_npz", "drones_with_far_pixels", "edge_drones_bad", "max_dist_over_R")}))
    print("LABEL_CHECK", "PASS" if res["PASS"] else "FAIL", res["clip"], "frames", res["frames_checked"], "failed", res["frames_failed"])
    json.dump(res, open(a.out or os.path.join(a.clip, "label_check.json"), "w"), indent=1)
    sys.exit(0 if res["PASS"] else 1)
