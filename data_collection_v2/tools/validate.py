"""Checks for fma_dataset_v2 sequences (numpy, Pillow, opencv-python). Writes <out>/validation.json and preview PNGs.
python validate.py <data_dir> <out_dir> [--frames 1,20] [--previews seq_id,...]"""
import os, sys, json, glob, argparse, itertools
import numpy as np, cv2
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fma_geom as G

def rgb(sd, i, fr, key="rgb_clean"): return np.asarray(Image.open(os.path.join(sd, f"cam{i}", fr.get(key, fr["rgb"]))).convert("RGB"))
def mask_all(sd, i, fr): return np.asarray(Image.open(os.path.join(sd, f"cam{i}", fr["mask_all"])))
def depth(sd, i, fr): return np.load(os.path.join(sd, f"cam{i}", fr["depth"]))["depth"]
def mask(sd, i, fr): return np.asarray(Image.open(os.path.join(sd, f"cam{i}", fr["mask"])))

def sift_check(A, B, Hm, valid_ref):
    """SIFT matches (ratio test) restricted to valid ref pixels; error of mov keypoint vs H(ref keypoint)."""
    s = cv2.SIFT_create(4000); ga, gb = cv2.cvtColor(A, cv2.COLOR_RGB2GRAY), cv2.cvtColor(B, cv2.COLOR_RGB2GRAY)
    ka, da = s.detectAndCompute(ga, (valid_ref * 255).astype(np.uint8)); kb, db = s.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10: return None
    m = cv2.BFMatcher().knnMatch(da, db, k=2); good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8: return {"n_matches": len(good)}
    p = np.float64([ka[g.queryIdx].pt for g in good]); q = np.float64([kb[g.trainIdx].pt for g in good])
    e = np.linalg.norm(G.apply_H(Hm, p) - q, axis=1); inl = e < 3
    return {"n_matches": len(good), "inlier_frac_3px": round(float(inl.mean()), 4), "median_err_px_inliers": round(float(np.median(e[inl])), 4) if inl.any() else None}

def check_seq(sd, frames_to_check):
    meta = json.load(open(os.path.join(sd, "meta.json"))); pairs = json.load(open(os.path.join(sd, "pairs.json")))
    W, H, nc, N = meta["width"], meta["height"], meta["n_cameras"], meta["n_drones"]
    F = [[json.loads(l) for l in open(os.path.join(sd, f"cam{i}", "frames.jsonl"))] for i in range(nc)]
    res = {"seq": meta["seq_id"], "n_drones": N, "frames": [len(f) for f in F], "files_ok": True, "ids": {}, "projection": {}, "pairs": []}
    # files
    for i in range(nc):
        for fr in F[i]:
            for k in ("rgb", "rgb_clean", "depth", "mask", "mask_all"):
                if not os.path.exists(os.path.join(sd, f"cam{i}", fr[k])): res["files_ok"] = False
    # ids: mask values subset of 1..N; mask pixels of id k cover the projected centre (when unoccluded & big enough); bbox == mask extent
    bad_vals = 0; centre_hits = centre_tests = 0; bbox_bad = 0; cam_proj_err = []
    for i in range(nc):
        for fi in frames_to_check:
            fr = F[i][fi]; mk = mask(sd, i, fr); vals = set(np.unique(mk).tolist()) - {0}
            bad_vals += len([v for v in vals if v < 1 or v > N])
            for d in fr["drones"]:
                if d["bbox_tight"] is not None:
                    ys, xs = np.nonzero(mk == d["id"])
                    if [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] != d["bbox_tight"]: bbox_bad += 1
                    if d["mask_px"] >= 30 and d.get("centre_occluded") is False:
                        u, v = d["center_px"]; ui, vi = int(round(u)), int(round(v)); centre_tests += 1
                        win = mk[max(0, vi - 2):vi + 3, max(0, ui - 2):ui + 3]; centre_hits += int((win == d["id"]).any())
            # Replicator V/P projection vs K,R,t projection of the drone centres
            c = G.camera(fr["camera"], W, H); poses = [json.loads(l) for l in open(os.path.join(sd, "poses.jsonl"))][fi]
            X = np.array([p["pos_m"] for p in poses["drones"]]); a, _ = G.project_vp(X, c["V"], c["P"], W, H); b, _ = G.project(c, X)
            cam_proj_err.append(float(np.abs(a - b).max()))
    # same id across cameras: ids visible in each camera are a subset of the sequence's drones and their 3D pose is shared
    # distractor separation: never in drone labels
    DID = {d["id"] for d in meta["distractors"]}; leak = dict(drone_mask_values_ge_1000=0, masks_all_drone_px_mismatch=0, distractor_px_in_drone_mask=0, masks_all_unknown_ids=0,
                                                               gt_txt_ids_outside_1_N=0, gt_distractors_ids_not_distractors=0, frames_drone_ids_not_1_N=0, cluster_ids_not_drones=0, distractor_bbox_vs_mask_mismatch=0)
    for i in range(nc):
        for fi in frames_to_check:
            fr = F[i][fi]; mk = mask(sd, i, fr); ma = mask_all(sd, i, fr)
            leak["drone_mask_values_ge_1000"] += int((mk >= 1000).sum()); dr = (ma > 0) & (ma < 1000)
            leak["masks_all_drone_px_mismatch"] += int((ma[dr] != mk[dr]).sum()) + int(((mk > 0) & ~dr).sum()); leak["distractor_px_in_drone_mask"] += int((mk[ma >= 1000] > 0).sum())
            leak["masks_all_unknown_ids"] += len([v for v in np.unique(ma[ma >= 1000]).tolist() if v not in DID])
            if [d["id"] for d in fr["drones"]] != list(range(1, N + 1)): leak["frames_drone_ids_not_1_N"] += 1
            for d in fr["distractors"]:
                if d["bbox_tight"] is not None:
                    ys, xs = np.nonzero(ma == d["id"])
                    if [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] != d["bbox_tight"]: leak["distractor_bbox_vs_mask_mismatch"] += 1
        for ln in open(os.path.join(sd, f"cam{i}", "gt", "gt.txt")):
            if ln.strip() and not (1 <= int(ln.split(",")[1]) <= N): leak["gt_txt_ids_outside_1_N"] += 1
        for ln in open(os.path.join(sd, f"cam{i}", "gt", "gt_distractors.txt")):
            if ln.strip() and int(ln.split(",")[1]) not in DID: leak["gt_distractors_ids_not_distractors"] += 1
        for ln in open(os.path.join(sd, f"cam{i}", "clusters.jsonl")):
            c = json.loads(ln)
            leak["cluster_ids_not_drones"] += sum(1 for cl in c["clusters"] for x in cl["ids"] if not 1 <= x <= N)
    # birds keep >= 15 m (distractors.BIRD_SEP_M) from every drone in 3D, every frame (from poses.jsonl, independent of the plan)
    leak["bird_drone_pairs_closer_than_15m"] = 0; mind = None
    if os.path.exists(os.path.join(sd, "poses.jsonl")):
        for ln in open(os.path.join(sd, "poses.jsonl")):
            r = json.loads(ln); D_ = np.array([d["pos_m"] for d in r["drones"]], float).reshape(-1, 3)
            Bp = np.array([d["pos_m"] for d in r["distractors"] if d["class"] == "bird"], float).reshape(-1, 3)
            if len(D_) and len(Bp):
                dd = np.linalg.norm(Bp[:, None] - D_[None], axis=2); leak["bird_drone_pairs_closer_than_15m"] += int((dd < 15.0).sum()); mind = float(dd.min()) if mind is None else min(mind, float(dd.min()))
    res["distractor_separation"] = leak; res["n_distractors"] = len(DID); res["bird_min_drone_distance_m"] = None if mind is None else round(mind, 2)
    import cluster_gt; res["cluster_gt"] = cluster_gt.validate(sd, N)   # tracked clusters: ids, membership, polygons, lineage, scripted split / merge
    res["ids"] = {"mask_values_outside_1..N": bad_vals, "bbox_vs_mask_mismatch": bbox_bad, "centre_in_own_mask": f"{centre_hits}/{centre_tests}"}
    res["projection"] = {"VP_vs_KRt_max_px": round(max(cam_proj_err), 6)}
    # pairs
    fr0 = frames_to_check[0]
    for pr in pairs["pairs"]:
        i, j = int(pr["ref"][3:]), int(pr["mov"][3:])
        if j < i: continue
        a, b = F[i][fr0], F[j][fr0]; A, B = rgb(sd, i, a), rgb(sd, j, b); dA, dB = depth(sd, i, a), depth(sd, j, b)
        ca, cb = G.camera(a["camera"], W, H), G.camera(b["camera"], W, H)
        Hg = np.array(pr["H_ground_plane"]); Hi = np.array(pr["H_infinity"]); same = pr["relation"].startswith("same")
        pm = G.plane_mask(dA, ca); flow, code = G.correspondences(dA, ca, cb, dB)
        # 1) depth+pose correspondences vs H on ground-plane pixels that are visible in mov
        sel = pm & (code == 1); v, u = np.nonzero(sel)
        r = {"pair": f"{pr['ref']}->{pr['mov']}", "relation": pr["relation"], "overlap": pr["overlap_fraction_frame1"], "level": pr["overlap_level"]}
        if len(u):
            q = G.apply_H(Hg, np.c_[u, v].astype(float)); e = np.linalg.norm(q - flow[v, u], axis=1)
            r["ground_px"] = int(len(u)); r["H_vs_depth_corr_err_px"] = {"median": round(float(np.median(e)), 4), "p95": round(float(np.percentile(e, 95)), 4), "max": round(float(e.max()), 4)}
        if same:
            vv, uu = np.nonzero(np.isin(code, (1, 2))); q = G.apply_H(Hi, np.c_[uu, vv].astype(float)); e = np.linalg.norm(q - flow[vv, uu], axis=1)
            r["rotation_only_H_vs_corr_all_pixels_err_px"] = {"median": round(float(np.median(e)), 4), "max": round(float(e.max()), 4)}
        # 2) photometric: warp ref into mov with the GT and compare on the valid region, vs the same warp shifted by 2 px
        # 0) cross-camera ids: drone pixels of ref mapped with depth + poses land on the same id in mov
        mA, mB = mask(sd, i, a), mask(sd, j, b); dv, du = np.nonzero((mA > 0) & (code == 1))
        if len(du):
            fu = np.clip(np.rint(flow[dv, du, 0]).astype(int), 0, W - 1); fv = np.clip(np.rint(flow[dv, du, 1]).astype(int), 0, H - 1)
            r["cross_camera_id_agreement"] = {"drone_px": int(len(du)), "same_id_frac": round(float((mB[fv, fu] == mA[dv, du]).mean()), 4)}
        Hcheck = Hi if same else Hg
        validA = (np.isin(code, (1, 2)) if same else (pm & (code == 1))).astype(np.uint8)
        Wp = cv2.warpPerspective(A, Hcheck, (W, H), flags=cv2.INTER_LINEAR); Mw = cv2.warpPerspective(validA, Hcheck, (W, H), flags=cv2.INTER_NEAREST) > 0
        T = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1.0]]) @ Hcheck; Ws = cv2.warpPerspective(A, T, (W, H), flags=cv2.INTER_LINEAR)
        if Mw.sum() > 1000:
            ga, gb, gs = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (Wp, B, Ws)]
            r["photometric_mae_gt"] = round(float(np.abs(ga - gb)[Mw].mean()), 3); r["photometric_mae_shift2px"] = round(float(np.abs(gs - gb)[Mw].mean()), 3)
            sc = sift_check(A, B, Hcheck, validA.astype(bool))
            if sc: r["sift_vs_gt"] = sc
        res["pairs"].append(r)
    return res

def previews(sd, out, tag):
    meta = json.load(open(os.path.join(sd, "meta.json"))); pairs = json.load(open(os.path.join(sd, "pairs.json")))
    W, H, nc = meta["width"], meta["height"], meta["n_cameras"]
    F = [[json.loads(l) for l in open(os.path.join(sd, f"cam{i}", "frames.jsonl"))] for i in range(nc)]
    fi = len(F[0]) // 2
    ims = [rgb(sd, i, F[i][fi]) for i in range(nc)]
    ims += [np.zeros_like(ims[0]) for _ in range(4 - nc)]   # single still camera sequences: one tile, the others black
    def label(im, txt):
        im = im.copy(); cv2.rectangle(im, (0, 0), (min(W, 16 * len(txt) + 20), 44), (0, 0, 0), -1); cv2.putText(im, txt, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA); return im
    roles = [c["role"] for c in meta["cameras"]] + ["(no camera)"] * max(0, 4 - nc)
    grid = np.vstack([np.hstack([label(ims[0], f"cam0 {roles[0]}"), label(ims[1], f"cam1 {roles[1]}")]), np.hstack([label(ims[2], f"cam2 {roles[2]}"), label(ims[3], f"cam3 {roles[3]}")])])
    grid = cv2.resize(grid, (W, H)); cv2.putText(grid, f"{meta['seq_id']}  frame {fi + 1}  {meta['n_drones']} drones  {meta['lighting']['hdri']}", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    Image.fromarray(grid).save(os.path.join(out, f"{tag}_rgb_multiview.png"))
    # segmentation / id overlay (same id colours in every camera)
    rng = np.random.default_rng(3); pal = rng.integers(60, 255, (meta["n_drones"] + 1, 3)).astype(np.uint8); pal[0] = 0
    tiles = []
    for i in range(nc):
        im = ims[i].copy(); mk = mask(sd, i, F[i][fi]); col = pal[mk]; m = mk > 0; im[m] = (0.35 * im[m] + 0.65 * col[m]).astype(np.uint8)
        for d in F[i][fi]["drones"]:
            if d["bbox_tight"] is None: continue
            x1, y1, x2, y2 = d["bbox_tight"]; c = tuple(int(x) for x in pal[d["id"]]); cv2.rectangle(im, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), c, 1)
        bb = [d["bbox_tight"] for d in F[i][fi]["drones"] if d["bbox_tight"] is not None]
        if bb:   # zoom on the drones so ids are readable
            b = np.array(bb); x1, y1 = b[:, 0].min(), b[:, 1].min(); x2, y2 = b[:, 2].max(), b[:, 3].max()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; hw = min(max((x2 - x1) * 0.6 + 20, (y2 - y1) * 0.6 * W / H + 20, 160), W / 2); hh = hw * H / W
            xa, ya = int(np.clip(cx - hw, 0, W - 2 * hw)), int(np.clip(cy - hh, 0, H - 2 * hh)); im = cv2.resize(im[ya:ya + int(2 * hh), xa:xa + int(2 * hw)], (W, H), interpolation=cv2.INTER_NEAREST)
            for d in F[i][fi]["drones"]:
                if d["bbox_tight"] is None: continue
                sx = W / (2 * hw); x, y = (d["bbox_tight"][0] - xa) * sx, (d["bbox_tight"][1] - ya) * sx
                cv2.putText(im, str(d["id"]), (int(x), max(14, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(im, str(d["id"]), (int(x), max(14, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, tuple(int(c) for c in pal[d["id"]]), 1, cv2.LINE_AA)
        tiles.append(label(im, f"cam{i} (zoom on drones)"))
    tiles += [np.zeros_like(tiles[0]) for _ in range(4 - len(tiles))]
    g2 = cv2.resize(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), (W, H)); Image.fromarray(g2).save(os.path.join(out, f"{tag}_ids_overlay.png"))
    # zoomed crop of cam0 ids
    # homography warp overlay for the 0->1 (rotation-only) and 0->2 (ground plane) pairs
    rows = []
    for pr in pairs["pairs"]:
        if pr["ref"] != "cam0" or pr["mov"] not in ("cam1", "cam2", "cam3"): continue
        j = int(pr["mov"][3:]); same = pr["relation"].startswith("same")
        up = meta["view"] != "down"; Hm = np.array(pr["H_infinity"] if (same or up) else pr["H_ground_plane"])
        Wp = cv2.warpPerspective(ims[0], Hm, (W, H)); Mw = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H)) > 0
        B = ims[j]; ov = B.copy(); ov[Mw] = (0.5 * Wp[Mw] + 0.5 * B[Mw]).astype(np.uint8)
        # checkerboard
        cb = B.copy(); yy, xx = np.mgrid[0:H, 0:W]; chk = (((yy // 80) + (xx // 80)) % 2 == 0) & Mw; cb[chk] = Wp[chk]
        which = "H_infinity (shared centre: exact everywhere)" if same else ("H_infinity (exact on sky only)" if up else "H_ground_plane (exact on ground)")
        x0, y0 = W // 4, H // 4; crop = lambda im: cv2.resize(im[y0:y0 + H // 2, x0:x0 + W // 2], (W, H), interpolation=cv2.INTER_NEAREST)   # 2x zoom on the centre
        rows.append(np.hstack([label(crop(ov), f"cam0 warped onto {pr['mov']}: 50/50 blend (2x zoom)"), label(crop(cb), f"checkerboard, {which}"[:60])]))
    if rows:
        g3 = np.vstack(rows); g3 = cv2.resize(g3, (W, int(W * g3.shape[0] / g3.shape[1]))); Image.fromarray(g3).save(os.path.join(out, f"{tag}_homography_warp_check.png"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--frames", default="0,-1"); ap.add_argument("--previews", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    seqs = sorted(d for d in glob.glob(os.path.join(a.data, "*")) if os.path.exists(os.path.join(d, "meta.json")))
    allr = []
    for sd in seqs:
        n = len(open(os.path.join(sd, "cam0", "frames.jsonl")).readlines()); fr = sorted(set((int(x) % n) for x in a.frames.split(",")))
        r = check_seq(sd, fr); allr.append(r); print(json.dumps(r)[:1500], flush=True)
    json.dump(allr, open(os.path.join(a.out, "validation.json"), "w"), indent=1)
    for s in [x for x in a.previews.split(",") if x]:
        previews(os.path.join(a.data, s), a.out, s)
