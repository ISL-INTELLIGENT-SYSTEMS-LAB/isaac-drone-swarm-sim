"""Per-sequence ground truth derived from the rendered data (numpy + Pillow only; runs inside or outside Isaac Sim).
python postprocess.py <seq_dir> [...]   -> <seq>/pairs.json, <seq>/cam*/clusters.jsonl (raw per-frame groups, kept for v2 compatibility)
and the tracked cluster ground truth of cluster_gt.py: <seq>/cam*/clusters_gt.jsonl, cluster_lineage.json, gt/gt_clusters.txt"""
import os, sys, json, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fma_geom as G

CLUSTER_EPS_1080 = 40.0; CLUSTER_MIN = 3

def load_frames(sd, i):
    return [json.loads(l) for l in open(os.path.join(sd, f"cam{i}", "frames.jsonl"))]

def level(x): return "high" if x >= 0.6 else ("medium" if x >= 0.3 else "low")

def run(sd):
    meta = json.load(open(os.path.join(sd, "meta_pending.json" if os.path.exists(os.path.join(sd, "meta_pending.json")) else "meta.json")))
    W, H, nc = meta["width"], meta["height"], meta["n_cameras"]
    frames = [load_frames(sd, i) for i in range(nc)]
    cams = [G.camera(fr[0]["camera"], W, H) for fr in frames]
    static = all(np.allclose(fr[0]["camera"]["cameraViewTransform"], fr[-1]["camera"]["cameraViewTransform"], atol=1e-6) for fr in frames)
    dep = [np.load(os.path.join(sd, f"cam{i}", frames[i][0]["depth"]))["depth"] for i in range(nc)]
    pairs = []
    for i, j in itertools.permutations(range(nc), 2):
        a, b = cams[i], cams[j]; same = float(np.linalg.norm(a["C"] - b["C"])) < 1e-3
        Hp = G.H_plane_projected(a, b); Ha = G.H_plane_analytic(a, b); Hi = G.H_infinity(a, b)
        flow, code = G.correspondences(dep[i], a, b, dep[j])
        ov = float(np.isin(code, (1, 2)).mean()); pm = G.plane_mask(dep[i], a)
        ov_plane = float((pm & np.isin(code, (1,))).mean())
        # agreement of the two homography methods on the image corners (pixels)
        cr = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1], [W / 2, H / 2]], float)
        dis = float(np.abs(G.apply_H(Hp, cr) - G.apply_H(Ha, cr)).max())
        pairs.append({"ref": f"cam{i}", "mov": f"cam{j}", "relation": "same_centre_rotation_only" if same else "translated_parallax",
                      "baseline_m": round(float(np.linalg.norm(a["C"] - b["C"])), 3),
                      "H_ground_plane": np.round(Hp, 10).tolist(), "H_infinity": np.round(Hi, 10).tolist(),
                      "H_exact_for": "all pixels (shared camera centre)" if same else "H_ground_plane: ground-plane pixels (z=0, see plane mask); H_infinity: sky pixels",
                      "overlap_fraction_frame1": round(ov, 4), "overlap_level": level(ov), "ground_plane_overlap_fraction_frame1": round(ov_plane, 4),
                      "ref_ground_plane_pixel_fraction_frame1": round(float(pm.mean()), 4), "H_methods_max_disagreement_px": round(dis, 6)})
    json.dump({"note": "H maps ref pixels -> mov pixels (p_mov ~ H p_ref), OpenCV pixel centres, H[2][2] = 1. Rig is static for the whole sequence.",
               "rig_static": bool(static), "pairs": pairs}, open(os.path.join(sd, "pairs.json"), "w"), indent=1)
    eps = CLUSTER_EPS_1080 * H / 1080.0
    for i in range(nc):
        with open(os.path.join(sd, f"cam{i}", "clusters.jsonl"), "w") as f:
            for fr in frames[i]:
                ds = [d for d in fr["drones"] if d["depth_m"] > 0 and -0.5 <= d["center_px"][0] < W - 0.5 and -0.5 <= d["center_px"][1] < H - 0.5]
                P = np.array([d["center_px"] for d in ds]).reshape(-1, 2); lab = G.dbscan(P, eps, CLUSTER_MIN)
                cl = []
                for c in sorted(set(lab.tolist()) - {-1}):
                    m = lab == c; q = P[m]
                    cl.append({"cluster": int(c), "count": int(m.sum()), "centroid_px": np.round(q.mean(0), 2).tolist(), "ids": [ds[k]["id"] for k in np.nonzero(m)[0]],
                               "bbox_px": np.round([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], 1).tolist()})
                f.write(json.dumps({"frame": fr["frame"], "rule": {"eps_px": round(eps, 3), "min_drones": CLUSTER_MIN, "points": "projected 3D drone centres inside the image"},
                                    "n_in_image": len(ds), "clusters": cl, "stragglers": [ds[k]["id"] for k in np.nonzero(lab == -1)[0]]}, separators=(",", ":")) + "\n")
    import cluster_gt
    return {"pairs": len(pairs), "static": static, "cluster_gt": cluster_gt.run(sd)}

if __name__ == "__main__":
    for sd in sys.argv[1:]: print(sd, run(sd))
