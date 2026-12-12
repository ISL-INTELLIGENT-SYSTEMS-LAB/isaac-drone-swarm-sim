"""Evaluation ground truth for the spec's metric suite (spec section 6b), derived from a rendered clip (or a synthetic test clip)
without re-rendering. Run after build_gt_v2_valset.py.
usage: python build_eval_gt.py <clip_dir> [--out <clip>/gt_eval] [--density-sigma 2.0]
out (gt_eval/):
  occupancy/<fo>.npz   key "occ" uint8 (H, W): 1 where the drone mask is non-zero (occupancy IoU / Dice, D5 swarm mask)
  density/<fo>.npz     key "density" float32 (H, W): every in-image drone's projected centre (drones/<fo>.npz center_px, including
                       drones with 0 mask px: sub-pixel, merged or occluded) splatted and smoothed with a Gaussian of sigma px;
                       the sum is n_points. Also "count" uint16: drones per pixel before smoothing. (D4 density, count MAE / RMSE)
  clusters_spec.jsonl  per frame, spec section 2 records: cluster_id, polygon (outer contour of the cluster's drone pixels dilated by
                       the GT link radius, simplified to ~2 px), centroid (density-weighted), area_px, est_count, state
  lineage_spec.json    spec lineage DAG: nodes = cluster ids (never reused); events birth, death, split (parent -> children, parent id
                       ends, every child gets a new id), merge (parents -> child, new id), continue; plus the same events under the
                       "largest child keeps the parent id" convention (spec section 5 flag). Deaths = clusters whose last frame is not
                       the clip's last frame and that are not ended by a split / merge / absorb.
  strata.json          per-clip strata for per-stratum reporting (spec 6a): sky, tree-line overlap, density, motion, events, counts
  summary.json         per-frame totals"""
import os, sys, json, argparse
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import idmap as IDM

LINK_PX = 10


def read_mask(clip, f):
    p = IDM.mask_path(clip, f)
    if os.path.exists(p): return IDM.read(clip, f)
    from PIL import Image   # older synthetic test clips stored 16-bit PNG masks
    return np.asarray(Image.open(os.path.join(clip, "masks", f"{f:06d}.png")))


def jdump(o, p): json.dump(o, open(p, "w"), separators=(",", ":"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))


def simplify(pts, tol=2.0):
    try:
        import cv2
        a = cv2.approxPolyDP(np.asarray(pts, np.float32).reshape(-1, 1, 2), tol, True).reshape(-1, 2)
        return np.round(a, 1).tolist()
    except Exception:
        return np.round(np.asarray(pts), 1).tolist()[::2]


def outer_polygon(region):
    try:
        import cv2
        cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: return []
        c = max(cs, key=cv2.contourArea).reshape(-1, 2)
        return simplify(c + 0.5)
    except Exception:
        ys, xs = np.nonzero(region)
        return [[int(xs.min()), int(ys.min())], [int(xs.max()), int(ys.min())], [int(xs.max()), int(ys.max())], [int(xs.min()), int(ys.max())]]


def strata_of(cname, ri, stats):
    cfgp = os.path.join(os.path.dirname(HERE), "config", "valset.json")
    cam = ri.get("camera", {}); wname = (ri.get("weather") or {}).get("name")
    N = int(ri["build"]["n_drones"]); pat = ri.get("pattern")
    dens = "low" if N <= 10000 else "medium" if N <= 60000 else "high" if N <= 200000 else "very_high"
    fast = pat in ("flyby", "approach", "enter", "converge")
    tree = cam.get("kind") in ("in_forest", "under_canopy", "inside_edge", "edge_along") or cam.get("family") in ("tree_line", "between_trees", "under_trees", "in_trees")
    ev = stats.get("events", {})
    return dict(clip=cname, sky=wname, camera=cam.get("name"), camera_kind=cam.get("kind"), pattern=pat,
                n_drones=N, density=dens, motion="fast" if fast else "slow", tree_line_camera=bool(tree),
                starts_out_of_view=pat in ("enter", "converge", "flyby"),
                gt_events={k: ev.get(k, 0) for k in ("split", "peel", "merge", "absorb", "birth")},
                event_frequency=("none" if not any(ev.get(k, 0) for k in ("split", "peel", "merge")) else
                                 "few" if sum(ev.get(k, 0) for k in ("split", "peel", "merge")) <= 2 else "many"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--out", default=None); ap.add_argument("--density-sigma", type=float, default=2.0)
    a = ap.parse_args(); clip = a.clip; out = a.out or os.path.join(clip, "gt_eval")
    for d in ("occupancy", "density"): os.makedirs(os.path.join(out, d), exist_ok=True)
    ri = json.load(open(os.path.join(clip, "render_info.json"))); N = int(ri["build"]["n_drones"])
    gtv2 = os.path.join(clip, "gt_v2")
    frames = sorted(int(f[:6]) for f in os.listdir(os.path.join(clip, "frames")) if f.endswith(".json"))
    per_frame_clusters = {}
    for line in open(os.path.join(gtv2, "clusters.jsonl")):
        r = json.loads(line); per_frame_clusters[int(r["frame"])] = r
    lin = json.load(open(os.path.join(gtv2, "lineage.json"))); stats = json.load(open(os.path.join(gtv2, "stats.json")))
    summary = []; spec_lines = []
    cname = os.path.basename(os.path.abspath(clip))
    for f in frames:
        m = read_mask(clip, f).astype(np.int64); m[m > N] = 0; H, W = m.shape
        occ = (m > 0).astype(np.uint8); np.savez_compressed(os.path.join(out, "occupancy", f"{f:06d}.npz"), occ=occ)
        dr = np.load(os.path.join(clip, "drones", f"{f:06d}.npz")); uv = dr["center_px"]; inimg = dr["in_image"].astype(bool) & (dr["depth_m"] > 0)
        cnt = np.zeros((H, W), np.int32)
        if inimg.any():
            xi = np.clip(np.floor(uv[inimg, 0]).astype(np.int64), 0, W - 1); yi = np.clip(np.floor(uv[inimg, 1]).astype(np.int64), 0, H - 1)
            np.add.at(cnt, (yi, xi), 1)
        dens = ndi.gaussian_filter(cnt.astype(np.float32), a.density_sigma) if cnt.any() else cnt.astype(np.float32)
        np.savez_compressed(os.path.join(out, "density", f"{f:06d}.npz"), density=dens.astype(np.float32), count=np.minimum(cnt, 65535).astype(np.uint16),
                            n_points=np.int64(inimg.sum()), sigma_px=np.float32(a.density_sigma))
        # spec cluster records
        recs = []; dg = np.load(os.path.join(gtv2, "drones_gt", f"{f:06d}.npz")); cid_of = dg["cluster_id"]
        r = per_frame_clusters.get(f, dict(clusters=[]))
        for c in r["clusters"]:
            mem = np.asarray(c["members"], np.int64)
            sel = np.isin(m, mem)
            region = ndi.distance_transform_edt(~sel) <= LINK_PX if sel.any() else sel
            if sel.any():
                lab_pts = inimg & np.isin(cid_of, [c["cluster_id"]])
                if lab_pts.any():
                    w = np.ones(int(lab_pts.sum())); cx = float(uv[lab_pts, 0].mean()); cy = float(uv[lab_pts, 1].mean())
                else:
                    ys, xs = np.nonzero(sel); cx = float(xs.mean()) + 0.5; cy = float(ys.mean()) + 0.5
            else:
                cx = cy = None
            recs.append(dict(timestamp=f, cluster_id=int(c["cluster_id"]), polygon=outer_polygon(region) if sel.any() else c.get("hull_px", []),
                             centroid=[round(cx, 2), round(cy, 2)] if cx is not None else None, area_px=int(region.sum()), est_count=int(len(mem)),
                             n_visible=int(c["n_visible"]), scored=bool(c["scored"]), state="confirmed" if c["scored"] else "tentative"))
        spec_lines.append(dict(frame=f, clusters=recs))
        summary.append(dict(frame=f, occupancy_px=int(occ.sum()), drones_in_image=int(inimg.sum()), drones_with_mask_px=int(len(np.unique(m)) - (1 if (m == 0).any() else 0)),
                            clusters=len(recs)))
    with open(os.path.join(out, "clusters_spec.jsonl"), "w") as fh:
        for p in spec_lines: fh.write(json.dumps(p, separators=(",", ":")) + "\n")
    # ---- lineage in the spec convention (section 5): a split ends the parent id and every child gets a new id; a merge ends all
    # parents and the child gets a new id; ids are never reused. gt_v2 keeps the largest part's id, so ids are renamed segment by segment.
    last = frames[-1]; ev2 = sorted(lin["events"], key=lambda x: x["frame"]); life = {c["cluster_id"]: c for c in lin["clusters"]}
    cur = {}; nxt = [1]; spec_ev = []; node_life = {}
    def new_id(frame):
        k = nxt[0]; nxt[0] += 1; node_life[k] = dict(cluster_id=k, start_frame=frame, end_frame=None); return k
    def close(sid, frame):
        if sid in node_life and node_life[sid]["end_frame"] is None: node_life[sid]["end_frame"] = frame
    ended = set()
    for e in ev2:
        f = e["frame"]
        if e["event"] == "birth":
            sid = new_id(f); cur[e["cluster_id"]] = sid
            spec_ev.append(dict(event="birth", frame=f, cluster_id=sid, reason=e.get("reason"), gt_v2_cluster_id=e["cluster_id"]))
        elif e["event"] in ("split", "peel"):
            p = e["parent"]; psid = cur.get(p, p); close(psid, f - 1); ended.add(p)
            kids = []; 
            for k in e["children"]:
                sid = new_id(f); cur[k] = sid; kids.append(sid)
            spec_ev.append(dict(event="split", subtype=e["event"], frame=f, parent=psid, children=kids, gt_v2_parent=p, gt_v2_children=e["children"]))
        elif e["event"] in ("merge", "absorb"):
            ps = [cur.get(q, q) for q in e["parents"]]
            for q, sid in zip(e["parents"], ps): close(sid, f - 1); ended.add(q)
            sid = new_id(f); cur[e["child"]] = sid
            spec_ev.append(dict(event="merge", subtype=e["event"], frame=f, parents=ps, child=sid, gt_v2_parents=e["parents"], gt_v2_child=e["child"]))
    deaths = 0
    for cid, c in life.items():
        sid = cur.get(cid)
        if sid is None: continue
        if c["end_frame"] < last and cid not in ended:
            close(sid, c["end_frame"]); deaths += 1
            spec_ev.append(dict(event="death", frame=int(c["end_frame"]) + 1, cluster_id=sid, last_seen=int(c["end_frame"]), gt_v2_cluster_id=cid))
        elif node_life[sid]["end_frame"] is None:
            node_life[sid]["end_frame"] = int(c["end_frame"])
    jdump(dict(convention="spec section 5: a split ends the parent id and every child gets a new id; a merge ends all parent ids and the child gets a new id; "
                          "ids are never reused. gt_v2 (largest part keeps the parent id) is the other convention of the spec's flag.",
               events=sorted(spec_ev, key=lambda x: (x["frame"], x["event"])), clusters=sorted(node_life.values(), key=lambda x: x["cluster_id"]),
               n_ids=nxt[0] - 1, deaths=deaths, gt_v2_events=ev2), os.path.join(out, "lineage_spec.json"))
    jdump(strata_of(cname, ri, stats), os.path.join(out, "strata.json"))
    jdump(dict(clip=cname, frames=summary), os.path.join(out, "summary.json"))
    print("EVAL_GT", cname, "frames", len(frames), "deaths", deaths, "spec events", len(spec_ev))


if __name__ == "__main__":
    main()
