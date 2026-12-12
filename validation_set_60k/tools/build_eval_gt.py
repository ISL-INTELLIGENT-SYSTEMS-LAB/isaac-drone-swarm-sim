"""Evaluation ground truth for the spec's metric suite (spec section 6b), derived from a rendered clip (or a synthetic test clip)
without re-rendering. Run after build_gt_v2_valset.py (finalize does both).
usage: python build_eval_gt.py <clip_dir> [--out <clip>/gt_eval] [--density-sigma 2.0] [--band-px 24] [--tree-height-m 2.5]
out (gt_eval/):
  occupancy/<fo>.npz    "occ" uint8 (H, W): 1 where a drone has a mask pixel (occupancy IoU / Dice, swarm mask)
  density/<fo>.npz      "density" float32 (H, W): every in-image drone centre (drones/<fo>.npz center_px, also drones with 0 mask px: sub-pixel,
                        merged or occluded) splatted and Gaussian-smoothed (sigma px); sums to n_points. "count" uint16 = drones per pixel
                        before smoothing. (density maps, count MAE / RMSE)
  cluster_ids/<fo>.npz  "gt_v2" int32 (H, W) and "spec" int32 (H, W): instance map of the clusters (every pixel within the GT link radius of a
                        drone pixel, labelled with the cluster of the nearest drone pixel; 0 elsewhere). gt_v2 = ids of gt_v2/ (largest part
                        keeps the parent id), spec = ids of the spec convention (lineage_spec.json). (mask IoU, HOTA / IDF1 with mask IoU)
  clusters_spec.jsonl   per frame, spec section 2 records of the scored clusters: timestamp, cluster_id (spec convention), gt_v2_cluster_id,
                        polygon (outer contour of the cluster's region, ~2 px simplification), centroid (mean of the cluster's drone centres),
                        area_px, est_count, n_visible, state (confirmed); unscored groups (< 3 drones) are listed under "stragglers"
  lineage_spec.json     spec lineage DAG: birth / death / split / merge (/ absorb) events in the spec ID policy (a split ends the parent id and
                        every child gets a new id; a merge ends all parents and the child gets a new id; ids never reused; peel-offs of fewer
                        than 3 drones do not end the parent) + id_map_by_frame {frame: {gt_v2 id: spec id}} + the gt_v2 events
  event_latency.json    scripted split AND merge events vs the image (from gt_v2/lineage.json scripted_vs_image): scripted frame, image frame,
                        latency in frames, status; summary of event recall at tolerances k = 0, 2, 5, 10 frames
  terrain_sky/<fo>.npz  "cls" uint8 (H, W): 0 sky, 1 ground, 2 trees / vegetation; "band" uint8: tree-line band = pixels within band_px of the
                        sky / terrain boundary; "empty_sky" uint8: sky pixels outside the band. (clutter: false clusters per minute in the
                        tree-line band and in empty sky; terrain / sky mask as an optional method input)
  strata.json           per-clip strata for per-stratum reporting (spec 6a)
  summary.json          per-frame totals, clip duration in seconds
Sky = no depth hit (inf) in depth/<fo>.npz; ground vs trees = height of the back-projected point (camera K, R, t of frames/<fo>.json) above
2.5 m. Pixels of drones and distractors (no terrain depth behind them) take the class of the nearest non-object pixel."""
import os, sys, json, argparse
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import idmap as IDM

LINK_PX = 10


def read_mask(clip, f, kind="masks"):
    p = IDM.mask_path(clip, f, kind)
    if os.path.exists(p): return IDM.read(clip, f, kind)
    from PIL import Image   # older synthetic test clips stored 16-bit PNG masks
    q = os.path.join(clip, kind, f"{f:06d}.png")
    return np.asarray(Image.open(q)) if os.path.exists(q) else None


def jdump(o, p): json.dump(o, open(p, "w"), separators=(",", ":"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))


def simplify(pts, tol=2.0):
    import cv2
    a = cv2.approxPolyDP(np.asarray(pts, np.float32).reshape(-1, 1, 2), tol, True).reshape(-1, 2)
    return np.round(a, 1).tolist()


def outer_polygon(region):
    import cv2
    cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return []
    return simplify(max(cs, key=cv2.contourArea).reshape(-1, 2) + 0.5)


def terrain_sky(clip, f, objmask, band_px, tree_h, W, H):
    """(cls, band, empty_sky) for one frame, or None when the clip has no depth."""
    dp = os.path.join(clip, "depth", f"{f:06d}.npz")
    if not os.path.exists(dp): return None
    d = np.load(dp)["depth"].astype(np.float64); fj = json.load(open(os.path.join(clip, "frames", f"{f:06d}.json")))["camera"]
    K = np.asarray(fj["K"], float); R = np.asarray(fj["R"], float); t = np.asarray(fj["t"], float)
    sky = ~np.isfinite(d) | (d >= 1e5)
    vv, uu = np.mgrid[0:H, 0:W]
    dz = np.where(sky, 1.0, d)
    q = np.stack([(uu - K[0, 2]) * dz / K[0, 0], (vv - K[1, 2]) * dz / K[1, 1], dz], -1)
    Pz = ((q - t) @ R)[..., 2]                                  # world z of the surface point (R maps world -> camera, so R^T applied as (q - t) @ R)
    cls = np.where(sky, 0, np.where(Pz > tree_h, 2, 1)).astype(np.uint8)
    if objmask is not None and objmask.any() and (~objmask).any():   # drones / distractors hide the terrain: take the nearest non-object pixel's class
        _, idx = ndi.distance_transform_edt(objmask, return_indices=True)
        cls = cls[idx[0], idx[1]]
    skyb = cls == 0
    edge = skyb ^ ndi.binary_erosion(skyb, border_value=1)       # sky pixels touching terrain (image border does not count)
    edge |= ndi.binary_dilation(skyb, structure=np.ones((3, 3))) & ~skyb
    band = (ndi.distance_transform_edt(~edge) <= band_px) if edge.any() else np.zeros((H, W), bool)
    return cls, band.astype(np.uint8), (skyb & ~band).astype(np.uint8)


def spec_ids(frames, lin, per_frame_ids):
    """spec ID policy from the gt_v2 events. Returns (spec events, id_map_by_frame, node lifetimes, deaths)."""
    ev2 = sorted(lin["events"], key=lambda x: x["frame"]); life = {c["cluster_id"]: c for c in lin["clusters"]}
    cur = {}; nxt = [1]; spec_ev = []; node_life = {}; last = frames[-1]; ended = set(); by_frame = {}
    def new_id(frame):
        k = nxt[0]; nxt[0] += 1; node_life[k] = dict(cluster_id=k, start_frame=frame, end_frame=None); return k
    def close(sid, frame):
        if sid in node_life and node_life[sid]["end_frame"] is None: node_life[sid]["end_frame"] = frame
    i = 0
    for f in frames:
        while i < len(ev2) and ev2[i]["frame"] <= f:
            e = ev2[i]; i += 1; fe = e["frame"]
            if e["event"] == "birth":
                sid = new_id(fe); cur[e["cluster_id"]] = sid
                spec_ev.append(dict(event="birth", frame=fe, cluster_id=sid, reason=e.get("reason"), gt_v2_cluster_id=e["cluster_id"]))
            elif e["event"] == "split":
                p = e["parent"]; psid = cur.get(p); close(psid, fe - 1); ended.add(p); kids = []
                for k in e["children"]:
                    sid = new_id(fe); cur[k] = sid; kids.append(sid)
                spec_ev.append(dict(event="split", frame=fe, parent=psid, children=kids, gt_v2_parent=p, gt_v2_children=e["children"]))
            elif e["event"] == "peel":     # fewer than 3 drones leave: stragglers (spec: below N_min), the parent continues
                p = e["parent"]; kept = e.get("kept_id")
                if kept is None:
                    psid = cur.get(p); close(psid, fe - 1); ended.add(p); kids = []
                    for k in e["children"]:
                        sid = new_id(fe); cur[k] = sid; kids.append(sid)
                    spec_ev.append(dict(event="split", subtype="peel_renamed", frame=fe, parent=psid, children=kids, gt_v2_parent=p, gt_v2_children=e["children"]))
                else:
                    for k in e["children"]:
                        if k == kept: continue
                        sid = new_id(fe); cur[k] = sid
                        spec_ev.append(dict(event="birth", frame=fe, cluster_id=sid, reason="peel_straggler", parent=cur.get(kept), gt_v2_cluster_id=k))
            elif e["event"] in ("merge", "absorb"):
                ps = [q for q in e["parents"]]
                if e["event"] == "absorb" and e["child"] in ps:       # a straggler group is absorbed, the kept cluster continues
                    for q in ps:
                        if q != e["child"]:
                            close(cur.get(q), fe - 1); ended.add(q)
                            spec_ev.append(dict(event="absorb", frame=fe, cluster_id=cur.get(q), into=cur.get(e["child"]), gt_v2_cluster_id=q))
                else:
                    psids = [cur.get(q) for q in ps]
                    for q, sid in zip(ps, psids): close(sid, fe - 1); ended.add(q)
                    sid = new_id(fe); cur[e["child"]] = sid
                    spec_ev.append(dict(event="merge" if e["event"] == "merge" else "absorb_merge", frame=fe, parents=psids, child=sid, gt_v2_parents=ps, gt_v2_child=e["child"]))
        m = {}
        for g in per_frame_ids.get(f, []):
            if g not in cur:
                sid = new_id(f); cur[g] = sid; spec_ev.append(dict(event="birth", frame=f, cluster_id=sid, reason="unlisted", gt_v2_cluster_id=g))
            m[g] = cur[g]
        by_frame[f] = m
    deaths = 0
    for cid, c in life.items():
        sid = cur.get(cid)
        if sid is None: continue
        if c["end_frame"] < last and cid not in ended:
            close(sid, c["end_frame"]); deaths += 1
            spec_ev.append(dict(event="death", frame=int(c["end_frame"]) + 1, cluster_id=sid, last_seen=int(c["end_frame"]), gt_v2_cluster_id=cid))
        elif node_life[sid]["end_frame"] is None: node_life[sid]["end_frame"] = int(c["end_frame"])
    for sid, nl in node_life.items():
        if nl["end_frame"] is None: nl["end_frame"] = last
    return sorted(spec_ev, key=lambda x: x["frame"]), by_frame, sorted(node_life.values(), key=lambda x: x["cluster_id"]), deaths


def latency(lin):
    rows = []
    for s in lin.get("scripted_vs_image", []):
        rows.append(dict(type=s["type"], subtype=s.get("subtype"), scripted_frame=s["scripted_frame"], image_frame=s.get("image_frame"), latency_frames=s.get("delta_frames"),
                         status=s["status"], size=s.get("size"), lineage_event_frame=(s.get("lineage_event") or {}).get("frame")))
    summ = {}
    for typ in ("split", "merge"):
        rs = [r for r in rows if r["type"] == typ]
        summ[typ] = dict(n_scripted=len(rs), n_resolved=sum(r["latency_frames"] is not None for r in rs),
                         median_latency_frames=(float(np.median([r["latency_frames"] for r in rs if r["latency_frames"] is not None])) if any(r["latency_frames"] is not None for r in rs) else None),
                         recall_within_k={str(k): sum(r["latency_frames"] is not None and abs(r["latency_frames"]) <= k for r in rs) for k in (0, 2, 5, 10)})
    res = [abs(r["latency_frames"]) for r in rows if r["latency_frames"] is not None]
    summ["annotation_uncertainty_k_frames"] = dict(suggested=int(max([3] + [int(np.ceil(np.percentile(res, 90)))] if res else [3])), unresolved=sum(r["latency_frames"] is None for r in rows),
                                                   note="spec 6a: record a +-k frame annotation uncertainty for events; k = max(3, 90th percentile of |image - scripted frame|)")
    return dict(events=rows, summary=summ, note="latency = image frame - scripted frame; the image frame is the first frame the clusters are separated (split) or joined (merge) for event_hold frames in the rendered pixels (build_gt_v2_valset.py)")


CONDITION = {"clear_midday": "clear sky", "partly_cloudy": "broken cloud", "overcast": "overcast", "hazy_misty": "haze / low visibility", "golden_hour": "low sun (golden hour)",
             "morning": "low sun (morning)", "dusk": "dusk", "night": "night"}


def strata_of(cname, ri, stats, band_overlap=None):
    cam = ri.get("camera", {}); wname = (ri.get("weather") or {}).get("name")
    N = int(ri["build"]["n_drones"]); pat = ri.get("pattern")
    dens = "low" if N <= 10000 else "medium" if N <= 60000 else "high" if N <= 200000 else "very_high"
    fast = pat in ("flyby", "approach", "enter", "converge")
    tree = cam.get("kind") in ("in_forest", "under_canopy", "inside_edge", "edge_along") or cam.get("family") in ("tree_line", "between_trees", "under_trees", "in_trees")
    ev = stats.get("events", {})
    return dict(clip=cname, sky=wname, camera=cam.get("name"), camera_kind=cam.get("kind"), pattern=pat,
                condition=CONDITION.get(wname, wname), sun_glare=False, n_drones=N, density=dens, motion="fast" if fast else "slow", tree_line_camera=bool(tree),
                starts_out_of_view=pat in ("enter", "converge", "flyby"),
                tree_line_overlap=band_overlap,
                gt_events={k: ev.get(k, 0) for k in ("split", "peel", "merge", "absorb", "birth")},
                event_frequency=("none" if not any(ev.get(k, 0) for k in ("split", "peel", "merge")) else
                                 "few" if sum(ev.get(k, 0) for k in ("split", "peel", "merge")) <= 2 else "many"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--out", default=None); ap.add_argument("--density-sigma", type=float, default=2.0)
    ap.add_argument("--band-px", type=float, default=24.0); ap.add_argument("--tree-height-m", type=float, default=2.5)
    a = ap.parse_args(); clip = a.clip; out = a.out or os.path.join(clip, "gt_eval"); cname = os.path.basename(os.path.abspath(clip))
    for d in ("occupancy", "density", "cluster_ids", "terrain_sky"): os.makedirs(os.path.join(out, d), exist_ok=True)
    ri = json.load(open(os.path.join(clip, "render_info.json"))); N = int(ri["build"]["n_drones"]); fps = float(ri.get("fps", 10))
    gtv2 = os.path.join(clip, "gt_v2"); frames = sorted(int(f[:6]) for f in os.listdir(os.path.join(clip, "frames")) if f.endswith(".json"))
    pf = {}
    for line in open(os.path.join(gtv2, "clusters.jsonl")):
        r = json.loads(line); pf[int(r["frame"])] = r
    lin = json.load(open(os.path.join(gtv2, "lineage.json"))); stats = json.load(open(os.path.join(gtv2, "stats.json")))
    spec_ev, by_frame, nodes, deaths = spec_ids(frames, lin, {f: [c["cluster_id"] for c in pf.get(f, dict(clusters=[]))["clusters"]] for f in frames})
    jdump(dict(convention="spec section 5 default: a split ends the parent id and every child gets a new id; a merge ends all parent ids and the child gets a new id; ids never "
                          "reused; groups of fewer than 3 drones (stragglers, below N_min) do not end their parent. gt_v2 (largest part keeps the parent id) is the other convention of the spec's flag.",
               events=spec_ev, clusters=nodes, n_ids=len(nodes), deaths=deaths, id_map_by_frame={str(f): {str(k): v for k, v in m.items()} for f, m in by_frame.items()},
               gt_v2_events=lin["events"]), os.path.join(out, "lineage_spec.json"))
    jdump(latency(lin), os.path.join(out, "event_latency.json"))
    summary = []; spec_lines = []; ts_missing = False; band_frames = 0; ts_frames = 0
    for f in frames:
        m = read_mask(clip, f).astype(np.int64); m[m > N] = 0; H, W = m.shape
        np.savez_compressed(os.path.join(out, "occupancy", f"{f:06d}.npz"), occ=(m > 0).astype(np.uint8))
        dr = np.load(os.path.join(clip, "drones", f"{f:06d}.npz")); uv = dr["center_px"]; inimg = dr["in_image"].astype(bool) & (dr["depth_m"] > 0)
        cnt = np.zeros((H, W), np.int32)
        if inimg.any():
            xi = np.clip(np.floor(uv[inimg, 0]).astype(np.int64), 0, W - 1); yi = np.clip(np.floor(uv[inimg, 1]).astype(np.int64), 0, H - 1); np.add.at(cnt, (yi, xi), 1)
        dens = ndi.gaussian_filter(cnt.astype(np.float32), a.density_sigma) if cnt.any() else cnt.astype(np.float32)
        np.savez_compressed(os.path.join(out, "density", f"{f:06d}.npz"), density=dens.astype(np.float32), count=np.minimum(cnt, 65535).astype(np.uint16),
                            n_points=np.int64(inimg.sum()), sigma_px=np.float32(a.density_sigma))
        dg = np.load(os.path.join(gtv2, "drones_gt", f"{f:06d}.npz")); cid_of = dg["cluster_id"].astype(np.int64)      # row k-1 = drone k, -1 = in no cluster
        # cluster instance maps: nearest drone pixel within the link radius
        if (m > 0).any():
            dist, idx = ndi.distance_transform_edt(m == 0, return_indices=True)
            near = m[idx[0], idx[1]]; reg = dist <= LINK_PX
            g2 = np.where(reg & (near > 0), cid_of[np.clip(near - 1, 0, N - 1)], 0).astype(np.int32); g2[g2 < 0] = 0
        else:
            g2 = np.zeros((H, W), np.int32)
        mp = by_frame[f]; lut = np.zeros(int(max([g2.max(initial=0)] + list(mp.keys()) + [0])) + 1, np.int32)
        for k, v in mp.items(): lut[k] = v
        sp = lut[g2]
        np.savez_compressed(os.path.join(out, "cluster_ids", f"{f:06d}.npz"), gt_v2=g2, spec=sp)
        recs = []; strag = []
        for c in pf.get(f, dict(clusters=[]))["clusters"]:
            gid = int(c["cluster_id"]); reg_c = g2 == gid
            if not reg_c.any(): continue
            lab = inimg & (cid_of == gid)
            cx, cy = (float(uv[lab, 0].mean()), float(uv[lab, 1].mean())) if lab.any() else (float(np.nonzero(reg_c)[1].mean()) + 0.5, float(np.nonzero(reg_c)[0].mean()) + 0.5)
            rec = dict(timestamp=f, cluster_id=int(mp.get(gid, gid)), gt_v2_cluster_id=gid, polygon=outer_polygon(reg_c), centroid=[round(cx, 2), round(cy, 2)], area_px=int(reg_c.sum()),
                       est_count=int(c["n_members"]), n_visible=int(c["n_visible"]), state="confirmed")
            (recs if c["scored"] else strag).append(rec if c["scored"] else dict(gt_v2_cluster_id=gid, est_count=int(c["n_members"]), centroid=rec["centroid"]))
        spec_lines.append(dict(frame=f, time_s=round((f - 1) / fps, 3), clusters=recs, stragglers=strag))
        # terrain / sky mask
        obj = (m > 0)
        md = read_mask(clip, f, "masks_dx")
        if md is not None: obj = obj | (md > 0)
        ts = terrain_sky(clip, f, obj, a.band_px, a.tree_height_m, W, H)
        if ts is None: ts_missing = True
        else: np.savez_compressed(os.path.join(out, "terrain_sky", f"{f:06d}.npz"), cls=ts[0], band=ts[1], empty_sky=ts[2], band_px=np.float32(a.band_px), tree_height_m=np.float32(a.tree_height_m))
        in_band = 0 if ts is None else int(((m > 0) & (ts[1] > 0)).sum()); ts_frames += ts is not None; band_frames += in_band > 0
        summary.append(dict(frame=f, occupancy_px=int((m > 0).sum()), occupancy_px_in_tree_line_band=in_band, drones_in_image=int(inimg.sum()), clusters=len(recs), stragglers=len(strag),
                            sky_frac=None if ts is None else round(float((ts[0] == 0).mean()), 4), band_frac=None if ts is None else round(float(ts[1].mean()), 4)))
    with open(os.path.join(out, "clusters_spec.jsonl"), "w") as fh:
        for p in spec_lines: fh.write(json.dumps(p, separators=(",", ":")) + "\n")
    bo = None if not ts_frames else dict(frames_with_swarm_in_band=band_frames, fraction=round(band_frames / ts_frames, 3),
                                         cls="none" if band_frames == 0 else "partial" if band_frames < 0.5 * ts_frames else "frequent")
    jdump(strata_of(cname, ri, stats, bo), os.path.join(out, "strata.json"))
    jdump(dict(clip=cname, duration_s=round(len(frames) / fps, 3), fps=fps, terrain_sky="missing (no depth/)" if ts_missing else "ok", frames=summary), os.path.join(out, "summary.json"))
    print("EVAL_GT", cname, "frames", len(frames), "spec ids", len(nodes), "deaths", deaths, "spec events", len(spec_ev), "terrain_sky", "missing" if ts_missing else "ok")


if __name__ == "__main__":
    main()
