"""Image-space ground truth v2 for validation-set clips: same rules as swarm_detection/gt_v2/build_gt_v2.py and GT_SPEC.md
(>= 4 visible px = visible, 1-3 px = ignore, 0 px = occluded_scene / occluded_drone / unresolved / out_of_frame / behind_camera;
clusters = drone pixels dilated by 10 px, 8-connected, 5-frame majority co-membership; persistent cluster ids with
split / peel / merge / absorb / birth events; scripted events vs image-space timing), with two changes for this set:
  1. resolution-aware: width / height come from the masks (the old builder is hard-coded to 1280 x 720);
  2. scales to 60k-200k drones (uint32 masks/<frame>.npz): no N x N co-membership matrix (drones with identical label tuples over the window are grouped first,
     then only groups that share a label in some window frame are compared), per-drone records are arrays (drones_gt/<fo>.npz)
     instead of one JSON line per drone.
Occlusion states use the renderer's depth at the projected centre (drones/<fo>.npz occl: 1 = scene in front, 2 = another drone in front).
usage: python build_gt_v2_valset.py <clip_dir> [--out <clip>/gt_v2]
out: clusters.jsonl (per frame: clusters with members, centroid, area, hull; ignore regions), drones_gt/<fo>.npz, lineage.json, stats.json"""
import os, sys, json, argparse
from collections import Counter, defaultdict
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idmap as IDM
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
try:
    from scipy.spatial import ConvexHull
except Exception:
    ConvexHull = None

RULES = dict(occlusion_event_frac=0.10, visible_min_px=4, link_radius_px=10, link_gap_px=20, temporal_window=5, scored_min_members=3, contrib_min=3,
             event_hold=5, event_support=0.6)
STATES = ["visible", "ignore", "occluded_scene", "occluded_drone", "unresolved", "out_of_frame", "behind_camera"]
S = {k: i for i, k in enumerate(STATES)}


def jdump(o, p): json.dump(o, open(p, "w"), separators=(",", ":"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))


def hull_of(xs, ys):
    pts = np.concatenate([np.c_[xs, ys], np.c_[xs + 1, ys], np.c_[xs + 1, ys + 1], np.c_[xs, ys + 1]]).astype(np.float64)
    if ConvexHull is None or len(np.unique(pts, axis=0)) < 3: return pts[:4].tolist()
    try: h = ConvexHull(pts); return pts[h.vertices].round(1).tolist()
    except Exception: return pts[:4].tolist()


def per_frame(clip, fo, N):
    m = IDM.read(clip, fo).astype(np.int64)
    m[m > N] = 0; H, W = m.shape; dr = np.load(os.path.join(clip, "drones", f"{fo:06d}.npz"))
    ys, xs = np.nonzero(m); v = m[ys, xs]; o = np.argsort(v, kind="stable"); ys, xs, v = ys[o], xs[o], v[o]
    ids, start, cnt = np.unique(v, return_index=True, return_counts=True)
    vis_px = np.zeros(N + 1, np.int64); vis_px[ids] = cnt
    bbox = -np.ones((N + 1, 4), np.int32); cen = np.full((N + 1, 2), np.nan, np.float32)
    if len(ids):
        bbox[ids, 0] = np.minimum.reduceat(xs, start); bbox[ids, 1] = np.minimum.reduceat(ys, start)
        bbox[ids, 2] = np.maximum.reduceat(xs, start); bbox[ids, 3] = np.maximum.reduceat(ys, start)
        cen[ids, 0] = np.add.reduceat(xs, start) / cnt; cen[ids, 1] = np.add.reduceat(ys, start) / cnt
    dil = ndi.distance_transform_edt(m == 0) <= RULES["link_radius_px"]
    lab, _ = ndi.label(dil, structure=np.ones((3, 3), int))
    raw = np.zeros(N + 1, np.int64)
    if len(ids): raw[ids] = lab[ys[start], xs[start]]
    z = dr["depth_m"]; inimg = dr["in_image"]; occl = dr["occl"]
    st = np.full(N + 1, S["unresolved"], np.int8); st[0] = -1
    n = vis_px[1:]
    s_ = np.where(n >= RULES["visible_min_px"], S["visible"], np.where(n >= 1, S["ignore"],
         np.where(z <= 0, S["behind_camera"], np.where(~inimg, S["out_of_frame"], np.where(occl == 1, S["occluded_scene"], np.where(occl == 2, S["occluded_drone"], S["unresolved"]))))))
    st[1:] = s_
    trunc = np.zeros(N + 1, bool)
    if len(ids): trunc[ids] = (bbox[ids, 0] == 0) | (bbox[ids, 1] == 0) | (bbox[ids, 2] == W - 1) | (bbox[ids, 3] == H - 1) | ~inimg[ids - 1]
    pix = (xs, ys, ids, start, cnt)
    return dict(state=st, vis_px=vis_px, bbox=bbox, c=cen, raw=raw, trunc=trunc, proj=dr["center_px"], depth=z, W=W, H=H), pix


def smooth_components(raws, f, frames, win):
    """majority co-membership over frames f-win//2 .. f+win//2 for drones with >= 1 px at f; returns list of member id arrays."""
    vis = np.nonzero(raws[f] > 0)[0]
    if not len(vis): return []
    cols = [g for g in frames if abs(g - f) <= win // 2]
    Lw = np.stack([np.where(raws[g][vis] > 0, raws[g][vis], -1) for g in cols], 1)   # (n_vis, w); -1 = not visible
    uq, inv = np.unique(Lw, axis=0, return_inverse=True); inv = inv.ravel(); C = len(uq)
    rows, colsx = [], []
    for j in range(uq.shape[1]):              # candidate class pairs: classes that share a label in some window frame
        lab = uq[:, j]; ok = lab >= 0
        if not ok.any(): continue
        order = np.argsort(lab[ok], kind="stable"); cls = np.nonzero(ok)[0][order]; lv = lab[ok][order]
        bounds = np.r_[0, np.nonzero(np.diff(lv))[0] + 1, len(lv)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2: continue
            grp = cls[a:b]; ii, jj = np.triu_indices(len(grp), 1); rows.append(grp[ii]); colsx.append(grp[jj])
    if rows:
        r = np.concatenate(rows); c = np.concatenate(colsx); key = np.unique(r.astype(np.int64) * C + c); r, c = key // C, key % C
        A, B = uq[r], uq[c]; both = ((A >= 0) & (B >= 0)).sum(1); same = ((A == B) & (A >= 0)).sum(1); keep = 2 * same > both
        g = coo_matrix((np.ones(int(keep.sum())), (r[keep], c[keep])), shape=(C, C))
        _, comp = connected_components(g, directed=False)
    else:
        comp = np.arange(C)
    lab_d = comp[inv]; groups = defaultdict(list)
    for i, cc in zip(vis, lab_d): groups[int(cc)].append(int(i))
    return sorted(groups.values(), key=lambda g: -len(g))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); clip = a.clip; out = a.out or os.path.join(clip, "gt_v2"); os.makedirs(os.path.join(out, "drones_gt"), exist_ok=True)
    ri = json.load(open(os.path.join(clip, "render_info.json"))); N = int(ri["build"]["n_drones"]); stc = np.load(os.path.join(clip, "drones_static.npz"))
    frames = sorted(int(f[:6]) for f in os.listdir(os.path.join(clip, "frames")) if f.endswith(".json"))
    Ds, pixs = {}, {}
    for f in frames: Ds[f], pixs[f] = per_frame(clip, f, N)
    W, H = Ds[frames[0]]["W"], Ds[frames[0]]["H"]
    raws = {f: Ds[f]["raw"] for f in frames}
    next_id = [1]; last_cid = {}; last_seen = {}; prev_f = None; size_of = {}; redirect = {}
    def resolve(p):
        while p in redirect: p = redirect[p]
        return p
    def new_id(): k = next_id[0]; next_id[0] += 1; return k
    events = []; life = {}; out_clusters = []; first = True; cl_of = {}
    for f in frames:
        groups = smooth_components(raws, f, frames, RULES["temporal_window"]); cand = []
        for g in groups:
            fresh = [i for i in g if prev_f is not None and last_seen.get(i) == prev_f]
            src = fresh if fresh else [i for i in g if i in last_cid]
            votes = Counter(resolve(last_cid[i]) for i in src)
            par = [p for p, v in votes.items() if v >= RULES["contrib_min"] or v >= 0.5 * len(src)]
            cand.append(dict(members=g, votes=votes, parents=par))
        ids = [None] * len(cand); want = {}
        for k, c in enumerate(cand):
            sp = [p for p in c["parents"] if size_of.get(p, 0) >= RULES["scored_min_members"]]
            if len(sp) >= 2 and len(c["members"]) >= RULES["scored_min_members"]: ids[k] = ("merge", sorted(sp))
            elif c["parents"]:
                main_ = max(c["parents"], key=lambda p: (size_of.get(p, 0) >= RULES["scored_min_members"], c["votes"][p])); want.setdefault(main_, []).append(k)
            else: ids[k] = ("birth", None)
        for p, ks in want.items():
            ks.sort(key=lambda k: -cand[k]["votes"][p]); ids[ks[0]] = ("keep", p)
            for k in ks[1:]: ids[k] = ("split", p)
        frame_cl = []; split_children = defaultdict(list)
        for k, c in enumerate(cand):
            kind, p = ids[k]; cid = p if kind == "keep" else new_id(); n = len(c["members"]); scored = n >= RULES["scored_min_members"]
            if kind == "merge":
                events.append(dict(event="merge" if scored else "absorb", frame=f, parents=p, child=cid))
                for q in p: redirect[q] = cid
            elif kind == "split": split_children[p].append(cid)
            elif kind == "birth": events.append(dict(event="birth", frame=f, cluster_id=cid, reason="sequence_start" if first else "appear", n=n))
            if kind == "keep":
                for q in c["parents"]:
                    if q != p: events.append(dict(event="absorb", frame=f, parents=sorted([p, q]), child=cid)); redirect[q] = cid
            c["cid"] = cid; c["kind"] = kind; frame_cl.append(c)
        for p, ch in split_children.items():
            keep = p if any(c["kind"] == "keep" and c["cid"] == p for c in frame_cl) else None
            kids = ([keep] if keep else []) + ch; nmem = {c["cid"]: len(c["members"]) for c in frame_cl}
            big = [x for x in kids if nmem[x] >= RULES["scored_min_members"]]
            events.append(dict(event="split" if len(big) >= 2 else "peel", frame=f, parent=p, children=sorted(kids), kept_id=keep, child_sizes={str(x): nmem[x] for x in kids}))
        D = Ds[f]; xs, ys, pid, pst, pcn = pixs[f]; idx_of = {int(i): k for k, i in enumerate(pid)}; rec = []
        cid_arr = -np.ones(N + 1, np.int32)
        for c in frame_cl:
            g = c["members"]; sl = [slice(pst[idx_of[i]], pst[idx_of[i]] + pcn[idx_of[i]]) for i in g]
            gx = np.concatenate([xs[s] for s in sl]); gy = np.concatenate([ys[s] for s in sl]); ga = np.asarray(g)
            nv = int((D["state"][ga] == S["visible"]).sum())
            rec.append(dict(cluster_id=c["cid"], n_members=len(g), n_visible=nv, n_ignore=len(g) - nv, scored=len(g) >= RULES["scored_min_members"], members=g,
                            centroid_px=[float(gx.mean()) + 0.5, float(gy.mean()) + 0.5], area_px=int(len(gx)), bbox_px=[int(gx.min()), int(gy.min()), int(gx.max()), int(gy.max())],
                            hull_px=hull_of(gx, gy)))
            cid_arr[ga] = c["cid"]
            for i in g: last_cid[i] = c["cid"]; last_seen[i] = f
            size_of[c["cid"]] = len(g)
            L = life.setdefault(c["cid"], dict(cluster_id=c["cid"], start_frame=f, max_members=0)); L["end_frame"] = f; L["max_members"] = max(L["max_members"], len(g))
            L["scored_ever"] = L.get("scored_ever", False) or len(g) >= 3
        cl_of[f] = cid_arr
        ign = [c["hull_px"] for c in rec if not c["scored"]]
        un = np.nonzero(D["state"][1:] == S["unresolved"])[0]
        if len(un):
            Pp = D["proj"][un]; Pp = Pp[(Pp[:, 0] >= 0) & (Pp[:, 0] < W) & (Pp[:, 1] >= 0) & (Pp[:, 1] < H)]
            if len(Pp):
                mm = np.zeros((H, W), bool); mm[Pp[:, 1].astype(int), Pp[:, 0].astype(int)] = True
                mm = ndi.distance_transform_edt(~mm) <= RULES["link_radius_px"]; lb, nl = ndi.label(mm, structure=np.ones((3, 3), int))
                for sl in ndi.find_objects(lb):
                    yy, xx = np.nonzero(lb[sl] > 0); ign.append(hull_of(xx + sl[1].start, yy + sl[0].start))
        out_clusters.append(dict(frame=f, clusters=rec, ignore_regions=ign))
        np.savez_compressed(os.path.join(out, "drones_gt", f"{f:06d}.npz"), state=D["state"][1:], vis_px=D["vis_px"][1:].astype(np.int32), bbox=D["bbox"][1:], centroid_px=D["c"][1:],
                            truncated=D["trunc"][1:], cluster_id=cid_arr[1:], state_names=np.array(STATES))
        first = False; prev_f = f
    with open(os.path.join(out, "clusters.jsonl"), "w") as fh:
        for p in out_clusters: fh.write(json.dumps(p, separators=(",", ":")) + "\n")
    occ_frac = {}
    for f in frames:
        stt = Ds[f]["state"][1:]; n_in = int(((stt != S["out_of_frame"]) & (stt != S["behind_camera"])).sum())
        occ_frac[f] = int((stt == S["occluded_scene"]).sum()) / max(n_in, 1)
    for x in events: x["occluded_scene_frac"] = round(occ_frac[x["frame"]], 3); x["occlusion_driven"] = occ_frac[x["frame"]] > RULES["occlusion_event_frac"]
    # scripted (3D) events vs image-space timing
    def maj(a): v, c = np.unique(a, return_counts=True); return int(v[np.argmax(c)])
    scripted = []
    for e in ri.get("events", []):
        if e["type"] not in ("split", "merge") or not e.get("members_key_b"): continue
        A = stc[e["members_key_a"]]; B = stc[e["members_key_b"]]; fs = e["start_frame"]; ok = {}
        for f in frames:
            ca = cl_of[f][A]; cb = cl_of[f][B]; ca = ca[ca > 0]; cb = cb[cb > 0]
            ok[f] = None if (not len(ca) or not len(cb)) else (maj(ca) != maj(cb))      # True: A and B are in different clusters in this frame
        # split: A and B in one cluster, then in different clusters for event_hold frames; merge: the other way round (same rule, mirrored)
        want = e["type"] == "split"; hold = RULES["event_hold"]; fi = None; seen_before = False
        for k, f in enumerate(frames):
            if f < fs - 15: continue
            if ok.get(f) is (not want): seen_before = True; continue
            win = [ok.get(g) for g in frames[k:k + hold]]
            if seen_before and len(win) == hold and all(w is want for w in win): fi = f; break
        support = None; weak = True
        if fi is not None:
            ca = cl_of[fi][A]; cb = cl_of[fi][B]; ca = ca[ca > 0]; cb = cb[cb > 0]; ma, mb = maj(ca), maj(cb)
            support = dict(n_a=int(len(A)), n_a_seen=int(len(ca)), a_in_main=round(float((ca == ma).mean()), 3), n_b=int(len(B)), n_b_seen=int(len(cb)), b_in_main=round(float((cb == mb).mean()), 3), cluster_a=ma, cluster_b=mb)
            weak = len(ca) < min(3, len(A)) or len(cb) < min(3, len(B)) or support["a_in_main"] < RULES["event_support"] or support["b_in_main"] < RULES["event_support"]
        kinds = ("split", "peel") if e["type"] == "split" else ("merge", "absorb")
        cands = [x for x in events if x["event"] in kinds and fi is not None and abs(x["frame"] - fi) <= 3]
        scripted.append(dict(type=e["type"], subtype=e.get("subtype"), scripted_frame=fs, size=int(len(A)), image_frame=fi, delta_frames=None if fi is None else fi - fs, support=support,
                             status=("resolved_weak" if weak else "resolved") if fi is not None else ("not_visible" if all(v is None for v in ok.values()) else "not_resolved_in_image"),
                             lineage_event=min(cands, key=lambda x: abs(x["frame"] - fi)) if cands else None))
    jdump(dict(version="gt_v2_valset", rules=RULES, resolution=[W, H], events=events, clusters=sorted(life.values(), key=lambda x: x["cluster_id"]), scripted_vs_image=scripted),
          os.path.join(out, "lineage.json"))
    stc_ = Counter()
    for f in frames:
        u, c = np.unique(Ds[f]["state"][1:], return_counts=True)
        for a_, b_ in zip(u, c): stc_[STATES[int(a_)]] += int(b_)
    ev_main = [x for x in events if x["event"] in ("split", "merge") and not x["occlusion_driven"]]
    stats = dict(clip=os.path.basename(os.path.normpath(clip)), resolution=[W, H], n_drones=N, frames=len(frames), drone_frames=dict(stc_),
                 events={k: sum(x["event"] == k for x in events) for k in ("split", "peel", "merge", "absorb", "birth")},
                 main_events=[(x["event"], x["frame"]) for x in ev_main][:200], scripted_vs_image=[(s["type"], s["subtype"], s["scripted_frame"], s["image_frame"], s["status"]) for s in scripted],
                 n_cluster_ids=next_id[0] - 1, clusters_per_frame={str(c["frame"]): len(c["clusters"]) for c in out_clusters})
    jdump(stats, os.path.join(out, "stats.json")); print(json.dumps({k: stats[k] for k in ("clip", "resolution", "frames", "drone_frames", "events", "n_cluster_ids")}))


if __name__ == "__main__":
    main()
