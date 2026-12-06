"""Cluster-level ground truth for swarm detectors that switch between per-drone and per-cluster output (numpy + Pillow only).

python tools/cluster_gt.py <seq_dir> [...]     (also run by postprocess.py after every sequence)

Per camera, from cam*/frames.jsonl (projected 3D drone centres, depth, tight boxes) and meta events:
  cam*/clusters_gt.jsonl      one line per frame: clusters with cluster_id, polygon_px, centroid_px, area_px, bbox_px, member_ids, count
  cam*/cluster_lineage.json   every cluster's life (start / end frame, parents, children) and the events birth / split / merge / death,
                              plus the check against the scripted split / merge frames
  cam*/gt/gt_clusters.txt     MOT-style lines frame,cluster_id,x,y,w,h,1,1,1 (box of the cluster polygon)
Both this cluster GT and the individual-drone GT (cam*/gt/gt.txt, frames.jsonl bbox_tight, masks) are always written
for every frame, regardless of cluster size. SWITCH_COUNT is reserved for the training/detection pipeline and is not used here.
Rules (all in cluster_lineage.json "rules"; see GT_FORMAT.md):
  points      every drone whose 3D centre projects inside the image (depth > 0), occluded or not
  link        drones i, j are linked when their image distance < eps_ij = max(EPS_1080 * H / 1080, fx * GAP_M / max(depth_i, depth_j))
              (40 px at 1080p, or a 10 m gap at the drones' depth, whichever is larger); raw clusters = connected components
  hysteresis  i, j are co-members at frame f when they were in the same raw cluster in more than half of the frames f-HYST..f+HYST
              in which both were in the image; clusters = connected components of that graph with >= MIN_COUNT drones and
              polygon area >= MIN_AREA_720 * (H / 720)^2 px; other drones are stragglers (no cluster)
  polygon     union of member discs (radius max(R_MIN_720 * H / 720, 0.6 * box size or projected span)) joined along the minimum
              spanning tree of the members, morphological closing, outer contour, Douglas-Peucker with DP_PX (2 px)
  tracking    frame f-1 -> f: clusters overlap when they share >= OVERLAP of the smaller member set; per connected group of the
              overlap graph: 1 -> 1 continue (same id), 1 -> k split, k -> 1 merge, k -> m regroup, 0 -> 1 birth, 1 -> 0 death.
              A split keeps the parent id on the largest child (by member count; ties: closest centroid to the parent in the
              previous frame, then lowest child index) and gives new ids to the other children; the parent's life continues.
              A merge or regroup ends the parent ids and creates new child ids. Ids are monotonic per camera, never reused."""
import os, sys, json, itertools
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

EPS_1080 = 40.0; GAP_M = 10.0; MIN_COUNT = 3; MIN_AREA_720 = 20.0; HYST = 3; R_MIN_720 = 3.0; DP_PX = 2.0; OVERLAP = 0.3; CLOSE_720 = 5
SWITCH_COUNT = 20  # reserved for the training/detection pipeline; not used by the GT export

def _cc(adj):
    """connected components of a boolean adjacency matrix -> label per node."""
    n = len(adj); lab = -np.ones(n, int); c = 0
    for s in range(n):
        if lab[s] >= 0: continue
        st = [s]; lab[s] = c
        while st:
            u = st.pop()
            for v in np.nonzero(adj[u] & (lab < 0))[0]: lab[v] = c; st.append(v)
        c += 1
    return lab

def _mst(P):
    """edges of a minimum spanning tree over points P (Prim, O(n^2))."""
    n = len(P)
    if n < 2: return []
    D = np.linalg.norm(P[:, None] - P[None], axis=2); intree = np.zeros(n, bool); intree[0] = True
    best = D[0].copy(); par = np.zeros(n, int); E = []
    for _ in range(n - 1):
        b = np.where(intree, np.inf, best); j = int(np.argmin(b)); E.append((int(par[j]), j)); intree[j] = True
        nb = D[j] < best; par[nb] = j; best = np.minimum(best, D[j])
    return E

def _trace(m):
    """outer boundary of the blob containing m's first (top-left) pixel; Moore neighbour tracing -> (n, 2) x, y pixel centres."""
    ys, xs = np.nonzero(m)
    if not len(ys): return np.zeros((0, 2))
    k = np.lexsort((xs, ys))[0]; start = (int(ys[k]), int(xs[k])); h, w = m.shape
    nb = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]   # clockwise from north
    out = [start]; cur = start; d = 6                                             # we came from the west
    for _ in range(4 * m.size):
        for i in range(8):
            dd = (d + 1 + i) % 8; y, x = cur[0] + nb[dd][0], cur[1] + nb[dd][1]
            if 0 <= y < h and 0 <= x < w and m[y, x]: break
        else: return np.array([[cur[1], cur[0]]], float)                          # single pixel
        cur = (y, x); d = (dd + 4) % 8
        if cur == start and len(out) > 2: break
        out.append(cur)
    return np.array([[p[1], p[0]] for p in out], float)

def _dp(P, eps):
    """Douglas-Peucker simplification of a closed polygon."""
    if len(P) < 4: return P
    i0 = 0; i1 = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    def rec(a):
        if len(a) < 3: return a
        s, e = a[0], a[-1]; v = e - s; L = np.linalg.norm(v)
        r_ = a - s; d = np.abs(v[0] * r_[:, 1] - v[1] * r_[:, 0]) / L if L > 1e-9 else np.linalg.norm(a - s, axis=1)
        j = int(np.argmax(d))
        if d[j] <= eps: return np.array([s, e])
        return np.vstack([rec(a[:j + 1])[:-1], rec(a[j:])])
    a = rec(P[i0:i1 + 1]); b = rec(np.vstack([P[i1:], P[:1]]))
    return np.vstack([a[:-1], b[:-1]])

def _area(P):
    if len(P) < 3: return 0.0
    x, y = P[:, 0], P[:, 1]; return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

def polygon(C, R, W, H):
    """region of a cluster: member discs (centres C, radii R) joined along the MST, closed, outer contour, Douglas-Peucker."""
    pad = int(np.ceil(R.max())) + 8; x0 = max(0, int(np.floor(C[:, 0].min())) - pad); y0 = max(0, int(np.floor(C[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(C[:, 0].max())) + pad + 1); y1 = min(H, int(np.ceil(C[:, 1].max())) + pad + 1)
    im = Image.new("L", (x1 - x0, y1 - y0), 0); dr = ImageDraw.Draw(im); Q = C - [x0, y0]
    for (a, b) in _mst(C):
        dr.line([tuple(Q[a]), tuple(Q[b])], fill=255, width=max(1, int(2 * min(R[a], R[b]))))
    for q, r in zip(Q, R): dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)
    k = 2 * int(round(CLOSE_720 * H / 720 / 2)) + 1
    im = im.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    m = np.asarray(im) > 127
    if not m.any(): return np.zeros((0, 2)), 0.0
    P = _dp(_trace(m), DP_PX) + [x0, y0]; return P, _area(P)

def frame_clusters(ds, W, H, fx):
    """raw per-frame clusters: ds = drones in the image -> label per drone (connected components of the eps graph)."""
    if not ds: return np.zeros(0, int)
    P = np.array([d["center_px"] for d in ds], float); z = np.array([d["depth_m"] for d in ds], float)
    eps = np.maximum(EPS_1080 * H / 1080.0, fx * GAP_M / np.maximum(z[:, None], z[None]))
    return _cc(np.linalg.norm(P[:, None] - P[None], axis=2) < eps)

def run_camera(frames, W, H, events, n_drones):
    F = len(frames); fx = float(frames[0]["camera"]["K"][0][0]); N = n_drones
    inimg = np.zeros((F, N + 1), bool); raw = -np.ones((F, N + 1), int); recs = []
    for f, fr in enumerate(frames):
        ds = [d for d in fr["drones"] if d["depth_m"] > 0 and -0.5 <= d["center_px"][0] < W - 0.5 and -0.5 <= d["center_px"][1] < H - 0.5]
        lab = frame_clusters(ds, W, H, fx)
        for d, l in zip(ds, lab): inimg[f, d["id"]] = True; raw[f, d["id"]] = l
        recs.append({d["id"]: d for d in ds})
    # hysteresis: co-membership majority over a centred window
    same = (raw[:, :, None] == raw[:, None, :]) & inimg[:, :, None] & inimg[:, None, :]; both = inimg[:, :, None] & inimg[:, None, :]
    cs, cb = np.cumsum(np.r_[np.zeros((1, N + 1, N + 1)), same], 0), np.cumsum(np.r_[np.zeros((1, N + 1, N + 1)), both], 0)
    out, prev, nid, life, ev = [], [], 0, {}, []
    for f in range(F):
        a, b = max(0, f - HYST), min(F, f + HYST + 1); S = cs[b] - cs[a]; B = cb[b] - cb[a]
        ids = np.nonzero(inimg[f])[0]; ids = ids[ids > 0]; clus = []
        if len(ids):
            lab = _cc((S[np.ix_(ids, ids)] > 0.5 * np.maximum(B[np.ix_(ids, ids)], 1)))
            for c in range(lab.max() + 1):
                mem = ids[lab == c]
                if len(mem) < MIN_COUNT: continue
                ds = [recs[f][int(i)] for i in mem]; C = np.array([d["center_px"] for d in ds], float)
                R = np.array([max(R_MIN_720 * H / 720, 0.6 * (max(d["bbox_tight"][2] - d["bbox_tight"][0], d["bbox_tight"][3] - d["bbox_tight"][1]) if d["bbox_tight"] else d["span_px"])) for d in ds])
                P, A = polygon(C, R, W, H)
                if A < MIN_AREA_720 * (H / 720) ** 2: continue
                clus.append(dict(members=set(int(i) for i in mem), poly=P, area=A, C=C, nvis=sum(1 for d in ds if d["bbox_tight"])))
        fo = frames[f]["frame"]
        # tracking: overlap graph prev -> cur
        np_, nc = len(prev), len(clus); G = np.zeros((np_ + nc, np_ + nc), bool)
        for i, p in enumerate(prev):
            for j, c in enumerate(clus):
                if len(p["members"] & c["members"]) >= OVERLAP * min(len(p["members"]), len(c["members"])): G[i, np_ + j] = G[np_ + j, i] = True
        lab = _cc(G | np.eye(np_ + nc, dtype=bool)) if np_ + nc else np.zeros(0, int)
        for g in (range(lab.max() + 1) if len(lab) else []):
            P_ = [i for i in range(np_) if lab[i] == g]; C_ = [j for j in range(nc) if lab[np_ + j] == g]
            pids = [prev[i]["id"] for i in P_]
            if len(P_) == 1 and len(C_) == 1: clus[C_[0]]["id"] = pids[0]; continue
            if len(P_) == 1 and len(C_) >= 2:   # split: the largest child keeps the parent id; the parent's life continues
                parent = pids[0]; pC = prev[P_[0]]["C"].mean(0)
                counts = {j: len(clus[j]["members"]) for j in C_}; mx = max(counts.values())
                tied = [j for j in C_ if counts[j] == mx]; tie_break = None
                if len(tied) == 1: keep_j = tied[0]
                else:
                    dist = {j: float(np.linalg.norm(clus[j]["C"].mean(0) - pC)) for j in tied}; md = min(dist.values())
                    closest = [j for j in tied if abs(dist[j] - md) <= 1e-9]
                    if len(closest) == 1: keep_j = closest[0]; tie_break = "closest_centroid"
                    else: keep_j = min(closest); tie_break = "lowest_index"   # still tied: lowest index in this frame's cluster list
                clus[keep_j]["id"] = parent
                for j in C_:
                    if j == keep_j: continue
                    nid += 1; clus[j]["id"] = nid
                    life[nid] = dict(cluster_id=nid, start_frame=fo, end_frame=None, parents=[parent], children=[], end_reason=None)
                new_ids = [clus[j]["id"] for j in C_ if j != keep_j]
                cids = [parent] + new_ids
                seen_ch = life[parent].get("children", []); life[parent]["children"] = list(dict.fromkeys(seen_ch + new_ids))
                ev.append(dict(event="split", frame=fo, parent=parent, children=cids, kept_id=parent, **({} if tie_break is None else {"tie_break": tie_break})))
                continue
            # merge, regroup, birth, death: new ids for every child; parent ids end (unchanged)
            for j in C_: nid += 1; clus[j]["id"] = nid; life[nid] = dict(cluster_id=nid, start_frame=fo, end_frame=None, parents=pids, children=[], end_reason=None)
            cids = [clus[j]["id"] for j in C_]
            if C_:
                for p in pids: life[p]["children"] = cids   # do not clear children on a later death (a split may already have recorded them)
            if not P_: ev.append(dict(event="birth", frame=fo, cluster_id=cids[0], reason="sequence_start" if f == 0 else "appeared"))
            elif not C_: ev.append(dict(event="death", frame=fo, cluster_id=pids[0], last_frame=frames[f - 1]["frame"]))
            elif len(C_) == 1: ev.append(dict(event="merge", frame=fo, parents=pids, child=cids[0]))
            else: ev.append(dict(event="regroup", frame=fo, parents=pids, children=cids))
            for p in pids: life[p]["end_frame"] = frames[f - 1]["frame"]; life[p]["end_reason"] = ev[-1]["event"]
        for c in clus: life[c["id"]].setdefault("max_count", 0); life[c["id"]]["max_count"] = max(life[c["id"]]["max_count"], len(c["members"]))
        out.append(dict(frame=fo, n_in_image=int(len(ids)), clusters=[dict(cluster_id=c["id"], count=len(c["members"]), n_visible=c["nvis"], member_ids=sorted(c["members"]),
                         centroid_px=np.round(c["C"].mean(0), 2).tolist(), polygon_px=np.round(c["poly"], 1).tolist(), area_px=round(c["area"], 1),
                         bbox_px=np.round([c["poly"][:, 0].min(), c["poly"][:, 1].min(), c["poly"][:, 0].max(), c["poly"][:, 1].max()], 1).tolist()) for c in sorted(clus, key=lambda c: c["id"])],
                        stragglers=sorted(int(i) for i in ids if not any(int(i) in c["members"] for c in clus))))
        prev = clus
    for c in prev: life[c["id"]]["end_frame"] = frames[-1]["frame"]; life[c["id"]]["end_reason"] = "sequence_end"
    return out, ev, life, check(out, ev, events)

def check(out, ev, events):
    """compare detected split / merge events with the scripted ones (meta events): frame lag and member agreement (Jaccard)."""
    res = []; byf = {o["frame"]: o for o in out}
    def jac(a, b): a, b = set(a), set(b); return len(a & b) / max(1, len(a | b))
    for e in events:
        if e["type"] in ("horizon_split", "split"):
            f0 = e.get("split_frame", e.get("start_frame"))
            groups = [g for g in (e.get("group_a_ids", e.get("part_a")), e.get("group_b_ids", e.get("part_b")), e.get("group_c_ids", e.get("part_c"))) if g]
            kind = ("split", "regroup")
        elif e["type"] == "merge":
            f0 = e["frame"]; groups = [g for g in (e.get("ids_a"), e.get("ids_b")) if g]; kind = ("merge", "regroup")
        else: continue
        r = dict(scripted=e["type"], scripted_frame=f0, detected_frame=None, lag_frames=None, status="not_resolved")
        cand = [x for x in ev if x["event"] in kind and x["frame"] >= f0 - 2 * HYST]
        best = None
        for x in cand:
            fr = byf[x["frame"]]["clusters"]
            if kind[0] == "split":   # best assignment of child clusters to the scripted groups (2-way or 3-way)
                sets = [c["member_ids"] for c in fr if c["cluster_id"] in x.get("children", [])]
                if len(sets) < len(groups): continue
                sc = 0.0
                # try every injection of groups onto distinct detected pieces
                for idx in itertools.permutations(range(len(sets)), len(groups)):
                    sc = max(sc, min(jac(sets[idx[i]], groups[i]) for i in range(len(groups))))
            else:                    # the merged cluster should hold all scripted groups
                ch = [c for c in fr if c["cluster_id"] == x.get("child")] or [c for c in fr if c["cluster_id"] in x.get("children", [])]
                sc = max((jac(c["member_ids"], [i for g in groups for i in g]) for c in ch), default=0.0)
            if best is None or sc > best[1] + 1e-9: best = (x, sc)
            if sc >= 0.8: break
        vis = [max((sum(1 for c in o["clusters"] for i in c["member_ids"] if i in g) for o in out if o["frame"] >= f0), default=0) for g in groups]
        if best: r.update(detected_frame=best[0]["frame"], lag_frames=best[0]["frame"] - f0, member_jaccard=round(best[1], 3), status="ok" if best[1] >= 0.8 else "partial")
        if r["status"] == "not_resolved" and (not vis or min(vis) < MIN_COUNT): r["status"] = "not_visible"
        res.append(r)
    return res

def run(sd):
    meta = json.load(open(os.path.join(sd, "meta_pending.json" if os.path.exists(os.path.join(sd, "meta_pending.json")) else "meta.json")))
    W, H, nc = meta["width"], meta["height"], meta["n_cameras"]; events = meta.get("events", []); N = int(meta.get("n_drones", 0)); summ = {}
    for i in range(nc):
        cd = os.path.join(sd, f"cam{i}"); frames = [json.loads(l) for l in open(os.path.join(cd, "frames.jsonl"))]
        n = max(N, max((d["id"] for fr in frames for d in fr["drones"]), default=0))
        out, ev, life, chk = run_camera(frames, W, H, events, n)
        with open(os.path.join(cd, "clusters_gt.jsonl"), "w") as f:
            for o in out: f.write(json.dumps(o, separators=(",", ":")) + "\n")
        json.dump(dict(rules=dict(points="3D drone centres projecting inside the image (occluded included)", eps_px=f"max({EPS_1080} * H / 1080, fx * {GAP_M} m / max depth)",
                                  hysteresis_frames=HYST, min_count=MIN_COUNT, min_area_px=round(MIN_AREA_720 * (H / 720) ** 2, 1), polygon_dp_px=DP_PX, overlap=OVERLAP,
                                  ids="monotonic per camera from 1, never reused; a split keeps the parent id on the largest child (ties: closest centroid, then lowest index) and the parent life continues; a merge or regroup ends the parents and creates new ids", frames="1-based, as frames.jsonl"),
                       events=ev, clusters=[life[k] for k in sorted(life)], scripted_check=chk), open(os.path.join(cd, "cluster_lineage.json"), "w"), indent=1)
        os.makedirs(os.path.join(cd, "gt"), exist_ok=True)
        with open(os.path.join(cd, "gt", "gt_clusters.txt"), "w") as f:
            for o in out:
                for c in o["clusters"]:
                    x1, y1, x2, y2 = c["bbox_px"]; f.write(f"{o['frame']},{c['cluster_id']},{x1},{y1},{round(x2 - x1 + 1, 1)},{round(y2 - y1 + 1, 1)},1,1,1\n")
        summ[f"cam{i}"] = dict(clusters=len(life), events={k: sum(1 for e in ev if e["event"] == k) for k in ("birth", "split", "merge", "regroup", "death")}, scripted_check=chk)
    return summ

def _inside(P, q):
    """point-in-polygon (even-odd) for points q (n, 2), polygon P (m, 2); points within 2.5 px of the outline count as inside."""
    x, y = q[:, 0:1], q[:, 1:2]; x1, y1 = P[:, 0][None], P[:, 1][None]; x2, y2 = np.roll(P[:, 0], -1)[None], np.roll(P[:, 1], -1)[None]
    c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-9, y2 - y1) + x1); ins = c.sum(1) % 2 == 1
    vx, vy = x2 - x1, y2 - y1; t = np.clip(((x - x1) * vx + (y - y1) * vy) / np.maximum(vx * vx + vy * vy, 1e-9), 0, 1)
    dist = np.hypot(x1 + t * vx - x, y1 + t * vy - y).min(1); return ins | (dist < 2.5)

def validate(sd, N):
    """consistency checks of the cluster ground truth (used by validate.py): returns counts of problems (all should be 0)."""
    bad = dict(member_ids_outside_1_N=0, drone_in_two_clusters=0, id_reused_or_not_monotonic=0, centre_outside_polygon=0, lineage_mismatch=0, missing_files=0)
    chk = []
    for cd in sorted(d for d in os.listdir(sd) if d.startswith("cam")):
        p = os.path.join(sd, cd)
        if not all(os.path.exists(os.path.join(p, f)) for f in ("clusters_gt.jsonl", "cluster_lineage.json", "gt/gt_clusters.txt")): bad["missing_files"] += 1; continue
        fr = {json.loads(l)["frame"]: json.loads(l) for l in open(os.path.join(p, "frames.jsonl"))}
        lin = json.load(open(os.path.join(p, "cluster_lineage.json"))); life = {c["cluster_id"]: c for c in lin["clusters"]}
        seen, last, mx = {}, None, 0
        for l in open(os.path.join(p, "clusters_gt.jsonl")):
            o = json.loads(l); f = o["frame"]; mem = [i for c in o["clusters"] for i in c["member_ids"]]
            bad["member_ids_outside_1_N"] += sum(1 for i in mem if not 1 <= i <= N); bad["drone_in_two_clusters"] += len(mem) - len(set(mem))
            ctr = {d["id"]: d["center_px"] for d in fr[f]["drones"]}
            for c in o["clusters"]:
                k = c["cluster_id"]
                if k not in seen:
                    if k <= mx: bad["id_reused_or_not_monotonic"] += 1
                    seen[k] = f; mx = max(mx, k)
                    if life.get(k, {}).get("start_frame") != f: bad["lineage_mismatch"] += 1
                elif last is not None and k not in last: bad["id_reused_or_not_monotonic"] += 1     # an id must be alive in one unbroken run
                if len(c["polygon_px"]) >= 3:
                    bad["centre_outside_polygon"] += int((~_inside(np.array(c["polygon_px"], float), np.array([ctr[i] for i in c["member_ids"]], float))).sum())
            last = {c["cluster_id"] for c in o["clusters"]}
        chk += [dict(camera=cd, **r) for r in lin["scripted_check"]]
    return dict(problems=bad, scripted_check=chk)

if __name__ == "__main__":
    for sd in sys.argv[1:]: print(sd, json.dumps(run(sd), indent=1))
