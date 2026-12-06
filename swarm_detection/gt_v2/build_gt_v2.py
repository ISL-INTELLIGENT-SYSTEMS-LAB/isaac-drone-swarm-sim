"""Build image-space ground truth v2 for a rendered sequence (see GT_SPEC.md).

  python build_gt_v2.py --seq-dir <render>/<seq> --out <gt_v2>/<seq>

Reads (never writes) <seq>/meta.json and cam0/{frames.jsonl, masks/*.png}. The instance mask holds the drone id
(1..n) on every pixel where that drone is visible in the rendered frame, so visibility comes from the renderer.
Writes drones.jsonl, clusters.jsonl, lineage.json, stats.json.
"""
import os, json, argparse
from collections import Counter, defaultdict
import numpy as np, cv2

W, H = 1280, 720
RULES = dict(
    occlusion_event_frac=0.10, # events at frames with > 10% of in-frame drones hidden by scenery are flagged occlusion_driven
    visible_min_px=4,        # >= 4 visible pixels (about a 2x2 patch): a drone the detector is expected to find
    link_radius_px=10,       # same operator as E3 (r=10): drone pixels dilated by 10 px, 8-connected
    link_gap_px=20,          # => two drones link when their nearest visible pixels are <= ~20 px apart
    temporal_window=5,       # pair co-membership is a majority vote over frames f-2..f+2 (both drones visible)
    scored_min_members=3,    # clusters with >= 3 member drones are scored; 1-2 member clusters are ignore regions
    contrib_min=3,           # a previous cluster contributes to a current one with >= 3 drones or >= 50% of its members
    event_hold=5,            # image-space scripted events must hold for 5 consecutive frames
    event_support=0.6,       # 'resolved' needs >= 60% of each part's visible drones in one cluster, else 'resolved_weak'
)


def jdump(o, p):
    json.dump(o, open(p, 'w'), separators=(',', ':'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))


def hull_of(xs, ys):
    pts = np.concatenate([np.c_[xs, ys], np.c_[xs + 1, ys], np.c_[xs + 1, ys + 1], np.c_[xs, ys + 1]]).astype(np.float32)
    return cv2.convexHull(pts).reshape(-1, 2)


def outline_of(xs, ys, r):
    x0, y0 = xs.min() - r - 2, ys.min() - r - 2
    w, h = xs.max() - x0 + r + 3, ys.max() - y0 + r + 3
    m = np.zeros((h, w), np.uint8); m[ys - y0, xs - x0] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.erode(cv2.dilate(m, k), k)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2) + [x0, y0]).tolist() for c in cs if len(c) >= 3]


def per_frame(cam, r, n_drones):
    """Per-drone state for one frame + raw single-linkage labels of drones with >= 1 visible px."""
    m = cv2.imread(os.path.join(cam, r['mask']), cv2.IMREAD_UNCHANGED).astype(np.int32)
    m[m > n_drones] = 0
    ys, xs = np.nonzero(m); v = m[ys, xs]; o = np.argsort(v, kind='stable'); ys, xs, v = ys[o], xs[o], v[o]
    ids, start, cnt = np.unique(v, return_index=True, return_counts=True)
    pix = {int(i): (xs[s:s + c], ys[s:s + c]) for i, s, c in zip(ids, start, cnt)}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RULES['link_radius_px'] + 1,) * 2)
    _, lab = cv2.connectedComponents(cv2.dilate((m > 0).astype(np.uint8), k), connectivity=8)
    D = {}; raw = {}
    for d in r['drones']:
        i = d['id']; px = pix.get(i); n = 0 if px is None else len(px[0])
        rec = dict(id=i, proj_px=d['center_px'], depth_m=d['depth_m'], vis_px=n)
        behind = d['depth_m'] is not None and d['depth_m'] <= 0
        if n:
            x, y = px; bb = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
            rec.update(bbox=bb, size_px=int(max(bb[2] - bb[0], bb[3] - bb[1]) + 1), c=[float(x.mean()), float(y.mean())],
                       truncated=bool(bb[0] == 0 or bb[1] == 0 or bb[2] == W - 1 or bb[3] == H - 1 or not d.get('in_image')),
                       partial=bool(d.get('centre_occluded')))
            rec['state'] = 'visible' if n >= RULES['visible_min_px'] else 'ignore'
            raw[i] = int(lab[y[0], x[0]])
        elif behind:
            rec['state'] = 'behind_camera'
        elif not d.get('in_image'):
            rec['state'] = 'out_of_frame'
        elif d.get('occluded_by_scene'):
            rec['state'] = 'occluded_scene'
        elif d.get('occluded_by') is not None:
            rec['state'] = 'occluded_drone'
        else:
            rec['state'] = 'unresolved'   # inside the frame, nothing in front, but covers no pixel sample (too far / too small)
        D[i] = rec
    return D, raw, pix


def smooth_components(raws, f, frames, win):
    """Majority co-membership over the window, components over drones visible at f."""
    vis = sorted(raws[f]); idx = {i: k for k, i in enumerate(vis)}; n = len(vis)
    same = np.zeros((n, n), np.int32); both = np.zeros((n, n), np.int32)
    for g in frames:
        if abs(g - f) > win // 2: continue
        lab = np.array([raws[g].get(i, -1) for i in vis]); ok = lab >= 0
        b = ok[:, None] & ok[None, :]; both += b; same += b & (lab[:, None] == lab[None, :])
    A = (2 * same > both)
    from scipy.sparse.csgraph import connected_components
    _, comp = connected_components(A, directed=False)
    groups = defaultdict(list)
    for i, c in zip(vis, comp): groups[int(c)].append(i)
    return sorted(groups.values(), key=lambda g: -len(g))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq-dir', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cam = os.path.join(a.seq_dir, 'cam0'); meta = json.load(open(os.path.join(a.seq_dir, 'meta.json')))
    nd = meta['n_drones']; rows = [json.loads(l) for l in open(os.path.join(cam, 'frames.jsonl'))]
    frames = [r['frame'] for r in rows]; Ds = {}; raws = {}; pixs = {}
    for r in rows:
        Ds[r['frame']], raws[r['frame']], pixs[r['frame']] = per_frame(cam, r, nd)
    # ---- clusters + persistent ids
    next_id = [1]; last_cid = {}; last_seen = {}; prev_f = None; size_of = {}; redirect = {}
    def resolve(p):
        while p in redirect: p = redirect[p]
        return p
    events = []; life = {}; out_clusters = []; first = True
    def new_id():
        k = next_id[0]; next_id[0] += 1; return k
    for f in frames:
        groups = smooth_components(raws, f, frames, RULES['temporal_window'])
        cand = []
        for g in groups:
            fresh = [i for i in g if prev_f is not None and last_seen.get(i) == prev_f]
            src = fresh if fresh else [i for i in g if i in last_cid]   # drones re-appearing vote only when no drone was seen last frame
            votes = Counter(resolve(last_cid[i]) for i in src)
            par = [p for p, v in votes.items() if v >= RULES['contrib_min'] or v >= 0.5 * len(src)]
            cand.append(dict(members=g, votes=votes, parents=par))
        ids = [None] * len(cand)
        # merges: >= 2 scored parents -> new id; otherwise main parent id is the candidate
        want = {}
        for k, c in enumerate(cand):
            sp = [p for p in c['parents'] if size_of.get(p, 0) >= RULES['scored_min_members']]
            if len(sp) >= 2 and len(c['members']) >= RULES['scored_min_members']:
                ids[k] = ('merge', sorted(sp))
            elif c['parents']:
                main = max(c['parents'], key=lambda p: (size_of.get(p, 0) >= RULES['scored_min_members'], c['votes'][p]))
                want.setdefault(main, []).append(k)
            else:
                ids[k] = ('birth', None)
        for p, ks in want.items():
            ks.sort(key=lambda k: -cand[k]['votes'][p])
            ids[ks[0]] = ('keep', p)
            for k in ks[1:]: ids[k] = ('split', p)
        frame_cl = []; split_children = defaultdict(list)
        for k, c in enumerate(cand):
            kind, p = ids[k]
            if kind == 'keep': cid = p
            else: cid = new_id()
            n = len(c['members']); scored = n >= RULES['scored_min_members']
            if kind == 'merge':
                events.append(dict(event='merge' if scored else 'absorb', frame=f, parents=p, child=cid))
                for q in p: redirect[q] = cid
            elif kind == 'split':
                split_children[p].append(cid)
            elif kind == 'birth':
                events.append(dict(event='birth', frame=f, cluster_id=cid, reason='sequence_start' if first else 'appear', n=n))
            # absorbed small parents (keep case with extra parents)
            if kind == 'keep':
                for q in c['parents']:
                    if q != p:
                        events.append(dict(event='absorb', frame=f, parents=sorted([p, q]), child=cid)); redirect[q] = cid
            c['cid'] = cid; c['kind'] = kind
            frame_cl.append(c)
        for p, ch in split_children.items():
            keep = next(c['cid'] for c in frame_cl if c['kind'] == 'keep' and c['cid'] == p) if any(c['kind'] == 'keep' and c['cid'] == p for c in frame_cl) else None
            kids = ([keep] if keep else []) + ch
            nmem = {c['cid']: len(c['members']) for c in frame_cl}
            big = [x for x in kids if nmem[x] >= RULES['scored_min_members']]
            events.append(dict(event='split' if len(big) >= 2 else 'peel', frame=f, parent=p, children=sorted(kids), kept_id=keep,
                               child_sizes={str(x): nmem[x] for x in kids}))
        # write clusters
        Df = Ds[f]; pf = pixs[f]; rec = []
        for c in frame_cl:
            g = c['members']; xs = np.concatenate([pf[i][0] for i in g]); ys = np.concatenate([pf[i][1] for i in g])
            nv = sum(Df[i]['state'] == 'visible' for i in g)
            rec.append(dict(cluster_id=c['cid'], n_members=len(g), n_visible=int(nv), n_ignore=int(len(g) - nv),
                            scored=len(g) >= RULES['scored_min_members'], members=g,
                            centroid_px=[float(xs.mean()) + 0.5, float(ys.mean()) + 0.5], area_px=int(len(xs)),
                            hull_px=hull_of(xs, ys).tolist(), outline_px=outline_of(xs, ys, RULES['link_radius_px'])))
            for i in g: last_cid[i] = c['cid']; last_seen[i] = f
            size_of[c['cid']] = len(g)
            L = life.setdefault(c['cid'], dict(cluster_id=c['cid'], start_frame=f, max_members=0))
            L['end_frame'] = f; L['max_members'] = max(L['max_members'], len(g)); L['scored_ever'] = L.get('scored_ever', False) or len(g) >= 3
        # ignore regions: small clusters + unresolved drones (in frame, 0 px, not occluded)
        ign = [c['hull_px'] for c in rec if not c['scored']]
        un = [d['proj_px'] for d in Df.values() if d['state'] == 'unresolved']
        if un:
            P = np.array(un); P = P[(P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)]
            if len(P):
                mm = np.zeros((H, W), np.uint8); mm[P[:, 1].astype(int), P[:, 0].astype(int)] = 1
                mm = cv2.dilate(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RULES['link_radius_px'] + 1,) * 2))
                cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                ign += [cv2.convexHull(cc).reshape(-1, 2).tolist() for cc in cs]
        out_clusters.append(dict(frame=f, clusters=rec, ignore_regions=ign))
        first = False; prev_f = f
    # ---- scripted (3D) events vs image-space timing
    lab_of = {}
    for fc in out_clusters:
        lab_of[fc['frame']] = {i: c['cluster_id'] for c in fc['clusters'] for i in c['members']}
    def maj(xs): return Counter(xs).most_common(1)[0][0]
    scripted = []
    for e in meta.get('events', []):
        if e['type'] not in ('split', 'merge'): continue
        fs = e.get('start_frame', e.get('frame'))
        A, B = (e['part_a'], e['part_b']) if e['type'] == 'split' else (e['ids_a'], e['ids_b'])
        ok = {}
        for f in frames:
            L = lab_of[f]; pa = [L[i] for i in A if i in L]; pb = [L[i] for i in B if i in L]
            if not pa or not pb: ok[f] = None; continue
            ok[f] = (maj(pa) != maj(pb)) if e['type'] == 'split' else (maj(pa) == maj(pb))
        hold = RULES['event_hold']; fi = None; seen_not = False
        f0 = fs - (15 if e['type'] == 'split' else 40)
        for k, f in enumerate(frames):
            if f < f0: continue
            if ok.get(f) is False: seen_not = True; continue
            win = [ok.get(g) for g in frames[k:k + hold]]
            if seen_not and len(win) == hold and all(w is True for w in win): fi = f; break
        # nearest lineage event of the same type at/after fi (split also counts peel for 1-2 drone parts)
        typ = {'split': ('split', 'peel'), 'merge': ('merge', 'absorb')}[e['type']]
        lin = None
        if fi is not None:
            cands = [x for x in events if x['event'] in typ and abs(x['frame'] - fi) <= 3]
            if cands: lin = min(cands, key=lambda x: abs(x['frame'] - fi))
        support = None
        if fi is not None:
            L = lab_of[fi]; pa = [L[i] for i in A if i in L]; pb = [L[i] for i in B if i in L]
            ma, mb = maj(pa), maj(pb)
            support = dict(n_a=len(A), n_a_seen=len(pa), a_in_main=round(pa.count(ma) / len(pa), 3),
                           n_b=len(B), n_b_seen=len(pb), b_in_main=round(pb.count(mb) / len(pb), 3), cluster_a=ma, cluster_b=mb)
            weak = len(pa) < min(3, len(A)) or len(pb) < min(3, len(B)) or support['a_in_main'] < RULES['event_support'] or support['b_in_main'] < RULES['event_support']
        scripted.append(dict(type=e['type'], scripted_frame=fs, support=support, size=len(A) if e['type'] == 'split' else min(len(A), len(B)),
                             image_frame=fi, delta_frames=None if fi is None else fi - fs,
                             status=('resolved_weak' if weak else 'resolved') if fi is not None else ('not_visible' if all(v is None for v in ok.values()) else 'not_resolved_in_image'),
                             lineage_event=lin))
    # ---- per-drone file + stats
    st = Counter(); per = []
    for f in frames:
        Df = Ds[f]; L = lab_of[f]; lst = []
        for i, d in Df.items():
            st[d['state']] += 1
            if d['state'] in ('out_of_frame', 'behind_camera') and not d['vis_px']: continue
            d2 = dict(d); d2['cluster_id'] = L.get(i); lst.append(d2)
        per.append(dict(frame=f, n_visible=sum(d['state'] == 'visible' for d in Df.values()),
                        n_ignore=sum(d['state'] == 'ignore' for d in Df.values()), drones=lst))
    with open(os.path.join(a.out, 'drones.jsonl'), 'w') as fh:
        for p in per: fh.write(json.dumps(p, separators=(',', ':')) + '\n')
    with open(os.path.join(a.out, 'clusters.jsonl'), 'w') as fh:
        for p in out_clusters: fh.write(json.dumps(p, separators=(',', ':'), default=lambda x: x.tolist()) + '\n')
    # events while a large share of the in-frame swarm is hidden by scenery (rise from below the tree line) are
    # driven by occlusion, not by drones moving apart: flagged and left out of event scoring
    occ_frac = {}
    for f in frames:
        Df = Ds[f]; n_in = sum(d['state'] not in ('out_of_frame', 'behind_camera') for d in Df.values())
        occ_frac[f] = sum(d['state'] == 'occluded_scene' for d in Df.values()) / max(n_in, 1)
    for x in events:
        x['occluded_scene_frac'] = round(occ_frac[x['frame']], 3); x['occlusion_driven'] = occ_frac[x['frame']] > RULES['occlusion_event_frac']
    ev_main = [x for x in events if x['event'] in ('split', 'merge') and not x['occlusion_driven']]
    jdump(dict(version='gt_v2', rules=RULES, events=events, clusters=sorted(life.values(), key=lambda x: x['cluster_id']),
               scripted_vs_image=scripted), os.path.join(a.out, 'lineage.json'))
    stats = dict(seq=os.path.basename(a.seq_dir.rstrip('/\\')), drone_frames=dict(st),
                 events={k: sum(x['event'] == k for x in events) for k in ('split', 'peel', 'merge', 'absorb', 'birth')},
                 main_events=[(x['event'], x['frame']) for x in ev_main], occlusion_driven_events=[(x['event'], x['frame']) for x in events if x['occlusion_driven'] and x['event'] in ('split', 'merge')], scripted_vs_image=[(s['type'], s['scripted_frame'], s['image_frame'], s['status'], s['support']) for s in scripted],
                 n_ids=next_id[0] - 1)
    jdump(stats, os.path.join(a.out, 'stats.json')); print(json.dumps(stats))


if __name__ == '__main__':
    main()
