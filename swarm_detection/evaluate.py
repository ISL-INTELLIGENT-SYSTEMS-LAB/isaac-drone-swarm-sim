"""Scoring for E3 + T2 on rendered sequences: cluster P/R/F1, small-cluster hits, split/merge events,
id switches and counts. All numbers come from the GT exported with each sequence."""
import time
import numpy as np, cv2
from gt_io import PHASES, prf, frame_metrics, ctr_px, gt_box_labels, _poly, poly_iou_mat, greedy_match
from e3 import extract, count_in_mask
from tracker import ClusterTracker, per_frame_ids


# ---------------- running
def run_e3(occ, den, frames, cfg):
    out = {}; t0 = time.perf_counter()
    for f in frames:
        out[f] = extract(occ[f - 1].astype(np.float32) / 255.0, den[f - 1].astype(np.float32), cfg)
    return out, (time.perf_counter() - t0) / len(frames) * 1000


def run_tracker(e3_by_f, frames, **kw):
    tr = ClusterTracker(**kw); out = {}; t0 = time.perf_counter()
    for f in frames:
        out[f] = tr.step(f, e3_by_f[f])
    return out, tr.events, (time.perf_counter() - t0) / len(frames) * 1000


# ---------------- labels: GT drone id -> cluster id (cluster hull contains the drone centre)
def drone_labels(clusters, Gf, small_dil=3):
    lab = np.zeros((720, 1280), np.int32)
    for c in sorted(clusters, key=lambda c: -int(c.get('small', False))):  # large clusters drawn last win
        m = np.zeros((720, 1280), np.uint8)
        cv2.fillConvexPoly(m, np.round(c['poly']).astype(np.int32), 1)
        if c.get('small'): m = cv2.dilate(m, np.ones((2 * small_dil + 1, 2 * small_dil + 1), np.uint8))
        lab[m > 0] = c['id']
    L = {}
    if len(Gf['boxes']):
        cx, cy = ctr_px(Gf['boxes'])
        for i, gid in enumerate(Gf['ids']):
            v = int(lab[cy[i], cx[i]])
            if v > 0: L[gid] = v
    return L


# ---------------- per-frame cluster metrics
def cluster_scores(out_by_f, G, frames):
    """Main clusters only: small peel-off clusters (1-2 drones) have no GT cluster to match (GT clusters need
    >= 3 drones), so they are scored separately by small_hits()."""
    res = {}
    for k, (a0, a1) in PHASES.items():
        fr = [f for f in frames if a0 <= f <= a1]; TP = FP = FN = 0; ce = []
        for f in fr:
            tp, fp, fn, e1, _ = frame_metrics([c for c in out_by_f[f] if not c.get('small')], G[f]['cpolys'], 0.3); TP += tp; FP += fp; FN += fn; ce += e1
        P, R, F = prf(TP, TP + FP, TP + FN)
        res[k] = dict(P=P, R=R, F1=F, tp=TP, fp=FP, fn=FN, centroid_err_px=float(np.mean(ce)) if ce else None)
    return res


def small_hits(out_by_f, G, frames, dil=3):
    """Small (below min area) clusters shown in the output: hit = contains >=1 visible GT drone centre."""
    tp = fp = 0
    for f in frames:
        sm = [c for c in out_by_f[f] if c.get('small')]
        if not sm: continue
        cx, cy = ctr_px(G[f]['boxes']) if len(G[f]['boxes']) else (np.zeros(0, int), np.zeros(0, int))
        for c in sm:
            m = np.zeros((720, 1280), np.uint8); cv2.fillConvexPoly(m, np.round(c['poly']).astype(np.int32), 1)
            m = cv2.dilate(m, np.ones((2 * dil + 1, 2 * dil + 1), np.uint8))
            if len(cx) and m[cy, cx].any(): tp += 1
            else: fp += 1
    return dict(small_hit=tp, small_miss=fp)


# ---------------- events
def _maj(v): return int(np.bincount(v).argmax())


def condition_events(label_by_f, events, frames):
    """Timing rule used since the first demo report: first f >= scripted-5 where the condition holds for two
    consecutive frames. Split: >=50% of observed part_a sit in a different cluster than the majority of part_b.
    Merge: majority cluster of ids_a equals majority cluster of ids_b."""
    out = []
    for e in events:
        typ = e['type']
        if typ == 'split': fs = e['start_frame']; A, B = e['part_a'], e['part_b']
        else: fs = e.get('start_frame', e.get('frame')); A, B = e['ids_a'], e['ids_b']
        ok = {}
        for f in frames:
            L = label_by_f[f]; pa = [L[i] for i in A if i in L]; pb = [L[i] for i in B if i in L]
            if not pa or not pb: ok[f] = None; continue
            ok[f] = bool(np.mean([x != _maj(pb) for x in pa]) >= 0.5) if typ == 'split' else (_maj(pa) == _maj(pb))
        fstar = next((f for f in frames if f >= fs - 5 and ok.get(f) and ok.get(f + 1)), None)
        out.append(dict(type=typ, scripted=fs, size=len(A) if typ == 'split' else min(len(A), len(B)), detected_at=fstar,
                        observed_frames=int(sum(v is not None for v in ok.values()))))
    return out


def tracker_events_vs_scripted(trk_events, label_by_f, events):
    """A scripted split counts as found when the tracker emitted a split (born at f >= scripted-5) whose two
    children hold the majority of part_a and part_b at the confirm frame. A scripted merge counts as found when
    the tracker emitted a merge (f >= scripted-20) whose two parents held the majority of ids_a and ids_b the frame before.
    The merge window is wider because the outlines touch in the image before the scripted 3D merge frame
    (the GT lineage puts the image-space merges 12-19 frames before the scripted frame on these sequences)."""
    used = set(); out = []
    for e in events:
        typ = e['type']
        fs = e['start_frame'] if typ == 'split' else e.get('start_frame', e.get('frame'))
        hit = None
        for k, te in enumerate(trk_events):
            if k in used or te['type'] != typ or te['frame'] < fs - (5 if typ == 'split' else 20): continue
            if typ == 'split':
                L = label_by_f.get(te['confirm'], {}); pa = [L[i] for i in e['part_a'] if i in L]; pb = [L[i] for i in e['part_b'] if i in L]
                if pa and pb and _maj(pa) != _maj(pb) and _maj(pa) in te['children'] and _maj(pb) in te['children']: hit = k; break
            else:
                L = label_by_f.get(te['frame'] - 1, {}); pa = [L[i] for i in e['ids_a'] if i in L]; pb = [L[i] for i in e['ids_b'] if i in L]
                if pa and pb and {_maj(pa), _maj(pb)} == set(te['parents']): hit = k; break
        if hit is not None:
            used.add(hit); te = trk_events[hit]
            out.append(dict(type=typ, scripted=fs, tracker_frame=te['frame'], tracker_confirm=te['confirm'], event=te))
        else:
            out.append(dict(type=typ, scripted=fs, tracker_frame=None, tracker_confirm=None))
    return out, len(used)


# ---------------- id switches vs persistent GT cluster ids (clusters_gt.jsonl)
def id_switches(out_by_f, gt_tracks, frames, thr=0.3):
    last = {}; sw = 0; nm = 0; ngt = 0
    for f in frames:
        gts = [g for g in gt_tracks.get(f, []) if g['n_visible'] >= 3]; ngt += len(gts)
        pr = out_by_f[f]
        pairs = greedy_match(poly_iou_mat([_poly(c['poly']) for c in pr], [_poly(g['poly']) for g in gts]), thr)
        for i, j in pairs:
            gid = gts[j]['cid']; tid = pr[i]['id']; nm += 1
            if gid in last and last[gid] != tid: sw += 1
            last[gid] = tid
    return dict(id_switches=sw, matches=nm, gt_cluster_frames=ngt)


# ---------------- counts
def count_table(occ, den, G, frames, e3_by_f, t=0.6):
    rows = {}
    for f in frames:
        p = occ[f - 1].astype(np.float32) / 255.0; d = den[f - 1].astype(np.float32)
        rows[f] = dict(gt=len(G[f]['boxes']), raw=float(d.sum()), in_mask=count_in_mask(p, d, t, 5),
                       in_clusters=float(sum(c['count'] for c in e3_by_f[f])))
    return rows


def count_summary(rows, frames, key, scale=1.0):
    res = {}
    for k, (a0, a1) in PHASES.items():
        fr = [f for f in frames if a0 <= f <= a1]
        pc = np.array([rows[f][key] * scale for f in fr]); gc = np.array([rows[f]['gt'] for f in fr])
        res[k] = dict(ratio=float(pc.sum() / max(gc.sum(), 1)), mae=float(np.abs(pc - gc).mean()), signed=float((pc - gc).mean()))
    return res


def lineage_match(trk_events, lineage, tol=8):
    """Tracker split / merge events vs the GT cluster lineage (cluster_lineage.json, 3D-projection clusters):
    a lineage event is found if a tracker event of the same type is within +-tol frames (each used once)."""
    used = set(); found = {'split': [0, 0], 'merge': [0, 0]}
    for le in lineage['events']:
        typ = le['event']
        if typ not in found: continue
        found[typ][1] += 1
        best = None
        for k, te in enumerate(trk_events):
            if k in used or te['type'] != typ: continue
            d = abs(te['frame'] - le['frame'])
            if d <= tol and (best is None or d < best[0]): best = (d, k)
        if best: used.add(best[1]); found[typ][0] += 1
    n = {t: sum(e['type'] == t for e in trk_events) for t in found}
    return {t: dict(gt=found[t][1], found=found[t][0], tracker_total=n[t], tracker_unmatched=n[t] - found[t][0]) for t in found}
