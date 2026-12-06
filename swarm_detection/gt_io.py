"""Ground-truth loading and per-frame cluster metrics for rendered sequences.

A sequence folder holds meta.json and cam0/ with frames.jsonl (per-drone boxes),
clusters.jsonl (per-frame single-linkage clusters), clusters_gt.jsonl (clusters with
persistent ids) and cluster_lineage.json.
"""
import os, json
import numpy as np, cv2
from shapely.geometry import Polygon
from sklearn.cluster import DBSCAN

W, H = 1280, 720
PHASES = {'early 1-36': (1, 36), 'mid 37-80': (37, 80), 'late 81-120': (81, 120), 'all 1-120': (1, 120)}


def prf(tp, nd, ng):
    P = tp / nd if nd else float('nan'); R = tp / ng if ng else float('nan')
    return P, R, (2 * P * R / (P + R) if nd and ng and (P + R) > 0 else float('nan'))


def gt_cluster_polys(g):
    """GT cluster outline = convex hull of member drones' tight boxes."""
    out = []
    for c in g['clusters']:
        pts = []; nv = 0
        for i in c['ids']:
            d = g['drones'].get(i)
            if d is None: continue
            if (d.get('mask_px') or 0) >= 1: nv += 1
            b = d.get('bbox_tight')
            if b: pts += [[b[0], b[1]], [b[2] + 1, b[1]], [b[2] + 1, b[3] + 1], [b[0], b[3] + 1]]
            else: pts.append(d['center_px'])
        if len(pts) < 3: continue
        hull = cv2.convexHull(np.array(pts, np.float32)).reshape(-1, 2)
        out.append(dict(poly=hull, centroid=np.array(c['centroid_px']), count=c['count'], n_visible=nv))
    return out


def load_gt_dir(cam):
    """{frame: dict(boxes Nx4 (visible drones, mask_px>=1), ids, drones, clusters, cpolys)}"""
    G = {}
    for line in open(os.path.join(cam, 'frames.jsonl')):
        r = json.loads(line); f = r['frame']; boxes = []; ids = []; dr = {}
        for d in r['drones']:
            dr[d['id']] = d
            if d.get('in_image') and (d.get('mask_px') or 0) >= 1 and d.get('bbox_tight'):
                x0, y0, x1, y1 = d['bbox_tight']; boxes.append([x0, y0, x1 + 1, y1 + 1]); ids.append(d['id'])
        G[f] = dict(boxes=np.array(boxes, np.float32).reshape(-1, 4), ids=ids, drones=dr, clusters=[])
    for line in open(os.path.join(cam, 'clusters.jsonl')):
        r = json.loads(line)
        if r['frame'] in G: G[r['frame']]['clusters'] = r['clusters']
    for f in G: G[f]['cpolys'] = gt_cluster_polys(G[f])
    return G


def load_gt_tracks(cam):
    """Persistent GT clusters from clusters_gt.jsonl: {frame: [dict(cid, poly, n_visible)]}; None if missing."""
    p = os.path.join(cam, 'clusters_gt.jsonl')
    if not os.path.exists(p): return None
    T = {}
    for line in open(p):
        r = json.loads(line)
        T[r['frame']] = [dict(cid=c['cluster_id'], poly=np.array(c['polygon_px'], np.float32), n_visible=c.get('n_visible', c['count']))
                         for c in r['clusters'] if c.get('polygon_px') and len(c['polygon_px']) >= 3]
    return T


def load_lineage(cam):
    p = os.path.join(cam, 'cluster_lineage.json')
    return json.load(open(p)) if os.path.exists(p) else None


def ctr_px(boxes):
    cx = np.floor((boxes[:, 0] + boxes[:, 2]) / 2).astype(int); cy = np.floor((boxes[:, 1] + boxes[:, 3]) / 2).astype(int)
    return np.clip(cx, 0, W - 1), np.clip(cy, 0, H - 1)


def centers(b): return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def eps_for(boxes, c):
    s = float(np.median(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]))) if len(boxes) else 2.0
    return float(max(c * max(s, 2.0), 6.0))


def gt_box_labels(G, f, c=3):
    """Oracle: single-linkage components of GT visible boxes (eps = c x median box, floor 6 px)."""
    b = G[f]['boxes']
    if len(b) == 0: return {}
    lab = DBSCAN(eps=eps_for(b, c), min_samples=1).fit(centers(b)).labels_
    return {G[f]['ids'][i]: int(lab[i]) for i in range(len(b))}


def _poly(p):
    P = Polygon(p)
    if not P.is_valid: P = P.buffer(0)
    return P


def poly_iou_mat(A, B):
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if not a.intersects(b): continue
            M[i, j] = a.intersection(b).area / max(a.union(b).area, 1e-9)
    return M


def greedy_match(M, thr):
    pairs = []; up = set(); ug = set()
    if M.size:
        ii, jj = np.where(M >= thr); o = np.argsort(-M[ii, jj])
        for k in o:
            i, j = int(ii[k]), int(jj[k])
            if i in up or j in ug: continue
            up.add(i); ug.add(j); pairs.append((i, j))
    return pairs


def frame_metrics(pred, gtc, thr=0.3):
    """Cluster P/R at polygon IoU>=thr. GT clusters with >=3 visible drones are scored; a prediction
    matching a smaller GT cluster is ignored (neither TP nor FP)."""
    P = [_poly(c['poly']) for c in pred]
    valid = [c for c in gtc if c['n_visible'] >= 3]; ign = [c for c in gtc if c['n_visible'] < 3]
    G = [_poly(c['poly']) for c in valid]
    pairs = greedy_match(poly_iou_mat(P, G), thr); up = {i for i, _ in pairs}
    ce = [float(np.hypot(*(pred[i]['centroid'] - valid[j]['centroid']))) for i, j in pairs]
    fp = 0
    if len(P) - len(up):
        GI = [_poly(c['poly']) for c in ign]; MI = poly_iou_mat(P, GI) if GI else np.zeros((len(P), 0))
        for i in range(len(P)):
            if i in up: continue
            if MI.shape[1] and MI[i].max() >= thr: continue
            fp += 1
    return len(pairs), fp, len(G) - len(pairs), ce, len(valid)
