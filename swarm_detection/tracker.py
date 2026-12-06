"""T2: cluster tracker with persistent ids and split / merge events.

Per frame it takes the E3 clusters (outline polygon, centroid, count) and
  1. predicts every track (constant-velocity Kalman on the centroid) and shifts its last outline by the
     predicted motion,
  2. matches tracks to clusters with the Hungarian method on 1 - IoU of the outlines (IoU >= iou_min),
     falling back to centroid distance inside a gate,
  3. turns an unmatched cluster that touches (or is within split_gap px of) a matched track into a
     tentative child of that track, and confirms it as a SPLIT once it has been seen for `confirm`
     consecutive frames (small clusters: `small_confirm` frames and >= `small_move` px of motion, so
     static hot spots such as tree tops never become tracks),
  4. turns an unmatched track whose predicted outline overlaps a cluster held by another track into a
     MERGE once that holds for `merge_confirm` consecutive frames,
  5. keeps unmatched tracks alive for `max_age` frames (coasting on the Kalman prediction) so a cluster
     that drops out for a frame or two keeps its id.

Id policy (same as the data_collection_v2 GT lineage): ids are never reused; on a split the largest
child keeps the parent id; on a merge the parents end and the merged cluster gets a new id
(merge_policy='new_id'; 'keep_largest' keeps the larger parent's id instead).
"""
import numpy as np, cv2
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

DEFAULTS = dict(iou_min=0.05, gate_min=25.0, gate_frac=0.5, split_gap=40.0, confirm=2, small_confirm=3,
                small_move=4.0, merge_confirm=2, max_age=3, merge_policy='new_id', ds=4, W=1280, H=720)


class KF:
    """Constant-velocity Kalman filter on (x, y)."""
    def __init__(self, xy, q=4.0, r=4.0):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0]); self.P = np.diag([r, r, 100.0, 100.0])
        self.F = np.eye(4); self.F[0, 2] = self.F[1, 3] = 1.0
        self.Hm = np.eye(2, 4); self.Q = np.diag([q, q, q, q]) * 0.25; self.R = np.eye(2) * r

    def predict(self):
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, z):
        y = np.asarray(z, float) - self.Hm @ self.x; S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S); self.x = self.x + K @ y; self.P = (np.eye(4) - K @ self.Hm) @ self.P


def _spoly(p):
    P = Polygon(p)
    return P if P.is_valid else P.buffer(0)


class Track:
    def __init__(self, tid, det, f, state, parent=None):
        self.id = tid; self.kf = KF(det['centroid']); self.state = state; self.parent = parent
        self.born = f; self.first_c = np.array(det['centroid'], float); self.hits = 1; self.consec = 1; self.miss = 0
        self.merge_into = None; self.merge_first = None; self.merge_n = 0; self.trail = []
        self.set_det(det, f)

    def set_det(self, det, f):
        self.poly = np.asarray(det['poly'], np.float32); self.c = np.array(det['centroid'], float)
        self.count = float(det['count']); self.small = bool(det.get('small', False)); self.last_f = f
        self.harea = float(abs(cv2.contourArea(self.poly.reshape(-1, 1, 2)))); self.trail = (self.trail + [tuple(self.c)])[-30:]


class ClusterTracker:
    def __init__(self, **kw):
        self.p = dict(DEFAULTS); self.p.update(kw)
        self.tracks = []; self.next_id = 1; self.events = []; self.f = 0

    # ---------- geometry helpers
    def _raster(self, poly):
        ds = self.p['ds']; m = np.zeros((self.p['H'] // ds, self.p['W'] // ds), np.uint8)
        q = np.round(np.asarray(poly, np.float32) / ds).astype(np.int32)
        cv2.fillConvexPoly(m, q, 1)
        return m.astype(bool)

    def _new_id(self):
        i = self.next_id; self.next_id += 1; return i

    # ---------- main step
    def step(self, f, dets):
        p = self.p; self.f = f
        act = [t for t in self.tracks]
        pred_poly, pred_mask = [], []
        for t in act:
            pc = t.kf.predict(); off = pc - t.c
            pp = t.poly + off.astype(np.float32); pred_poly.append(pp); pred_mask.append(self._raster(pp))
        det_mask = [self._raster(d['poly']) for d in dets]
        K, J = len(act), len(dets)
        inter = np.zeros((K, J)); iou = np.zeros((K, J)); cd = np.full((K, J), 1e9); pd = np.full((K, J), 1e9)
        sp_t = [_spoly(pp) for pp in pred_poly]; sp_d = [_spoly(d['poly']) for d in dets]
        for i in range(K):
            for j in range(J):
                a = pred_mask[i] & det_mask[j]; n = int(a.sum())
                inter[i, j] = n
                if n: iou[i, j] = n / max(int((pred_mask[i] | det_mask[j]).sum()), 1)
                cd[i, j] = float(np.hypot(*(act[i].kf.x[:2] - dets[j]['centroid'])))
                pd[i, j] = float(sp_t[i].distance(sp_d[j]))
        cost = np.full((K, J), 1e6)
        for i in range(K):
            gate = max(p['gate_min'], p['gate_frac'] * np.sqrt(max(act[i].harea, 1.0)))
            for j in range(J):
                if iou[i, j] >= p['iou_min']: cost[i, j] = 1.0 - iou[i, j]
                elif cd[i, j] <= gate and act[i].small == bool(dets[j].get('small', False)): cost[i, j] = 1.0 + cd[i, j] / gate
        mt, md = {}, {}
        if K and J:
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1e5: mt[i] = j; md[j] = i
        # unmatched clusters: continuation of an unmatched track, split child of a matched track, or birth
        for j in range(J):
            if j in md: continue
            cands = [i for i in range(K) if act[i].state == 'conf' and (inter[i, j] > 0 or pd[i, j] <= p['split_gap'])]
            if cands:
                i = max(cands, key=lambda i: (inter[i, j], -pd[i, j]))
                if i not in mt:
                    mt[i] = j; md[j] = i; continue
                self.tracks.append(Track(self._new_id(), dets[j], f, 'tent', parent=act[i]))
            else:
                self.tracks.append(Track(self._new_id(), dets[j], f, 'conf' if f == 1 else 'tent'))
        # matched tracks
        for i, j in mt.items():
            t = act[i]; t.kf.update(dets[j]['centroid']); t.set_det(dets[j], f); t.hits += 1; t.consec += 1; t.miss = 0
            t.merge_into = None; t.merge_n = 0
        # unmatched tracks: merge check, coasting, deletion
        for i, t in enumerate(act):
            if i in mt: continue
            t.miss += 1; t.consec = 0
            if t.state == 'conf':
                hold = [act[md[j]] for j in range(J) if j in md and inter[i, j] > 0 and act[md[j]] is not t and act[md[j]].state == 'conf']
                if hold:
                    k = max(hold, key=lambda k: k.count)
                    if t.merge_into is k: t.merge_n += 1
                    else: t.merge_into, t.merge_first, t.merge_n = k, f, 1
                    if t.merge_n >= p['merge_confirm']:
                        self._merge(k, t, f); continue
                else:
                    t.merge_into = None; t.merge_n = 0
        # confirmation of tentative tracks (splits are emitted here)
        for t in self.tracks:
            if t.state != 'tent' or t.last_f != f: continue
            need = p['small_confirm'] if t.small else p['confirm']
            moved = float(np.hypot(*(t.c - t.first_c)))
            if t.consec >= need and (not t.small or moved >= p['small_move']):
                t.state = 'conf'
                par = t.parent
                if par is not None and par in self.tracks and par.state == 'conf' and par.last_f == f:
                    old = par.id
                    if t.count > par.count:  # largest child keeps the parent id
                        par.id, t.id = t.id, par.id
                    self.events.append(dict(type='split', frame=t.born, confirm=f, parent=old, children=sorted([par.id, t.id]),
                                            kept_id=old, small_child=bool(t.small)))
                t.parent = None
        # drop stale tracks
        keep = []
        for t in self.tracks:
            if t.state == 'dead': continue
            if t.state == 'tent' and t.last_f != f: continue
            if t.miss > p['max_age']: continue
            keep.append(t)
        self.tracks = keep
        return self.output(f)

    def _merge(self, k, t, f):
        old_k = k.id
        if self.p['merge_policy'] == 'new_id': k.id = self._new_id()
        self.events.append(dict(type='merge', frame=t.merge_first, confirm=f, parents=sorted([old_k, t.id]), child=k.id))
        t.state = 'dead'

    def output(self, f):
        return [dict(id=t.id, poly=t.poly, centroid=t.c, count=t.count, small=t.small, trail=list(t.trail))
                for t in self.tracks if t.state == 'conf' and t.last_f == f]


def per_frame_ids(clusters):
    """Baseline without a tracker: label clusters C1..Ck by count each frame (what the old overlay showed)."""
    order = sorted(range(len(clusters)), key=lambda i: -clusters[i]['count'])
    out = []
    for k, i in enumerate(order, 1):
        c = dict(clusters[i]); c['id'] = k; out.append(c)
    return out
