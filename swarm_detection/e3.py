"""E3: cluster extraction from the D5 occupancy / density maps.

Positive pixels (occupancy >= t) are linked when within ~2*r px (dilate by r, 8-connected components).
Each component is a cluster: outline = convex hull of its positive pixels, count = integrated density
over the dilated component, centroid = density-weighted mean.

Presets
  legacy : original default (occ 0.5, 10 px link, >= 3 drones)
  strict : occ 0.6, peak density >= 0.025, >= 160 px area. Cuts tree hot-spot false clusters
           (picked on odd frames of demo_path_clear_split; exploratory)
  strict_peel : strict, plus small-blob candidates (below 160 px) kept only when they are close to a
           large cluster. The T2 tracker then shows them only after they persist and move
           (see tracker.py). Picked on odd frames of demo_path_clear_split (exploratory).
"""
import numpy as np, cv2

E3_PRESETS = {
    'legacy': dict(t=0.5, r=10, mc=3, min_peak=0.0, min_area=0),
    'strict': dict(t=0.6, r=10, mc=3, min_peak=0.025, min_area=160),
    # small_* values: best row of sweep_peel.py on odd frames of demo_path_clear_split (exploratory).
    # small_move / small_confirm are read by the T2 tracker for small tracks.
    'strict_peel': dict(t=0.6, r=10, mc=3, min_peak=0.025, min_area=160,
                        small_area=30, small_mc=1.0, small_peak=0.025, small_near=80,
                        small_move=4.0, small_confirm=2),
}
DEFAULT = 'strict'


def link_labels(mask, radius):
    m = mask.astype(np.uint8)
    if radius >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius) + 1, 2 * int(radius) + 1)); m = cv2.dilate(m, k)
    return cv2.connectedComponents(m, connectivity=8)


def _cluster(region, occ_reg, d, x0=0, y0=0):
    """region / occ_reg / d are crops whose top-left corner is (x0, y0) in the full image."""
    yy, xx = np.nonzero(occ_reg)
    if len(xx) < 1: return None
    xx = xx + x0; yy = yy + y0
    pts = np.concatenate([np.c_[xx, yy], np.c_[xx + 1, yy], np.c_[xx + 1, yy + 1], np.c_[xx, yy + 1]]).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) < 3: return None
    w = d[region].astype(np.float64); ys, xs = np.nonzero(region); ws = w.sum()
    cen = np.array([(xs * w).sum() / ws + 0.5 + x0, (ys * w).sum() / ws + 0.5 + y0]) if ws > 0 else np.array([xx.mean() + 0.5, yy.mean() + 0.5])
    return dict(poly=hull, centroid=cen, count=float(ws), area=int(len(xx)),
                peak=float(d[occ_reg].max()), small=False)


def extract(p, d, cfg):
    """p: occupancy prob HxW, d: density HxW. Returns list of cluster dicts (large first, then gated small)."""
    mask = p >= cfg['t']
    m = mask.astype(np.uint8)
    if cfg['r'] >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(cfg['r']) + 1, 2 * int(cfg['r']) + 1)); m = cv2.dilate(m, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big, cand = [], []
    has_small = 'small_area' in cfg
    for l in range(1, n):
        x0, y0, w, h = stats[l, :4]
        reg = lab[y0:y0 + h, x0:x0 + w] == l; occ_reg = reg & mask[y0:y0 + h, x0:x0 + w]
        c = _cluster(reg, occ_reg, d[y0:y0 + h, x0:x0 + w], x0, y0)
        if c is None: continue
        if c['count'] >= cfg['mc'] and c['peak'] >= cfg.get('min_peak', 0.0) and c['area'] >= cfg.get('min_area', 0):
            big.append(c)
        elif has_small and c['area'] >= cfg['small_area'] and c['count'] >= cfg['small_mc'] and c['peak'] >= cfg['small_peak']:
            c['small'] = True; cand.append(c)
    if not has_small or not big: return big
    out = list(big)
    for c in cand:  # proximity gate: centroid within small_near px of a large cluster outline
        dist = min(-cv2.pointPolygonTest(b['poly'].astype(np.float32).reshape(-1, 1, 2), (float(c['centroid'][0]), float(c['centroid'][1])), True) for b in big)
        if dist <= cfg['small_near']:
            c['near_dist'] = float(dist); out.append(c)
    return out


def count_in_mask(p, d, t=0.6, dil=5):
    """Integrated density restricted to (dilated) occupancy-positive pixels."""
    m = (p >= t).astype(np.uint8)
    if dil: m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1)))
    return float(d[m > 0].sum())
