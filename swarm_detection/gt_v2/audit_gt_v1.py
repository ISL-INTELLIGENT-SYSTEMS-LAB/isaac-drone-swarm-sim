"""Audit of the exported (v1) GT: projected centre vs instance-mask centroid, why in-frame drones have 0 px,
and how many v1 GT cluster members have 0 visible px.

  python audit_gt_v1.py --render-root <render> --out <dir>
"""
import json, os, sys, argparse, numpy as np, cv2
_ap = argparse.ArgumentParser(); _ap.add_argument('--render-root', required=True); _ap.add_argument('--out', required=True)
_a = _ap.parse_args(); R = _a.render_root; OUT = _a.out
SEQS = ['demo_path_clear_split','vipl19_lowup_split3','vipl19_oblique_splitmerge','vipl19_far_a_splitmerge','vipl19_field_b_split5','vipl19_orig_drastic_split']
os.makedirs(OUT, exist_ok=True); rep = {}
for s in SEQS:
    cam = os.path.join(R, s, 'cam0'); lines = open(os.path.join(cam, 'frames.jsonl')).readlines()
    off = []; bbmis = 0; nbb = 0; idmis = 0; zero_unexpl = 0; zero_scene = 0; zero_drone = 0; zero_tot = 0; pxmis = 0
    diff_on = []; diff_off = []
    for fi, L in enumerate(lines):
        r = json.loads(L); f = r['frame']
        m = cv2.imread(os.path.join(cam, r['mask']), cv2.IMREAD_UNCHANGED).astype(np.int64)
        ids = m.ravel(); cnt = np.bincount(ids, minlength=4000)
        ys, xs = np.nonzero(m); v = m[ys, xs]
        sx = np.bincount(v, xs, minlength=4000); sy = np.bincount(v, ys, minlength=4000)
        if f % 20 == 0:
            a = cv2.imread(os.path.join(cam, r['rgb'])).astype(np.int16); b = cv2.imread(os.path.join(cam, r['rgb_clean'])).astype(np.int16)
            dd = np.abs(a - b).max(2); diff_on.append(float(dd[m > 0].mean()) if (m > 0).any() else 0); diff_off.append(float(dd[m == 0].mean()))
        for d in r['drones']:
            i = d['id']; mp = d.get('mask_px') or 0
            if int(cnt[i]) != mp: pxmis += 1
            if not d.get('in_image'): continue
            if mp == 0:
                zero_tot += 1
                if d.get('occluded_by_scene'): zero_scene += 1
                elif d.get('occluded_by') is not None: zero_drone += 1
                else: zero_unexpl += 1
                continue
            if mp >= 6:
                c = np.array([sx[i] / cnt[i], sy[i] / cnt[i]]); off.append(c - np.array(d['center_px']))  # both in pixel-index coordinates
    off = np.array(off)
    rep[s] = dict(mask_px_mismatch=pxmis, offset_mean=off.mean(0).round(3).tolist(), offset_median=np.median(off, 0).round(3).tolist(),
                  offset_abs_p95=np.percentile(np.abs(off), 95, 0).round(2).tolist(), n_offset=len(off),
                  in_image_zero_px=zero_tot, zero_by_scene=zero_scene, zero_by_drone=zero_drone, zero_unexplained=zero_unexpl,
                  rgb_vs_clean_diff_on_mask=float(np.mean(diff_on)), off_mask=float(np.mean(diff_off)))
    # old GT clusters: hidden members, eps
    hid = mem = 0; eps = []
    G = {json.loads(L)['frame']: {d['id']: d for d in json.loads(L)['drones']} for L in lines}
    for L in open(os.path.join(cam, 'clusters.jsonl')):
        q = json.loads(L); eps.append(q['rule']['eps_px'])
        for c in q['clusters']:
            for i in c['ids']:
                mem += 1; hid += (G[q['frame']][i].get('mask_px') or 0) == 0
    rep[s].update(old_cluster_members=mem, old_cluster_members_zero_px=hid, old_eps_px_range=[min(eps), max(eps)])
    print(s, json.dumps(rep[s]), flush=True)
json.dump(rep, open(os.path.join(OUT, 'audit_v1.json'), 'w'), indent=1)
