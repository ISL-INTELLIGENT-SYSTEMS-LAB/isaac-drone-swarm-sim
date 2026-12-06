"""Re-score the current pipeline (E3 strict_peel + T2 tracker, calibrated count) against GT v2.

  python rescore_gt_v2.py --render-root <render> --maps-root <maps> --gt-root <gt_v2> --old-results <vipl21 results dir> --out <json>

Same U-Net maps, same E3 / tracker settings and count scale as run_eval.py (read from <old-results>/summary_meta.json).
Old-GT numbers are recomputed here with gt_io.py so both columns come from one run.
"""
import os, sys, json, argparse
import numpy as np
from shapely.ops import unary_union
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from gt_io import load_gt_dir, prf, _poly, poly_iou_mat, greedy_match, load_lineage
from evaluate import run_e3, run_tracker, cluster_scores, id_switches, lineage_match, drone_labels, tracker_events_vs_scripted


def load_v2(gt):
    C = {}; D = {}
    for l in open(os.path.join(gt, 'clusters.jsonl')):
        r = json.loads(l); C[r['frame']] = r
    for l in open(os.path.join(gt, 'drones.jsonl')):
        r = json.loads(l); D[r['frame']] = r
    return C, D, json.load(open(os.path.join(gt, 'lineage.json')))


def v2_frame(pred, Cf, thr=0.3):
    """Scored GT = clusters with >= 3 member drones (>= 1 visible px each). An unmatched prediction is ignored (not FP)
    when it overlaps a 1-2 drone cluster / unresolved-drone region with IoU >= thr or lies >= 50% inside them."""
    P = [_poly(c['poly']) for c in pred]
    sc = [c for c in Cf['clusters'] if c['scored']]
    G = [_poly(np.array(c['hull_px'])) for c in sc]
    pairs = greedy_match(poly_iou_mat(P, G), thr); up = {i for i, _ in pairs}
    ign = [_poly(np.array(p)) for p in Cf['ignore_regions'] if len(p) >= 3]
    U = unary_union(ign) if ign else None; fp = ig = 0
    MI = poly_iou_mat(P, ign) if ign else np.zeros((len(P), 0))
    for i in range(len(P)):
        if i in up: continue
        if (MI.shape[1] and MI[i].max() >= thr) or (U is not None and P[i].area > 0 and P[i].intersection(U).area >= 0.5 * P[i].area): ig += 1; continue
        fp += 1
    return len(pairs), fp, len(G) - len(pairs), ig


def v2_clusters(out, C, frames):
    TP = FP = FN = IG = 0
    for f in frames:
        tp, fp, fn, ig = v2_frame([c for c in out[f] if not c.get('small')], C[f]); TP += tp; FP += fp; FN += fn; IG += ig
    P, R, F = prf(TP, TP + FP, TP + FN)
    return dict(P=P, R=R, F1=F, tp=TP, fp=FP, fn=FN, ignored=IG)


def v2_idsw(out, C, frames, thr=0.3):
    T = {f: [dict(cid=c['cluster_id'], poly=np.array(c['hull_px']), n_visible=c['n_members']) for c in C[f]['clusters'] if c['scored']] for f in frames}
    return id_switches(out, T, frames, thr)


def v2_events(trk, lin, tol):
    gt = [e for e in lin['events'] if e['event'] in ('split', 'merge') and not e.get('occlusion_driven')]
    used = set(); res = []
    for e in gt:
        best = None
        for k, t in enumerate(trk):
            if k in used or t['type'] != e['event']: continue
            d = t['frame'] - e['frame']
            if abs(d) <= tol and (best is None or abs(d) < abs(best[0])): best = (d, k)
        if best: used.add(best[1])
        res.append(dict(type=e['event'], gt_frame=e['frame'], tracker_frame=None if not best else trk[best[1]]['frame'], delta=None if not best else best[0]))
    found = [r for r in res if r['delta'] is not None]
    # tracker splits left over that sit within tol of a GT peel-off (1-2 drone child) are not false events
    peels = [e for e in lin['events'] if e['event'] == 'peel' and not e.get('occlusion_driven')]; pu = set(); n_peel = 0
    for k, t in enumerate(trk):
        if k in used or t['type'] != 'split': continue
        j = next((j for j, e in enumerate(peels) if j not in pu and abs(t['frame'] - e['frame']) <= tol), None)
        if j is not None: pu.add(j); n_peel += 1
    return dict(gt=len(gt), found=len(found), tracker_total=len(trk), tracker_matched_peel=n_peel, gt_peel=len(peels),
                tracker_unmatched=len(trk) - len(used) - n_peel,
                mean_abs_delta=float(np.mean([abs(r['delta']) for r in found])) if found else None, rows=res)


def main():
    ap = argparse.ArgumentParser()
    for k in ('render-root', 'maps-root', 'gt-root', 'old-results', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--seqs', default='demo_path_clear_split,vipl19_lowup_split3,vipl19_oblique_splitmerge,vipl19_far_a_splitmerge,vipl19_field_b_split5,vipl19_orig_drastic_split')
    a = ap.parse_args()
    sm = json.load(open(os.path.join(a.old_results, 'summary_meta.json'))); peel = sm['peel_cfg']
    scale = sm['calibration'][sm['calibration']['chosen']]['scale']; assert sm['calibration']['chosen'] == 'raw'
    out_all = dict(peel_cfg=peel, count_scale=scale, seqs={})
    for s in a.seqs.split(','):
        cam = os.path.join(a.render_root, s, 'cam0'); G1 = load_gt_dir(cam); frames = sorted(G1)
        C, D, lin = load_v2(os.path.join(a.gt_root, s))
        z = np.load(os.path.join(a.maps_root, s, 'maps_unet.npz')); occ, den = z['occ'], z['den']
        e3p, _ = run_e3(occ, den, frames, peel)
        out, trk, _ = run_tracker(e3p, frames, small_move=peel['small_move'], small_confirm=peel['small_confirm'])
        R = dict(seq=s)
        # clusters
        o1 = cluster_scores(out, G1, frames)['all 1-120']
        R['cluster_old'] = {k: o1[k] for k in ('P', 'R', 'F1', 'tp', 'fp', 'fn')}
        R['cluster_v2'] = v2_clusters(out, C, frames)
        # ids
        from gt_io import load_gt_tracks
        R['idsw_old'] = id_switches(out, load_gt_tracks(cam), frames); R['idsw_v2'] = v2_idsw(out, C, frames)
        # events
        lin1 = load_lineage(cam)
        R['events_old_lineage_tol8'] = lineage_match(trk, lin1, 8)
        R['events_v2_tol5'] = v2_events(trk, lin, 5); R['events_v2_tol8'] = v2_events(trk, lin, 8)
        meta = json.load(open(os.path.join(a.render_root, s, 'meta.json')))
        ev = [e for e in meta.get('events', []) if e['type'] in ('split', 'merge')]
        labels = {f: drone_labels(out[f], G1[f]) for f in frames}
        m, _ = tracker_events_vs_scripted(trk, labels, ev)
        R['scripted'] = [dict(type=x['type'], scripted=x['scripted_frame'], size=x['size'], image_frame=x['image_frame'], status=x['status'], support=x.get('support'),
                              tracker=mm['tracker_frame'], lag_vs_scripted=None if mm['tracker_frame'] is None else mm['tracker_frame'] - x['scripted_frame'],
                              lag_vs_image=None if (mm['tracker_frame'] is None or x['image_frame'] is None) else mm['tracker_frame'] - x['image_frame'])
                         for x, mm in zip(lin['scripted_vs_image'], m)]
        # counts
        pc = np.array([float(den[f - 1].astype(np.float32).sum()) * scale for f in frames])
        g_old = np.array([len(G1[f]['boxes']) for f in frames])
        g1 = np.array([sum(d['vis_px'] >= 1 for d in D[f]['drones']) for f in frames])
        g4 = np.array([sum(d['state'] == 'visible' for d in D[f]['drones']) for f in frames])
        band = np.where(pc > g1, pc - g1, np.where(pc < g4, pc - g4, 0.0))
        R['count'] = dict(old_ratio=float(pc.sum() / g_old.sum()), old_mae=float(np.abs(pc - g_old).mean()),
                          v2_ratio_vis1=float(pc.sum() / g1.sum()), v2_ratio_vis4=float(pc.sum() / g4.sum()),
                          v2_band_mae=float(np.abs(band).mean()), v2_frac_frames_in_band=float((band == 0).mean()),
                          mean_gt_old=float(g_old.mean()), mean_vis1=float(g1.mean()), mean_vis4=float(g4.mean()), mean_pred=float(pc.mean()))
        out_all['seqs'][s] = R
        print(s, json.dumps({k: R[k] for k in ('cluster_old', 'cluster_v2', 'idsw_old', 'idsw_v2', 'count')}), flush=True)
        print('  events old', R['events_old_lineage_tol8'], 'v2 tol5', {k: v for k, v in R['events_v2_tol5'].items() if k != 'rows'}, flush=True)
        for x in R['scripted']: print('  ', x, flush=True)
    json.dump(out_all, open(a.out, 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (None if x is None else float(x)))


if __name__ == '__main__':
    main()
