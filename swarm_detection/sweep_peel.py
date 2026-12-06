"""Pick the small peel-off settings (strict_peel) on the ODD frames of the tuning sequence only.
Objective: keep odd-frame cluster F1 within 0.005 of strict+T2, then maximise small_hit - 3 * small_miss
(small_miss = a shown small cluster with no GT drone in it, e.g. a tree top). Exploratory: one sequence."""
import os, sys, json, argparse, itertools
import numpy as np
from gt_io import load_gt_dir
from e3 import E3_PRESETS, extract
from evaluate import run_e3, run_tracker, cluster_scores, small_hits

ap = argparse.ArgumentParser()
ap.add_argument('--seq-dir', required=True); ap.add_argument('--maps', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
G = load_gt_dir(os.path.join(a.seq_dir, 'cam0')); frames = sorted(G); odd = [f for f in frames if f % 2]
z = np.load(a.maps); occ, den = z['occ'], z['den']
perm = dict(E3_PRESETS['strict']); perm.update(small_area=8, small_mc=0.2, small_peak=0.025, small_near=1e9)
cand, _ = run_e3(occ, den, frames, perm)
ref_out, _, _ = run_tracker({f: [c for c in cand[f] if not c['small']] for f in frames}, frames)
ref = cluster_scores(ref_out, G, odd)['all 1-120']; print('strict+T2 odd', ref, flush=True)
rows = []
for area, mc, near, move, conf in itertools.product((8, 16, 30, 60, 100), (0.2, 0.5, 1.0), (40, 80, 120, 200), (0.0, 4.0, 8.0), (2, 3)):
    e3f = {f: [c for c in cand[f] if not c['small'] or (c['area'] >= area and c['count'] >= mc and c['near_dist'] <= near)] for f in frames}
    out, ev, _ = run_tracker(e3f, frames, small_move=move, small_confirm=conf)
    cs = cluster_scores(out, G, odd)['all 1-120']; sh = small_hits(out, G, odd)
    rows.append(dict(small_area=area, small_mc=mc, small_near=near, small_move=move, small_confirm=conf,
                     F1=cs['F1'], P=cs['P'], R=cs['R'], fp=cs['fp'], **sh, obj=sh['small_hit'] - 3 * sh['small_miss']))
ok = [r for r in rows if r['F1'] >= ref['F1'] - 0.005]
best = max(ok, key=lambda r: (r['obj'], r['small_area'], r['small_mc'], -r['small_near'], r['small_move'], r['small_confirm']))
print('best', best, flush=True)
json.dump(dict(note='odd frames of the tuning sequence only; exploratory', ref_strict_T2_odd=ref, best=best, grid=rows),
          open(a.out, 'w'), indent=1, default=float)
