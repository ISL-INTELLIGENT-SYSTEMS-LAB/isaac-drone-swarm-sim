"""Evaluate E3 (+ T2 tracker) on rendered sequences from saved U-Net maps.

  python run_eval.py --render-root <render> --maps-root <maps> --out <out> --seqs a,b,c [--tune-seq demo_path_clear_split]

maps: <maps-root>/<seq>/maps_unet.npz (written by infer.py) and optional <seq>/maps_unet_speed.json.
Three outputs are scored per sequence:
  before   : E3 strict, per-frame labels (no tracker)
  t2       : E3 strict + T2 tracker
  t2_peel  : E3 strict_peel + T2 tracker (small peel-offs near the swarm)
Count calibration: one scale per count method fitted on the ODD frames of --tune-seq, applied unchanged to all.
"""
import os, json, argparse
import numpy as np
from gt_io import load_gt_dir, load_gt_tracks, load_lineage, gt_box_labels, PHASES
from e3 import E3_PRESETS
from tracker import per_frame_ids, DEFAULTS
from evaluate import (run_e3, run_tracker, drone_labels, cluster_scores, small_hits, condition_events,
                      tracker_events_vs_scripted, lineage_match, id_switches, count_table, count_summary)


def jdump(o, p): json.dump(o, open(p, 'w'), indent=1, default=lambda x: None if x is None else (x.tolist() if hasattr(x, 'tolist') else float(x)))


def eval_seq(seq_dir, maps_dir, peel_cfg):
    cam = os.path.join(seq_dir, 'cam0'); G = load_gt_dir(cam); frames = sorted(G); even = [f for f in frames if f % 2 == 0]
    meta = json.load(open(os.path.join(seq_dir, 'meta.json'))); gtt = load_gt_tracks(cam); lin = load_lineage(cam)
    z = np.load(os.path.join(maps_dir, 'maps_unet.npz')); occ, den = z['occ'], z['den']
    spp = os.path.join(maps_dir, 'maps_unet_speed.json'); infer = json.load(open(spp)) if os.path.exists(spp) else None
    ev = [e for e in meta.get('events', []) if e['type'] in ('split', 'merge')]
    R = dict(seq=os.path.basename(seq_dir), view=meta.get('cam_view') or meta.get('view'), n_drones=meta.get('n_drones'))
    e3s, ms_s = run_e3(occ, den, frames, E3_PRESETS['strict'])
    e3p, ms_p = run_e3(occ, den, frames, peel_cfg)
    outs = {'before': {f: per_frame_ids(e3s[f]) for f in frames}}
    outs['t2'], ev_t2, ms_t2 = run_tracker(e3s, frames)
    outs['t2_peel'], ev_tp, ms_tp = run_tracker(e3p, frames, small_move=peel_cfg['small_move'], small_confirm=peel_cfg['small_confirm'])
    R['cluster'] = {k: dict(all=cluster_scores(o, G, frames), even=cluster_scores(o, G, even)) for k, o in outs.items()}
    R['small'] = {k: dict(all=small_hits(o, G, frames), even=small_hits(o, G, even)) for k, o in outs.items()}
    labels = {k: {f: drone_labels(o[f], G[f]) for f in frames} for k, o in outs.items()}
    orc = condition_events({f: gt_box_labels(G, f, 3) for f in frames}, ev, frames)
    cond = {k: condition_events(labels[k], ev, frames) for k in outs}
    tev = {}
    for k, te in (('t2', ev_t2), ('t2_peel', ev_tp)):
        m, n_used = tracker_events_vs_scripted(te, labels[k], ev)
        tev[k] = dict(matched=m, n_split=sum(e['type'] == 'split' for e in te), n_merge=sum(e['type'] == 'merge' for e in te),
                      n_matched=n_used, events=te)
    R['events'] = []
    for i, e in enumerate(ev):
        R['events'].append(dict(type=e['type'], scripted=orc[i]['scripted'], size=orc[i]['size'], oracle=orc[i]['detected_at'],
                                before_cond=cond['before'][i]['detected_at'], t2_cond=cond['t2'][i]['detected_at'],
                                t2_peel_cond=cond['t2_peel'][i]['detected_at'],
                                t2_event=tev['t2']['matched'][i]['tracker_frame'], t2_peel_event=tev['t2_peel']['matched'][i]['tracker_frame'],
                                t2_peel_event_confirm=tev['t2_peel']['matched'][i]['tracker_confirm']))
    R['tracker_events'] = {k: {kk: v for kk, v in d.items() if kk != 'matched'} for k, d in tev.items()}
    if lin:
        R['gt_lineage_events'] = [(e['event'], e['frame']) for e in lin['events'] if e['event'] in ('split', 'merge')]
        R['lineage_match'] = {k: lineage_match(tev[k]['events'], lin) for k in tev}
    if gtt: R['id'] = {k: id_switches(o, gtt, frames) for k, o in outs.items()}
    R['count_rows'] = count_table(occ, den, G, frames, e3p)
    R['speed'] = dict(e3_strict_ms=ms_s, e3_peel_ms=ms_p, tracker_ms=ms_t2, tracker_peel_ms=ms_tp, infer=infer)
    if infer:
        R['speed']['pipeline_fps'] = 1000.0 / (infer['infer_ms'] + ms_p + ms_tp)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render-root', required=True); ap.add_argument('--maps-root', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seqs', required=True); ap.add_argument('--tune-seq', default='demo_path_clear_split')
    ap.add_argument('--peel-json', default='', help='sweep_peel.py output; its best row overrides strict_peel small_* values')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    peel = dict(E3_PRESETS['strict_peel']); peel.setdefault('small_move', DEFAULTS['small_move']); peel.setdefault('small_confirm', DEFAULTS['small_confirm'])
    if a.peel_json:
        b = json.load(open(a.peel_json))['best']
        for k in ('small_area', 'small_mc', 'small_near', 'small_move', 'small_confirm'): peel[k] = b[k]
    print('strict_peel', peel, flush=True)
    seqs = [s.strip() for s in a.seqs.split(',') if s.strip()]; res = {}
    for s in seqs:
        print('===', s, flush=True)
        R = eval_seq(os.path.join(a.render_root, s), os.path.join(a.maps_root, s), peel); R['peel_cfg'] = peel; res[s] = R
        c = R['cluster']
        print('  F1 before/t2/t2_peel', [round(c[k]['all']['all 1-120']['F1'], 3) for k in c], 'small', R['small']['t2_peel']['all'],
              'idsw', {k: v['id_switches'] for k, v in R.get('id', {}).items()}, flush=True)
        for e in R['events']: print('  ', e, flush=True)
    # count calibration on odd frames of the tune sequence
    cal = {}
    if a.tune_seq in res:
        rows = res[a.tune_seq]['count_rows']; odd = [f for f in rows if f % 2]
        for key in ('raw', 'in_mask', 'in_clusters'):
            s = sum(rows[f]['gt'] for f in odd) / max(sum(rows[f][key] for f in odd), 1e-9)
            mae = float(np.mean([abs(rows[f][key] * s - rows[f]['gt']) for f in odd]))
            cal[key] = dict(scale=float(s), odd_mae_after=mae, odd_mae_before=float(np.mean([abs(rows[f][key] - rows[f]['gt']) for f in odd])))
        best = min(cal, key=lambda k: cal[k]['odd_mae_after']); cal['chosen'] = best
        print('calibration', cal, flush=True)
    for s, R in res.items():
        rows = R['count_rows']; fr = sorted(rows)
        R['count'] = {key: count_summary(rows, fr, key) for key in ('raw', 'in_mask', 'in_clusters')}
        if cal:
            R['count']['calibrated'] = dict(method=cal['chosen'], scale=cal[cal['chosen']]['scale'],
                                            all=count_summary(rows, fr, cal['chosen'], cal[cal['chosen']]['scale']))
            if s == a.tune_seq:
                ev_ = [f for f in fr if f % 2 == 0]
                R['count']['calibrated_even_only'] = count_summary(rows, ev_, cal['chosen'], cal[cal['chosen']]['scale'])
                R['count']['raw_even_only'] = count_summary(rows, ev_, 'raw')
        R['count_rows'] = {str(k): v for k, v in rows.items()}
        os.makedirs(os.path.join(a.out, s), exist_ok=True); jdump(R, os.path.join(a.out, s, 'results.json'))
    jdump(dict(calibration=cal, peel_cfg=peel, tracker_defaults=DEFAULTS, seqs=list(res)), os.path.join(a.out, 'summary_meta.json'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
