"""Markdown tables from rescore_gt_v2.py output: python make_tables_gt_v2.py <rescore_v2.json> <out.md>"""
import sys, json
d = json.load(open(sys.argv[1])); L = []
f3 = lambda x: '-' if x is None else f'{x:.3f}'
L.append('| Sequence | Cluster F1 old GT -> v2 (P / R v2) | ID switches old -> v2 | Events found, old lineage (tol 8) | Events found, v2 image-space (tol 5), mean abs lag | Tracker events with no GT match old -> v2 | Count ratio vs >=1 px drones | Count ratio vs >=4 px drones | Frames with count inside [>=4 px, >=1 px] |')
L.append('|---|---|---|---|---|---|---|---|---|')
for s, R in d['seqs'].items():
    co, cv = R['cluster_old'], R['cluster_v2']; eo = R['events_old_lineage_tol8']; ev = R['events_v2_tol5']; c = R['count']
    og = sum(v['gt'] for v in eo.values()); of = sum(v['found'] for v in eo.values()); ou = sum(v['tracker_unmatched'] for v in eo.values())
    L.append(f"| {s} | {co['F1']:.3f} -> {cv['F1']:.3f} ({cv['P']:.3f} / {cv['R']:.3f}) | {R['idsw_old']['id_switches']} -> {R['idsw_v2']['id_switches']} | {of} of {og} | "
             f"{ev['found']} of {ev['gt']}, {f3(ev['mean_abs_delta'])} fr | {ou} -> {ev['tracker_unmatched']} | {c['v2_ratio_vis1']:.2f} | {c['v2_ratio_vis4']:.2f} | {100 * c['v2_frac_frames_in_band']:.0f}% |")
L.append('')
L.append('| Sequence | Scripted 3D event | Drones | Scripted frame | Image-space frame (v2) | Status | T2 event frame | T2 lag vs scripted | T2 lag vs image |')
L.append('|---|---|---|---|---|---|---|---|---|')
for s, R in d['seqs'].items():
    for x in R['scripted']:
        g = lambda v: '-' if v is None else str(v)
        L.append(f"| {s} | {x['type']} | {x['size']} | {x['scripted']} | {g(x['image_frame'])} | {x['status']} | {g(x['tracker'])} | {g(x['lag_vs_scripted'])} | {g(x['lag_vs_image'])} |")
open(sys.argv[2], 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
