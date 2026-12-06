"""Collect run_eval.py results into results/summary.json and print the README tables (markdown)."""
import os, json, argparse

ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seqs', required=True); a = ap.parse_args()
meta = json.load(open(os.path.join(a.results, 'summary_meta.json'))); rows = []
for s in a.seqs.split(','):
    R = json.load(open(os.path.join(a.results, s, 'results.json'))); c = R['cluster']; ev = R['events']
    F = lambda k, w='all': c[k][w]['all 1-120']['F1']
    n = lambda key: sum(e[key] is not None for e in ev)
    rows.append(dict(seq=s, view=R['view'], n_events=len(ev),
                     F1=dict(before=F('before'), t2=F('t2'), t2_peel=F('t2_peel')),
                     F1_even=dict(before=F('before', 'even'), t2=F('t2', 'even'), t2_peel=F('t2_peel', 'even')),
                     id_switches={k: v['id_switches'] for k, v in R['id'].items()},
                     events_condition=dict(oracle=n('oracle'), before=n('before_cond'), t2=n('t2_cond'), t2_peel=n('t2_peel_cond')),
                     events_tracker=dict(t2=n('t2_event'), t2_peel=n('t2_peel_event')),
                     tracker_events_total={k: dict(split=v['n_split'], merge=v['n_merge']) for k, v in R['tracker_events'].items()},
                     lineage_match=R.get('lineage_match'), small=R['small']['t2_peel'],
                     count=dict(raw_ratio=R['count']['raw']['all 1-120']['ratio'], raw_mae=R['count']['raw']['all 1-120']['mae'],
                                cal_ratio=R['count']['calibrated']['all']['all 1-120']['ratio'], cal_mae=R['count']['calibrated']['all']['all 1-120']['mae']),
                     speed=R['speed'], events=ev))
json.dump(dict(calibration=meta['calibration'], peel_cfg=meta['peel_cfg'], tracker=meta['tracker_defaults'], rows=rows),
          open(a.out, 'w'), indent=1)
f3 = lambda x: f'{x:.3f}'
print('| Sequence | Cluster F1 (before / T2 / T2+peel) | ID switches (before / T2 / T2+peel) | Scripted events found: oracle / before / T2+peel | Split/merge events emitted by T2+peel and matched to the script | Small peel-off tracks shown (hit / miss) | Count ratio raw -> calibrated (MAE) | Pipeline FPS |')
print('|---|---|---|---|---|---|---|---|')
for r in rows:
    i = r['id_switches']; e = r['events_condition']; k = r['count']
    print(f"| {r['seq']} | {f3(r['F1']['before'])} / {f3(r['F1']['t2'])} / {f3(r['F1']['t2_peel'])} | {i['before']} / {i['t2']} / {i['t2_peel']} | "
          f"{e['oracle']} / {e['before']} / {e['t2_peel']} of {r['n_events']} | {r['events_tracker']['t2_peel']} of {r['n_events']} | "
          f"{r['small']['all']['small_hit']} / {r['small']['all']['small_miss']} | {k['raw_ratio']:.2f} -> {k['cal_ratio']:.2f} ({k['raw_mae']:.0f} -> {k['cal_mae']:.0f}) | {r['speed']['pipeline_fps']:.1f} |")
print()
print('| Sequence | Event | Scripted frame | GT oracle | Before (E3, per frame) | T2+peel event (born / confirmed) |')
print('|---|---|---|---|---|---|')
for r in rows:
    for e in r['events']:
        t = f"{e['t2_peel_event']} / {e['t2_peel_event_confirm']}" if e['t2_peel_event'] is not None else 'not found'
        print(f"| {r['seq']} | {e['type']} ({e['size']} drones) | {e['scripted']} | {e['oracle'] if e['oracle'] is not None else '-'} | {e['before_cond'] if e['before_cond'] is not None else 'not found'} | {t} |")
