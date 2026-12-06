"""Visual check of GT v2 (and the exported v1 GT side by side).

  python overlay_gt_v2.py --seq-dir <render>/<seq> --gt <gt_v2>/<seq> --out-dir <dir> [--ffmpeg ffmpeg] [--video] [--stills 60,100]

Left: exported v1 GT (persistent clusters from clusters_gt.jsonl, all member drones; red = member with 0 visible px).
Right: GT v2. Drones: green visible (>=4 px), yellow ignore (1-3 px), red X occluded by scene, magenta occluded by
another drone, cyan unresolved (0 px, nothing in front). Cluster hulls coloured by persistent id; grey = 1-2 drone
cluster / ignore region. A banner shows image-space split/merge events for 8 frames.
"""
import os, json, argparse, subprocess
import numpy as np, cv2

COL = dict(visible=(60, 220, 60), ignore=(0, 220, 255), occluded_scene=(40, 40, 255), occluded_drone=(255, 60, 255), unresolved=(255, 230, 0))


def idcol(k):
    rng = np.random.RandomState(int(k) * 7919 + 3); c = rng.randint(60, 256, 3); return tuple(int(x) for x in c)


def put(img, txt, org, sc=0.55, col=(255, 255, 255), th=1):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)


def mark(img, d):
    st = d['state']; c = COL.get(st)
    if c is None: return
    x, y = (d['c'] if 'c' in d else d['proj_px'])
    p = (int(round(x)), int(round(y)))
    if st == 'occluded_scene':
        cv2.drawMarker(img, p, c, cv2.MARKER_TILTED_CROSS, 6, 1)
    elif st in ('visible', 'ignore') and 'bbox' in d:
        b = d['bbox']; cv2.rectangle(img, (b[0] - 1, b[1] - 1), (b[2] + 1, b[3] + 1), c, 1)
    else:
        cv2.circle(img, p, 2, c, -1)


def draw_v2(img, F, C, banner):
    for d in F['drones']: mark(img, d)
    for poly in C['ignore_regions']:
        cv2.polylines(img, [np.round(np.array(poly)).astype(np.int32)], True, (150, 150, 150), 1, cv2.LINE_AA)
    nsc = 0
    for c in C['clusters']:
        P = np.round(np.array(c['hull_px'])).astype(np.int32)
        if not c['scored']: continue
        nsc += 1; col = idcol(c['cluster_id'])
        cv2.polylines(img, [P], True, col, 2, cv2.LINE_AA)
        x, y = P[:, 0].min(), P[:, 1].min()
        put(img, f"G{c['cluster_id']} n={c['n_members']} ({c['n_visible']}v)", (int(x), int(max(y - 6, 14))), 0.5, col)
    nv = sum(d['state'] == 'visible' for d in F['drones']); ni = sum(d['state'] == 'ignore' for d in F['drones'])
    no = sum(d['state'] in ('occluded_scene', 'occluded_drone') for d in F['drones']); nu = sum(d['state'] == 'unresolved' for d in F['drones'])
    put(img, f"GT v2  f{F['frame']:03d}  visible {nv}  ignore {ni}  occluded {no}  unresolved {nu}  clusters {nsc}", (10, 24), 0.6)
    y = 46
    for k, c in (('visible >=4px', 'visible'), ('ignore 1-3px', 'ignore'), ('occluded scene', 'occluded_scene'), ('occluded drone', 'occluded_drone'), ('unresolved 0px', 'unresolved')):
        put(img, k, (10, y), 0.45, COL[c]); y += 18
    for i, b in enumerate(banner): put(img, b, (10, 700 - 24 * i), 0.7, (0, 255, 255), 2)


def draw_v1(img, G1, T1, f):
    dr = G1['drones']
    for c in T1:
        col = idcol(c['cluster_id']); P = np.round(np.array(c['polygon_px'])).astype(np.int32)
        if len(P) >= 3: cv2.polylines(img, [P], True, col, 2, cv2.LINE_AA)
        for i in c['member_ids']:
            d = dr.get(i)
            if d is None: continue
            x, y = d['center_px']; p = (int(round(x)), int(round(y)))
            if (d.get('mask_px') or 0) == 0: cv2.drawMarker(img, p, (40, 40, 255), cv2.MARKER_TILTED_CROSS, 6, 1)
            else: cv2.circle(img, p, 1, (60, 220, 60), -1)
        if len(P): put(img, f"C{c['cluster_id']} n={c['count']}", (int(P[:, 0].min()), int(max(P[:, 1].min() - 6, 14))), 0.5, col)
    nz = sum(1 for d in dr.values() if d.get('in_image') and (d.get('mask_px') or 0) == 0)
    put(img, f"exported GT v1  f{f:03d}  clusters {len(T1)}  members with 0 visible px (red x): {nz}", (10, 24), 0.6)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq-dir', required=True); ap.add_argument('--gt', required=True); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--ffmpeg', default='ffmpeg'); ap.add_argument('--video', action='store_true'); ap.add_argument('--stills', default='')
    ap.add_argument('--sheet', action='store_true'); ap.add_argument('--scale', type=float, default=0.75)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    seq = os.path.basename(a.seq_dir.rstrip('/\\')); cam = os.path.join(a.seq_dir, 'cam0')
    V1 = {json.loads(l)['frame']: json.loads(l) for l in open(os.path.join(cam, 'frames.jsonl'))}
    for f in V1: V1[f]['drones'] = {d['id']: d for d in V1[f]['drones']}
    T1 = {}
    for l in open(os.path.join(cam, 'clusters_gt.jsonl')):
        r = json.loads(l); T1[r['frame']] = r['clusters']
    F2 = {json.loads(l)['frame']: json.loads(l) for l in open(os.path.join(a.gt, 'drones.jsonl'))}
    C2 = {json.loads(l)['frame']: json.loads(l) for l in open(os.path.join(a.gt, 'clusters.jsonl'))}
    lin = json.load(open(os.path.join(a.gt, 'lineage.json')))
    evs = [e for e in lin['events'] if e['event'] in ('split', 'merge', 'peel')]
    frames = sorted(F2)

    def render(f):
        img = cv2.imread(os.path.join(cam, V1[f]['rgb'])); L = img.copy(); Rr = img.copy()
        draw_v1(L, V1[f], T1.get(f, []), f)
        ban = []
        for e in evs:
            if e['frame'] <= f < e['frame'] + 8:
                if e['event'] == 'merge': ban.append(f"MERGE f{e['frame']}: G{'+G'.join(map(str, e['parents']))} -> G{e['child']}")
                else: ban.append(f"{e['event'].upper()} f{e['frame']}: G{e['parent']} -> " + ' + '.join(f"G{k}({v})" for k, v in e['child_sizes'].items()))
                if e.get('occlusion_driven'): ban[-1] += '  [occlusion, not scored]'
        draw_v2(Rr, F2[f], C2[f], ban[-3:])
        sbs = np.concatenate([L, np.full((720, 6, 3), 255, np.uint8), Rr], 1)
        return sbs, Rr
    if a.stills:
        for f in [int(x) for x in a.stills.split(',')]:
            sbs, r = render(f)
            cv2.imwrite(os.path.join(a.out_dir, f'gt_sbs_{seq}_f{f:03d}.jpg'), sbs, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if a.sheet:
        pick = list(range(10, 121, 10)); tiles = []
        for f in pick:
            _, r = render(f); tiles.append(cv2.resize(r, (640, 360), interpolation=cv2.INTER_AREA))
        rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, 12, 3)]
        cv2.imwrite(os.path.join(a.out_dir, f'gt_v2_sheet_{seq}.jpg'), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if a.video:
        w = int(round(2566 * a.scale / 2) * 2); h = int(round(720 * a.scale / 2) * 2)
        out = os.path.join(a.out_dir, f'gt_sbs_{seq}.mp4')
        p = subprocess.Popen([a.ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', '10', '-i', '-',
                              '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out], stdin=subprocess.PIPE)
        for f in frames:
            sbs, _ = render(f); p.stdin.write(cv2.resize(sbs, (w, h), interpolation=cv2.INTER_AREA).tobytes())
        p.stdin.close(); p.wait(); print('wrote', out, round(os.path.getsize(out) / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
