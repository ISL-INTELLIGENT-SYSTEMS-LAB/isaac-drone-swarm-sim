"""Overlay video / stills for E3 + T2 on one sequence.

  python overlay.py --seq-dir <render>/<seq> --maps <maps>/<seq>/maps_unet.npz --out-dir <dir> --ffmpeg ffmpeg
         [--preset strict_peel] [--count-scale 0.869] [--stills 40,80,110] [--gif]

Writes tracker_<seq>.mp4 (1280x720), sbs_<seq>_fNNN.jpg (left: per-frame E3 labels, right: T2 ids) and,
with --gif, tracker_<seq>.gif (640 px wide) for the README.
"""
import os, json, shutil, subprocess, argparse
import numpy as np, cv2
from gt_io import load_gt_dir
from e3 import E3_PRESETS
from tracker import per_frame_ids
from evaluate import run_e3, run_tracker

FT = cv2.FONT_HERSHEY_SIMPLEX
PAL = [(80, 255, 80), (255, 170, 60), (80, 200, 255), (255, 90, 200), (60, 255, 255), (170, 120, 255), (255, 255, 90), (120, 255, 180), (90, 140, 255), (255, 130, 130)]


def col(i): return PAL[(i - 1) % len(PAL)]


def heat(rgb, p, d, t):
    hv = np.clip(cv2.GaussianBlur(d, (0, 0), 3) / 0.01, 0, 1); hv = np.maximum(hv, 0.6 * (p >= t))
    hm = cv2.applyColorMap((hv * 255).astype(np.uint8), cv2.COLORMAP_INFERNO); a = np.clip(hv * 1.2, 0, 0.7)[..., None]
    return (rgb * (1 - a) + hm * a).astype(np.uint8)


def label(img, txt, x, y, c, s=0.55):
    cv2.putText(img, txt, (x, y), FT, s, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, txt, (x, y), FT, s, c, 2, cv2.LINE_AA)


def draw_tracked(img, out, events, f, header, scale):
    for c in out:
        h = np.round(c['poly']).astype(np.int32).reshape(-1, 1, 2); cc = col(c['id'])
        if len(c['trail']) > 1:
            cv2.polylines(img, [np.round(np.array(c['trail'])).astype(np.int32).reshape(-1, 1, 2)], False, cc, 1, cv2.LINE_AA)
        if c['small']:
            x, y = int(c['centroid'][0]), int(c['centroid'][1]); cv2.circle(img, (x, y), 9, cc, 2, cv2.LINE_AA)
            label(img, f"ID {c['id']} peel", x + 11, y - 6, cc, 0.5)
        else:
            cv2.polylines(img, [h], True, cc, 2, cv2.LINE_AA)
            label(img, f"ID {c['id']} n~{c['count'] * scale:.0f}", int(h[:, 0, 0].min()), max(int(h[:, 0, 1].min()) - 6, 62), cc)
    recent = [e for e in events if e['confirm'] <= f < e['confirm'] + 25][-4:]
    for k, e in enumerate(recent):
        if e['type'] == 'split':
            new = [i for i in e['children'] if i != e['kept_id']]
            txt = f"SPLIT f{e['frame']}: ID {e['parent']} -> {' + '.join(str(i) for i in e['children'])}" + (' (peel-off)' if e.get('small_child') else '')
        else:
            txt = f"MERGE f{e['frame']}: ID {' + '.join(str(i) for i in e['parents'])} -> ID {e['child']}"
        label(img, txt, 10, 90 + 26 * k, (255, 255, 255), 0.62)
    cv2.rectangle(img, (0, 0), (1280, 50), (0, 0, 0), -1)
    cv2.putText(img, header, (8, 20), FT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, 'ID = T2 track id (kept across frames)  |  circle = small peel-off near the swarm  |  heat = predicted density',
                (8, 42), FT, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
    return img


def draw_perframe(img, cl, header):
    for c in cl:
        h = np.round(c['poly']).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [h], True, (80, 255, 80), 2, cv2.LINE_AA)
        label(img, f"C{c['id']} n~{c['count']:.0f}", int(h[:, 0, 0].min()), max(int(h[:, 0, 1].min()) - 6, 62), (80, 255, 80))
    cv2.rectangle(img, (0, 0), (1280, 50), (0, 0, 0), -1)
    cv2.putText(img, header, (8, 20), FT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, 'C# = per-frame label (renumbered every frame, no tracking)', (8, 42), FT, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq-dir', required=True); ap.add_argument('--maps', required=True); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--ffmpeg', default='ffmpeg'); ap.add_argument('--preset', default='strict_peel'); ap.add_argument('--count-scale', type=float, default=1.0)
    ap.add_argument('--stills', default='60,100'); ap.add_argument('--gif', action='store_true'); ap.add_argument('--gif-width', type=int, default=640)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    seq = os.path.basename(os.path.normpath(a.seq_dir)); G = load_gt_dir(os.path.join(a.seq_dir, 'cam0')); frames = sorted(G)
    z = np.load(a.maps); occ, den = z['occ'], z['den']; cfg = E3_PRESETS[a.preset]
    e3s, _ = run_e3(occ, den, frames, E3_PRESETS['strict']); e3p, _ = run_e3(occ, den, frames, cfg)
    out, events, _ = run_tracker(e3p, frames, small_move=cfg.get('small_move', 4.0), small_confirm=cfg.get('small_confirm', 2))
    stills = {int(x) for x in a.stills.split(',') if x}
    tmp = os.path.join(a.out_dir, f'_frames_{seq}'); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    for f in frames:
        rgb = cv2.imread(os.path.join(a.seq_dir, 'cam0', 'rgb', f'{f:06d}.jpg'))
        p = occ[f - 1].astype(np.float32) / 255.0; d = den[f - 1].astype(np.float32); base = heat(rgb, p, d, cfg['t'])
        nv = len(G[f]['boxes']); cnt = d.sum() * a.count_scale
        hdr = f'{seq}  frame {f:3d}/{len(frames)}  count~{cnt:.0f} (GT visible {nv})  tracks {len(out[f])}'
        img = draw_tracked(base.copy(), out[f], events, f, 'U-Net D5 + E3 + T2  |  ' + hdr, a.count_scale)
        cv2.imwrite(os.path.join(tmp, f'{f:06d}.png'), img)
        if f in stills:
            left = draw_perframe(base.copy(), per_frame_ids(e3s[f]), f'BEFORE: E3 strict, per-frame labels  |  frame {f}')
            sbs = np.concatenate([cv2.resize(left, (960, 540), interpolation=cv2.INTER_AREA), cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)], 1)
            cv2.imwrite(os.path.join(a.out_dir, f'sbs_{seq}_f{f:03d}.jpg'), sbs, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(os.path.join(a.out_dir, f'tracker_{seq}_f{f:03d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    mp4 = os.path.join(a.out_dir, f'tracker_{seq}.mp4')
    subprocess.run([a.ffmpeg, '-y', '-framerate', '10', '-i', os.path.join(tmp, '%06d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '28', '-preset', 'slow', '-movflags', '+faststart', mp4], check=True, capture_output=True)
    if a.gif:
        gif = os.path.join(a.out_dir, f'tracker_{seq}.gif')
        vf = f'fps=8,scale={a.gif_width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle'
        subprocess.run([a.ffmpeg, '-y', '-framerate', '10', '-i', os.path.join(tmp, '%06d.png'), '-vf', vf, gif], check=True, capture_output=True)
    shutil.rmtree(tmp, ignore_errors=True)
    json.dump(dict(events=events), open(os.path.join(a.out_dir, f'events_{seq}.json'), 'w'), indent=1)
    print('wrote', mp4, round(os.path.getsize(mp4) / 1e6, 2), 'MB', flush=True)


if __name__ == '__main__':
    main()
