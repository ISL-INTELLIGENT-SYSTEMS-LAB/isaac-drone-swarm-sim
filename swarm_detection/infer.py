"""Run the D5 U-Net on a rendered sequence and save occupancy / density maps (maps_unet.npz).

  python infer.py --seq-dir <render>/<seq> --ckpt unet_d5_best.pt --out <out>/<seq>/maps_unet.npz
  (--compare old.npz checks the new maps against an earlier run; --no-save only measures speed)
"""
import os, json, argparse
import numpy as np
from unet_d5 import load_net, infer_seq

ap = argparse.ArgumentParser()
ap.add_argument('--seq-dir', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', default=''); ap.add_argument('--compare', default=''); ap.add_argument('--no-save', action='store_true')
a = ap.parse_args()
net, S = load_net(a.ckpt)
occ, den, sp = infer_seq(net, S, a.seq_dir)
print('speed', json.dumps(sp), flush=True)
if a.compare:
    z = np.load(a.compare)
    do = np.abs(occ.astype(np.int16) - z['occ'].astype(np.int16)); dd = np.abs(den.astype(np.float32) - z['den'].astype(np.float32))
    print('compare: occ max diff (x255)', int(do.max()), 'mean', float(do.mean()), '| den max diff', float(dd.max()),
          '| count sum new/old', float(den.astype(np.float32).sum() / max(z['den'].astype(np.float32).sum(), 1e-9)), flush=True)
if a.out and not a.no_save:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez(a.out, occ=occ, den=den)
    json.dump(sp, open(os.path.splitext(a.out)[0] + '_speed.json', 'w'), indent=1); print('wrote', a.out)
