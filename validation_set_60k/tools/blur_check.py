"""Motion-blur check for one rendered frame: runs the post with and without the drone blur (same noise seed, same exposure) and
reports, per drone id, whether its pixels changed. Verifies that drones with ids >= 1000 are blurred (the old post blurred ids < 1000 only).
usage: python blur_check.py <clip_dir> <frame> [--out report.json]"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post_fx as PF
from scipy import ndimage as ndi

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("frame", type=int); ap.add_argument("--out", default=None)
a = ap.parse_args(); P = PF.params_from(None); P["fps"] = 10.0
hdr, dep, mask, vel, K = PF.load(a.clip, a.frame)
img, air, _ = PF.haze(hdr, dep, K, P, None)
blur, st, Lb = PF.motion_blur(img, mask, vel, P["shutter_s"], P["fps"])
diff_img = np.abs(blur - img).sum(-1)
# per-id test on a textured copy (fixed noise texture x the frame): inside a dense swarm a drone's neighbours can have the same flat colour,
# so blurring along the velocity may not change the real pixels even though the drone was blurred; the texture makes every resample visible.
tex = img * (1.0 + 0.25 * np.random.default_rng(3).standard_normal(img.shape[:2]).astype(np.float32))[..., None]
blur_t, _, _ = PF.motion_blur(tex, mask, vel, P["shutter_s"], P["fps"])
diff = np.abs(blur_t - tex).sum(-1)
ids = np.unique(mask[mask > 0])
dil = ndi.grey_dilation(mask, size=(3, 3))
# (own pixels, plus the 1 px ring credited to the largest neighbouring id)
chg = np.zeros(int(mask.max()) + 1); np.maximum.at(chg, dil.ravel(), diff.ravel()); np.maximum.at(chg, mask.ravel(), diff.ravel())
chg_img = np.zeros(int(mask.max()) + 1); np.maximum.at(chg_img, dil.ravel(), diff_img.ravel()); np.maximum.at(chg_img, mask.ravel(), diff_img.ravel())
expected = ids[Lb[ids] >= 0.01]; changed = expected[chg[expected] > 1e-7]
hi = expected[expected >= 1000]; hi_changed = changed[changed >= 1000]
lo_rule = expected[expected < 1000]
rep = dict(clip=os.path.basename(os.path.normpath(a.clip)), frame=a.frame, n_ids_in_mask=int(len(ids)), max_id_in_mask=int(ids.max()) if len(ids) else 0,
           blur_len_px=dict(median=float(np.median(Lb[ids])), p95=float(np.percentile(Lb[ids], 95)), max=float(Lb[ids].max())),
           not_moving_lt_0p01px=int((Lb[ids] < 0.01).sum()), expected_blurred=int(len(expected)), changed=int(len(changed)), expected_ids_ge_1000=int(len(hi)), changed_ids_ge_1000=int(len(hi_changed)),
           max_changed_id=int(changed.max()) if len(changed) else 0,
           changed_in_real_pixels=int((chg_img[expected] > 1e-7).sum()), changed_in_real_pixels_ids_ge_1000=int((chg_img[hi] > 1e-7).sum()), old_rule_would_blur=int(len(lo_rule)), stats=st,
           PASS=bool(len(hi) > 0 and len(hi_changed) == len(hi) and len(changed) == len(expected)))
print(json.dumps(rep, indent=1))
if a.out: json.dump(rep, open(a.out, "w"), indent=1)
sys.exit(0 if rep["PASS"] else 1)
