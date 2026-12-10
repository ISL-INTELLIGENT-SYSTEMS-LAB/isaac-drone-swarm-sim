r"""Photographic post for validation-set frames (RGB only; masks / depth / labels are never touched).
Same model and defaults as the approved photoreal path_clear post (VIPL-55 post): aerial perspective from depth (Koschmieder,
visibility 7 km), drone motion blur (shutter 1/100 s along each drone's image velocity, centred so the label centre does not move),
lateral chromatic aberration 0.35 px at the corners, radial lens softness 0.45 -> 0.8 px, vignette 0.45 stop, centre-weighted metering,
Poisson-Gaussian sensor noise, tone curve, sRGB, mild sharpening.

Motion blur change: the old post looped over drone ids 1..999 only (`0 < i < 1000`), so any drone with id >= 1000 was never blurred.
Here the blur is vectorised over ALL ids at any count (tested at 60,000): every pixel within ceil(L)+1 px of a drone (nearest drone
pixel, Euclidean distance transform) is blurred along that drone's image velocity (drones/<fo>.npz vel_px, written by the renderer
from the exact 3D trajectories, central difference), with per-pixel blur length L = |v| x shutter x fps.

usage: python post_fx.py <clip_dir> [--frames 1,2,...] [-j 8] [--exp lock|auto|<value>] [--no-blur] [--out-sub post]
in : <clip>/hdr/<fo>.npy, depth/<fo>.npz, masks/<fo>.npz, drones/<fo>.npz, frames/<fo>.json
out: <clip>/rgb/<fo>.png (camera model = the U-Net input), <clip>/rgb_clean/<fo>.png (no camera effects), <clip>/post/<fo>.json"""
import os, sys, json, math, argparse
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idmap as IDM

DEFAULTS = dict(vis_km=7.0, key=0.16, ev=0.0, shutter_s=0.01, fps=10.0, ca_px=0.35, soft_c=0.45, soft_e=0.8, vig_stops=0.45, noise_shot=1.2e-4,
                noise_read=0.0012, sharpen=0.35, shoulder=0.78, default_airlight=[0.15966796875, 0.234130859375, 0.355712890625])
lumf = lambda x: 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def load(clip, fo):
    hdr = np.load(os.path.join(clip, "hdr", f"{fo:06d}.npy")).astype(np.float32)
    dep = np.load(os.path.join(clip, "depth", f"{fo:06d}.npz"))["depth"].astype(np.float32)
    mask = IDM.read(clip, fo).astype(np.int64)
    dr = np.load(os.path.join(clip, "drones", f"{fo:06d}.npz")); fr = json.load(open(os.path.join(clip, "frames", f"{fo:06d}.json")))
    vel = np.vstack([np.zeros((1, 2), np.float32), dr["vel_px"]])            # vel[id], id 0 = background
    return hdr, dep, mask, vel, np.asarray(fr["camera"]["K"], float)


def haze(hdr, dep, K, P, air=None):
    H, W, _ = hdr.shape; f_ = K[0, 0]; cx, cy = K[0, 2], K[1, 2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ray = np.sqrt(1 + ((xx - cx) / f_) ** 2 + ((yy - cy) / f_) ** 2)
    # sky = no hit (inf / nan / 0) or beyond the camera far clip (30 km). The far ground of the park extends to ~25 km: with the
    # earlier 1e4 m limit its last kilometres counted as sky, got no haze and showed as a dark line above the tree line (high_far).
    sky = ~np.isfinite(dep) | (dep <= 0) | (dep > 2.9e4); d = np.where(sky, 0.0, dep * ray)
    # anti-aliased silhouette pixels (partly far hill / tree, partly sky) carry the sky's "no hit" depth but some dark geometry colour:
    # give sky pixels within 2 px of geometry the largest neighbouring depth so they are hazed like it (no dark rim on the far ridge).
    dn = ndi.grey_dilation(d, size=(5, 5)); rim = sky & (dn > 0); d = np.where(rim, dn, d)
    if air is None:
        if sky.any(0).sum() > W // 4:
            skyrow = np.where(sky, yy, -1).max(0); band = sky & (yy >= (skyrow[None, :] - 40)) & (yy <= skyrow[None, :])
            air = np.median(hdr[band], 0)
        else: air = np.asarray(P["default_airlight"], np.float32)
    air = np.asarray(air, np.float32); T = np.exp(-3.912 * d / (P["vis_km"] * 1000.0))[..., None]
    return hdr * T + air[None, None, :] * (1 - T), air, sky


def motion_blur(img, mask, vel, shutter_s, fps, min_len=0.01, max_samples=63):   # every drone that moves >= 0.01 px during the shutter
    """vectorised drone motion blur for every id in the mask. Returns (blurred image, stats dict, per-id blur length array)."""
    H, W, _ = img.shape; spd = np.hypot(vel[:, 0], vel[:, 1]); Lb = spd * shutter_s * fps; Lb[0] = 0.0
    st = dict(drones_in_mask=0, drones_blurred=0, blur_px_median=0.0, blur_px_max=0.0, max_blurred_id=0, blurred_ids_ge_1000=0, pixels_blurred=0)
    if not (mask > 0).any(): return img.copy(), st, Lb
    present = np.unique(mask[mask > 0]); st["drones_in_mask"] = int(len(present))
    dist, (iy, ix) = ndi.distance_transform_edt(mask == 0, return_indices=True); nid = mask[iy, ix]
    R = np.ceil(Lb) + 1.0
    region = (nid > 0) & (Lb[nid] >= min_len) & (dist <= R[nid])
    w = ndi.gaussian_filter(region.astype(np.float32), 0.7)
    sel = (w > 1e-4) & (Lb[nid] >= min_len)
    ys, xs = np.nonzero(sel); ids = nid[ys, xs]; L = Lb[ids]
    vh = vel[ids] / np.maximum(spd[ids], 1e-9)[:, None]
    out = img.copy(); acc = np.zeros((len(ys), 3), np.float32)
    nsamp = np.clip(np.ceil(L * 4).astype(np.int64) | 1, 3, max_samples)
    for n in np.unique(nsamp):
        k = np.nonzero(nsamp == n)[0]; a = np.zeros((len(k), 3), np.float32)
        for s in np.linspace(-0.5, 0.5, int(n)):
            cy_ = ys[k] - s * L[k] * vh[k, 1]; cx_ = xs[k] - s * L[k] * vh[k, 0]
            for c in range(3): a[:, c] += ndi.map_coordinates(img[..., c], [cy_, cx_], order=1, mode="nearest")
        acc[k] = a / float(n)
    ww = w[ys, xs][:, None]; out[ys, xs] = img[ys, xs] * (1 - ww) + acc * ww
    bl = present[Lb[present] >= min_len]
    st.update(drones_blurred=int(len(bl)), blur_px_median=float(np.median(Lb[present])), blur_px_max=float(Lb[present].max()),
              max_blurred_id=int(bl.max()) if len(bl) else 0, blurred_ids_ge_1000=int((bl >= 1000).sum()), pixels_blurred=int(len(ys)), samples_max=int(nsamp.max()) if len(nsamp) else 0)
    return out, st, Lb


def lens(cam, K, P):
    H, W, _ = cam.shape; cx, cy = K[0, 2], K[1, 2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rmax = math.hypot(W / 2, H / 2); kca = P["ca_px"] / rmax
    def radial_scale(ch, k): return ndi.map_coordinates(ch, [cy + (yy - cy) / (1 + k), cx + (xx - cx) / (1 + k)], order=3, mode="nearest")
    cam = cam.copy(); cam[..., 0] = radial_scale(cam[..., 0], kca); cam[..., 2] = radial_scale(cam[..., 2], -kca)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rmax
    b1 = np.stack([ndi.gaussian_filter(cam[..., c], P["soft_c"]) for c in range(3)], -1); b2 = np.stack([ndi.gaussian_filter(cam[..., c], P["soft_e"]) for c in range(3)], -1)
    wr = (rr ** 2)[..., None]; cam = b1 * (1 - wr) + b2 * wr
    return cam * (2.0 ** (-P["vig_stops"] * rr ** 2.5))[..., None]


def meter(x, K, P):
    H, W, _ = x.shape; cx, cy = K[0, 2], K[1, 2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    Lm = lumf(x); wgt = np.exp(-(((xx - cx) / (0.45 * W)) ** 2 + ((yy - cy) / (0.45 * H)) ** 2))
    la = float(np.exp((np.log(Lm + 1e-6) * wgt).sum() / wgt.sum())); e = P["key"] / la
    p995 = float(np.percentile(Lm * e, 99.5)); return e * min(1.0, 2.2 / max(p995, 1e-6)) * 2.0 ** P["ev"]


def tone(x, P):
    x = np.maximum(x, 0); s = P["shoulder"]; y = np.where(x <= s, x, s + (1 - s) * (1 - np.exp(-(x - s) / (1 - s))))
    y = np.clip(y, 0, 1); return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def to8(x): return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def process(clip, fo, P, exp=None, air=None, blur=True, out_sub=("rgb", "rgb_clean", "post"), write=True):
    hdr, dep, mask, vel, K = load(clip, fo)
    img, air_used, sky = haze(hdr, dep, K, P, air)
    cam, mb, Lb = motion_blur(img, mask, vel, P["shutter_s"], P["fps"]) if blur else (img.copy(), dict(disabled=True), None)
    cam = lens(cam, K, P)
    e_meter = meter(img, K, P); E = float(exp) if exp is not None else e_meter
    clean = tone(img * E, P)
    rng = np.random.default_rng([55, fo]); xe = cam * E
    sig = np.sqrt(P["noise_shot"] * np.maximum(xe, 0) + P["noise_read"] ** 2)
    nz = rng.normal(0, 1, xe.shape).astype(np.float32); nz = np.stack([ndi.gaussian_filter(nz[..., c], 0.55) for c in range(3)], -1) / 0.42
    nl = nz.mean(-1, keepdims=True); nz = nl + 0.6 * (nz - nl); y = tone(xe + sig * nz, P)
    lu = lumf(y); us = lu - ndi.gaussian_filter(lu, 1.0); y = np.clip(y + P["sharpen"] * us[..., None], 0, 1)
    info = dict(frame=fo, params={k: v for k, v in P.items()}, airlight_linear=[float(x) for x in air_used], exposure_scale=E, metered_scale_this_frame=e_meter,
                exposure_locked=exp is not None, motion_blur=mb, sky_fraction=float(sky.mean()))
    if write:
        for d in out_sub: os.makedirs(os.path.join(clip, d), exist_ok=True)
        Image.fromarray(to8(y)).save(os.path.join(clip, out_sub[0], f"{fo:06d}.png")); Image.fromarray(to8(clean)).save(os.path.join(clip, out_sub[1], f"{fo:06d}.png"))
        json.dump(info, open(os.path.join(clip, out_sub[2], f"{fo:06d}.json"), "w"), indent=1)
    return y, info


def params_from(cfg_post=None):
    P = dict(DEFAULTS)
    if cfg_post:
        m = dict(vis_km="vis_km", shutter_s="shutter_s", ca_px="ca_px", soft_c="soft_c", soft_e="soft_e", vig_stops="vig_stops", noise_shot="noise_shot",
                 noise_read="noise_read", sharpen="sharpen", key="key", default_airlight="default_airlight")
        for k, v in m.items():
            if v in cfg_post: P[k] = cfg_post[v]
    return P


def rendered_frames(clip): return sorted(int(f[:6]) for f in os.listdir(os.path.join(clip, "frames")) if f.endswith(".json"))


def _work(a):
    clip, fo, P, exp, air, blur = a
    if os.path.exists(os.path.join(clip, "rgb", f"{fo:06d}.png")) and os.path.exists(os.path.join(clip, "post", f"{fo:06d}.json")): return fo, "skip"
    _, info = process(clip, fo, P, exp, air, blur); return fo, info["motion_blur"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("--frames", default=""); ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--exp", default="lock"); ap.add_argument("--no-blur", action="store_true"); ap.add_argument("--fps", type=float, default=None)
    a = ap.parse_args(); clip = a.clip
    ri = json.load(open(os.path.join(clip, "render_info.json"))) if os.path.exists(os.path.join(clip, "render_info.json")) else {}
    cfgp = None
    for cand in (os.path.join(clip, "..", "..", "config_used.json"), os.path.join(clip, "..", "..", "..", "config_used.json"), os.path.join(clip, "..", "config_used.json")):
        if os.path.exists(cand): cfgp = json.load(open(cand)).get("post"); break
    P = params_from(cfgp); P["fps"] = float(a.fps or ri.get("fps", 10.0))
    for k, v in ((ri.get("weather") or {}).get("post") or {}).items(): P[k] = v      # weather variant (e.g. haze: shorter visibility)
    frames = [int(x) for x in a.frames.split(",") if x] or rendered_frames(clip)
    exp = air = None
    if a.exp == "lock":   # one exposure and airlight for the whole clip (static light, still camera): metered on the clip's middle frame
        lockf = os.path.join(clip, "post", "exposure_lock.json")
        if os.path.exists(lockf): L = json.load(open(lockf))
        else:
            allf = rendered_frames(clip); ftot = int(ri.get("frames_total", max(allf))); mid = max(1, ftot // 2)
            ref = mid if mid in allf else min(allf, key=lambda f: abs(f - mid))
            hdr, dep, mask, vel, K = load(clip, ref); img, air0, _ = haze(hdr, dep, K, P, None)
            L = dict(frame=ref, exp=meter(img, K, P), air=[float(x) for x in air0]); os.makedirs(os.path.join(clip, "post"), exist_ok=True); json.dump(L, open(lockf, "w"), indent=1)
        exp, air = L["exp"], L["air"]
    elif a.exp != "auto": exp = float(a.exp)
    jobs = [(clip, f, P, exp, air, not a.no_blur) for f in frames]
    if a.j > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(a.j) as pl: res = pl.map(_work, jobs)
    else: res = [_work(j) for j in jobs]
    for fo, mb in res: print("POST", fo, json.dumps(mb) if isinstance(mb, dict) else mb, flush=True)


if __name__ == "__main__":
    main()
