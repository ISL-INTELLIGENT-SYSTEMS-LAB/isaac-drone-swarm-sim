"""Skies for the validation set: real Poly Haven HDRIs (CC0, "pure sky" = sky only, no ground), one per weather variant
(config/valset.json "weather"). For each: download (or copy --src), remove the sun disk with the repo's
data_collection_v2/tools/fetch_skies.py desun() (imported unchanged), and measure the sun the renderer puts on the DistantLight:
elevation and column (u) of the sun centroid, its colour (energy removed per channel) and the sun:sky horizontal irradiance ratio.
Skies without a sun disk (overcast) get ratio ~0 and the renderer switches the DistantLight off.
usage: python fetch_sky.py [--weather name[,name]] [--src <file or dir with the .hdr files>] [--out <dir>] [--force]
out: <dir>/<hdri>_8k.hdr (original), <hdri>_8k_nosun.hdr, <hdri>_8k_nosun.json"""
import os, sys, json, argparse, shutil, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE); REPO = os.path.dirname(PKG)
sys.path.insert(0, os.path.join(REPO, "data_collection_v2", "tools"))
NO_SUN_SHARE = 0.10        # sun disk + aureole below 10 % of the sky irradiance: treated as no direct sun (overcast)


def variant(cfg, name=None):
    W = cfg["weather"]; name = name or W["default"]; v = dict(W["variants"][name]); v["name"] = name; return v


def sky_paths(v, out=None):
    out = out or os.path.join(PKG, "assets", "skies"); f = v["hdri_file"]
    return out, os.path.join(out, f), os.path.join(out, f.replace(".hdr", "_nosun.hdr")), os.path.join(out, f.replace(".hdr", "_nosun.json"))


def ensure_sky(cfg, name=None, src=None, out=None, force=False, log=print):
    v = variant(cfg, name); out, orig, nosun, js = sky_paths(v, out); os.makedirs(out, exist_ok=True)
    if os.path.exists(nosun) and os.path.exists(js) and not force: log("sky ok", v["name"], nosun); return nosun, js
    if not os.path.exists(orig):
        cand = None
        if src: cand = src if os.path.isfile(src) and os.path.basename(src) == v["hdri_file"] else os.path.join(src, v["hdri_file"])
        if cand and os.path.exists(cand): log("copy sky", cand, "->", orig); shutil.copy2(cand, orig)
        else: log("download", v["url"]); tmp = orig + ".part"; urllib.request.urlretrieve(v["url"], tmp); os.replace(tmp, orig)
    from fetch_skies import read_hdr, write_hdr, desun, lum, geometry
    im = read_hdr(orig); H, W, _ = im.shape; log("read", orig, im.shape)
    th, dO, cz = geometry(H, W); L = lum(im)
    iy, ix = np.unravel_index(np.argmax(np.where((th < np.pi / 2)[:, None], L, 0)), L.shape)
    m = L > 0.5 * L[iy, ix]; ys, xs = np.nonzero(m); wgt = L[m]
    cy = float((ys * wgt).sum() / wgt.sum()); cx = float((xs * wgt).sum() / wgt.sum())
    el = 90.0 - (cy + 0.5) / H * 180.0; u = (cx + 0.5) / W
    outim, info = desun(im)
    info.update(sun_centroid_el_deg=round(el, 3), sun_centroid_u=round(u, 5), sun_rgb_mean=[round(float(x), 2) for x in im[m].mean(0)], width=W, height=H,
                source=v["url"], license=v.get("license"), weather=v["name"])
    diff = (im - outim / info["scale"]); up = (th < np.pi / 2)
    info["sun_horiz_irradiance_rgb_raw"] = [round(float((diff[..., c] * cz * dO)[up].sum()), 4) for c in range(3)]
    info["sun_to_sky_horizontal_ratio"] = round((info["irradiance_original"] - info["irradiance_sky"]) / info["irradiance_sky"], 3)
    info["has_sun"] = bool(info["sun_share_removed"] >= NO_SUN_SHARE and el > 0)
    write_hdr(nosun, outim); json.dump(info, open(js, "w"), indent=1); log("sky", json.dumps(info))
    return nosun, js


if __name__ == "__main__":
    sys.path.insert(0, HERE); import valset_spec as VSS
    ap = argparse.ArgumentParser(); ap.add_argument("--weather", default="all"); ap.add_argument("--src"); ap.add_argument("--out"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); cfg = VSS.load_config()
    names = list(cfg["weather"]["variants"]) if a.weather == "all" else a.weather.split(",")
    for n in names: ensure_sky(cfg, n, a.src, a.out, a.force)
