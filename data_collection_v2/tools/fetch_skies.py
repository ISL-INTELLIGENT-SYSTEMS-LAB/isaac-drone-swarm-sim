"""Sky HDRIs without their sun disk, for the dome light (numpy only; runs with any python, Isaac Sim's python.sh too).

python tools/fetch_skies.py [--src <dir with the downloaded .hdr files>] [--force]
-> assets/skies/<Category>/<name>_nosun.hdr  + assets/skies/skies.json (per file: sun position, energy removed, scale)

Why: every Poly Haven HDRI in gen_fma_v2.py SKIES carries its own sun (67-88 % of the clear-sky irradiance sits in the sun disk).
The dome light is rotated at random and the scene also has its own sun (DistantLight), so a sequence was lit by two suns from
different directions (two shadow directions; mealie_road's sun is 7 deg high and orange, which tints the meadow), and the visible sky
came out much darker than the sunlit ground. Here the sun disk + aureole is replaced by the surrounding sky, and the file is scaled
so that the remaining sky gives an irradiance of 1.0 on a horizontal surface per unit dome intensity: the dome intensity of a
sequence is then its sky irradiance, the DistantLight is the only sun, and the exposure can be metered from the two
(gen_fma_v2.py set_exposure, EXPOSURE=metered). gen_fma_v2.py uses these files when they exist (SKY_LOCAL=0: the original S3 HDRIs)."""
import os, re, ast, sys, json, argparse, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
S3 = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Skies/"
SUN_K = 25.0       # sun / aureole: luminance above SUN_K x the 99th percentile of the upper hemisphere sky (after excluding the disk)
GROW_DEG = 2.0     # grow the sun mask by this much (aureole)

def skies():
    src = open(os.path.join(HERE, "gen_fma_v2.py"), encoding="utf-8").read()
    m = re.search(r"^SKIES = (\{.*?^\})", src, re.S | re.M); body = re.sub(r"#[^\n]*", "", m.group(1)); return ast.literal_eval(body)

# ---------------- Radiance .hdr (RGBE) read / write
def read_hdr(path):
    data = open(path, "rb").read(); i = 0; W = H = None
    while True:
        j = data.index(b"\n", i); line = data[i:j].decode("latin-1").strip(); i = j + 1
        if line.startswith("-Y") or line.startswith("+Y"):
            p = line.split(); H, W = int(p[1]), int(p[3]); break
    buf = np.frombuffer(data, np.uint8, offset=i); out = np.zeros((H, W, 4), np.uint8); pos = 0
    for y in range(H):
        if W >= 8 and W < 32768 and buf[pos] == 2 and buf[pos + 1] == 2 and (int(buf[pos + 2]) << 8 | int(buf[pos + 3])) == W:
            pos += 4
            for c in range(4):
                x = 0; row = out[y, :, c]
                while x < W:
                    n = int(buf[pos]); pos += 1
                    if n > 128: n -= 128; row[x:x + n] = buf[pos]; pos += 1
                    else: row[x:x + n] = buf[pos:pos + n]; pos += n
                    x += n
        else:                                   # flat scanline
            out[y] = buf[pos:pos + 4 * W].reshape(W, 4); pos += 4 * W
    e = out[..., 3].astype(np.int32); f = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0)
    return (out[..., :3].astype(np.float64) * f[..., None]).astype(np.float32)

def write_hdr(path, img):
    v = img.max(axis=2); m, e = np.frexp(v); s = np.where(v > 1e-32, m * 256.0 / np.maximum(v, 1e-32), 0)
    rgbe = np.zeros(img.shape[:2] + (4,), np.uint8); rgbe[..., :3] = np.clip(img * s[..., None], 0, 255).astype(np.uint8); rgbe[..., 3] = np.where(v > 1e-32, e + 128, 0)
    H, W = img.shape[:2]
    with open(path, "wb") as fh:
        fh.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {H} +X {W}\n".encode()); fh.write(rgbe.tobytes())

# ---------------- sun removal
def lum(im): return 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2]
def geometry(H, W):
    th = (np.arange(H) + 0.5) / H * np.pi; dO = (np.pi / H) * (2 * np.pi / W) * np.sin(th)
    return th, dO[:, None] * np.ones((1, W)), np.cos(th)[:, None] * np.ones((1, W))
def irradiance(L, th, dO, cz): up = th < np.pi / 2; return float((L * cz * dO)[up].sum())

def grow(m, r):
    out = m.copy()
    for d in range(1, r + 1):
        out[d:] |= m[:-d]; out[:-d] |= m[d:]; out |= np.roll(m, d, 1) | np.roll(m, -d, 1)
    return out

def desun(im):
    H, W, _ = im.shape; th, dO, cz = geometry(H, W); L = lum(im); up = (th < np.pi / 2)[:, None] & np.ones((1, W), bool)
    E0 = irradiance(L, th, dO, cz); iy, ix = np.unravel_index(np.argmax(np.where(up, L, 0)), L.shape)
    ref = np.percentile(L[up], 99.0); T = SUN_K * ref; mask = L > T
    r = max(1, int(round(GROW_DEG / 180.0 * H))); mask = grow(grow(mask, r), r) if mask.any() else mask
    if mask.any():                                          # fill: block-median sky (masked pixels excluded), bilinear upsampled
        b = max(8, H // 64); hb, wb = H // b, W // b; sm = np.zeros((hb, wb, 3), np.float32)
        blk = im[:hb * b, :wb * b].reshape(hb, b, wb, b, 3); bm = mask[:hb * b, :wb * b].reshape(hb, b, wb, b)
        for yy in range(hb):
            for xx in range(wb):
                k = ~bm[yy, :, xx, :]
                sm[yy, xx] = np.median(blk[yy, :, xx, :][k], 0) if k.sum() > 4 else np.nan
        for _ in range(64):                                  # fill blocks that were fully masked from their neighbours
            bad = np.isnan(sm[..., 0])
            if not bad.any(): break
            nb = np.stack([np.roll(sm, s, a) for a in (0, 1) for s in (1, -1)]); sm[bad] = np.nanmean(nb, 0)[bad]
        yi = np.clip((np.arange(H) + 0.5) / b - 0.5, 0, hb - 1); xi = (np.arange(W) + 0.5) / b - 0.5
        y0 = np.floor(yi).astype(int); y1 = np.minimum(y0 + 1, hb - 1); fy = (yi - y0)[:, None, None]
        x0 = np.floor(xi).astype(int) % wb; x1 = (x0 + 1) % wb; fx = (xi - np.floor(xi))[None, :, None]
        up_s = (sm[y0][:, x0] * (1 - fx) + sm[y0][:, x1] * fx) * (1 - fy) + (sm[y1][:, x0] * (1 - fx) + sm[y1][:, x1] * fx) * fy
        im = np.where(mask[..., None], up_s, im)
    L2 = lum(im); im = np.where((L2 > T)[..., None], im * (T / np.maximum(L2, 1e-9))[..., None], im)
    E1 = irradiance(lum(im), th, dO, cz); scale = 1.0 / max(E1, 1e-6)
    info = dict(irradiance_original=round(E0, 4), irradiance_sky=round(E1, 4), sun_share_removed=round(1 - E1 / E0, 4), scale=round(scale, 5),
                sun_elevation_deg=round(90 - float(np.degrees(th[iy])), 2), sun_u=round(float((ix + 0.5) / W), 4), masked_px=int(mask.sum()), threshold=round(float(T), 3))
    return (im * scale).astype(np.float32), info

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--force", action="store_true"); ap.add_argument("--out", default=os.path.join(ROOT, "assets", "skies"))
    a = ap.parse_args(); meta = {}; done = set()
    for cat, lst in skies().items():
        for rel in lst:
            if rel in done: continue
            done.add(rel); dst = os.path.join(a.out, rel.replace(".hdr", "_nosun.hdr")); os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst) and not a.force: print("have", dst); continue
            src = None
            if a.src:
                for cand in (os.path.join(a.src, rel), os.path.join(a.src, rel.replace("/", "_")), os.path.join(a.src, os.path.basename(rel))):
                    if os.path.exists(cand): src = cand; break
            if src is None:
                src = os.path.join(a.out, "_download", rel); os.makedirs(os.path.dirname(src), exist_ok=True)
                if not os.path.exists(src): print("download", S3 + rel); urllib.request.urlretrieve(S3 + rel, src)
            im, info = desun(read_hdr(src)); write_hdr(dst, im); info["source"] = S3 + rel; meta[rel] = info; print(rel, info)
    jp = os.path.join(a.out, "skies.json"); old = json.load(open(jp)) if os.path.exists(jp) else {}
    old.update(meta); json.dump(old, open(jp, "w"), indent=1); print("wrote", jp)

if __name__ == "__main__": main()
