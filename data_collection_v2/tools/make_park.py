"""Builds the park: tree layout (assets/park/park_layout.json) and the park ground texture (assets/park/park_ground.jpg).
Ground texture = Poly Haven CC0 photo textures (aerial_grass_rock, grass_ground, leafy_grass, park_dirt), tiled at their real size,
blended with large-scale noise masks, colour-graded towards lawn green, with mowing stripes, dirt paths and leaf litter under trees.
python make_park.py <polyhaven_dir_with_*_2k.jpg> <out_dir> [size_px=8192]"""
import os, sys, json, math
import numpy as np, cv2
SRC, OUT = sys.argv[1], sys.argv[2]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
HALF = 450.0; PX = 2 * HALF / S; rng = np.random.default_rng(20261201)
os.makedirs(OUT, exist_ok=True)

# ---------------- layout (metres, park centre = origin, z up) ----------------
SPECIES = {"Black_Oak": (0.30, 19.7, 12, 20), "Red_Maple": (0.30, 10.8, 9, 16), "Red_Oak": (0.15, 21.3, 12, 20), "Douglas_Fir": (0.25, 6.0, 8, 15)}
names = list(SPECIES); pw = np.array([SPECIES[n][0] for n in names]); pw /= pw.sum()
trees = []
def add(x, y, kind):
    sp = names[int(rng.choice(len(names), p=pw))]; _, h0, hmin, hmax = SPECIES[sp]; h = float(rng.uniform(hmin, hmax))
    trees.append(dict(species=sp, x=round(float(x), 2), y=round(float(y), 2), yaw_deg=round(float(rng.uniform(0, 360)), 1), scale=round(h / h0, 4), height_m=round(h, 2), zone=kind))
def far_enough(x, y, d):
    return all((x - t["x"]) ** 2 + (y - t["y"]) ** 2 >= d * d for t in trees)
for _ in range(9):                                  # specimen trees on the lawn
    for _ in range(50):
        r, a = rng.uniform(40, 105), rng.uniform(0, 2 * math.pi); x, y = r * math.cos(a), r * math.sin(a)
        if far_enough(x, y, 25): add(x, y, "lawn_specimen"); break
for _ in range(7):                                  # groves
    r, a = rng.uniform(105, 165), rng.uniform(0, 2 * math.pi); cx, cy = r * math.cos(a), r * math.sin(a)
    for _ in range(int(rng.integers(5, 14))):
        for _ in range(30):
            x, y = cx + rng.normal(0, 12), cy + rng.normal(0, 12)
            if far_enough(x, y, 6.5): add(x, y, "grove"); break
gaps = rng.uniform(0, 360, 3)
def in_gap(a): return any(abs((math.degrees(a) - g + 180) % 360 - 180) < 11 for g in gaps)
for zone, (r0, r1, n, dmin) in {"tree_belt": (175, 300, 260, 7.0), "far_belt": (320, 440, 240, 10.0)}.items():
    k = 0
    for _ in range(n * 30):
        if k >= n: break
        a = rng.uniform(0, 2 * math.pi); r = math.sqrt(rng.uniform(r0 ** 2, r1 ** 2)); x, y = r * math.cos(a), r * math.sin(a)
        if (zone == "tree_belt" and in_gap(a)) or abs(x) > HALF - 8 or abs(y) > HALF - 8: continue
        if far_enough(x, y, dmin): add(x, y, zone); k += 1
# paths: smooth curves crossing the park
def catmull(P, n=60):
    P = np.asarray(P, float); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)
paths = []
for _ in range(3):
    a0 = rng.uniform(0, 2 * math.pi); a1 = a0 + math.pi + rng.uniform(-1.0, 1.0); pts = []
    for s in np.linspace(-1.3, 1.3, 7):
        base = np.array([math.cos(a0), math.sin(a0)]) * 470 * (-s) if s < 0 else np.array([math.cos(a1), math.sin(a1)]) * 470 * s
        pts.append(base + rng.normal(0, 35, 2))
    pts[3] = rng.normal(0, 140, 2)
    paths.append(dict(width_m=round(float(rng.uniform(2.2, 3.4)), 2), points=np.round(catmull(pts), 2).tolist()))
layout = dict(units="metres, z up, park centre at origin; ground plane z=0 spans +-450 m", trees=trees, paths=paths,
              open_lawn_note="no trees within 35 m of the centre; specimen trees 40-105 m; groves 105-165 m; tree belt 175-300 m with 3 gaps; far belt 320-440 m")
json.dump(layout, open(os.path.join(OUT, "park_layout.json"), "w"), indent=1)
print("trees", len(trees), {z: sum(t["zone"] == z for t in trees) for z in ("lawn_specimen", "grove", "tree_belt", "far_belt")})

# ---------------- texture ----------------
def fbm(scale_m, oct=5, seed=0):
    """isotropic multi-octave noise (blurred white noise; no grid lattice), zero mean, unit std"""
    r = np.random.default_rng(seed); out = np.zeros((S, S), np.float32); amp = 1.0; sc = scale_m
    for o in range(oct):
        ds = int(np.clip(2 ** int(np.log2(max(1.0, sc / PX / 6))), 1, 64)); n = S // ds
        g = cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), max(0.6, sc / PX / ds / 2))
        g = cv2.resize(g, (S, S), interpolation=cv2.INTER_CUBIC); out += amp * (g - g.mean()) / (g.std() + 1e-6); amp *= 0.5; sc /= 2
    return (out - out.mean()) / (out.std() + 1e-6)
def small_tile(name, tile_m):
    im = cv2.imread(os.path.join(SRC, f"{name}_2k.jpg")).astype(np.float32); n = max(8, int(round(tile_m / PX)))
    t = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA); return np.tile(t, (4, 4, 1)), n
def bomb(layers, probs, patch_m=7.0, seed=11):
    """texture bombing: feathered, randomly rotated / offset patches cut from the (seamless) source tiles -> no repeat lattice.
    layers: list of (tile4x4, n); probs: (L,S,S) per-pixel layer probabilities."""
    r = np.random.default_rng(seed); P = int(round(patch_m / PX)); P += P % 2; step = P // 2
    win = np.outer(np.hanning(P + 2)[1:-1], np.hanning(P + 2)[1:-1]).astype(np.float32) + 1e-4
    acc = np.zeros((S + 2 * P, S + 2 * P, 3), np.float32); wac = np.zeros((S + 2 * P, S + 2 * P), np.float32)
    for y0 in range(-P // 2, S, step):
        for x0 in range(-P // 2, S, step):
            y = int(np.clip(y0 + r.integers(-step // 2, step // 2 + 1), -P // 2, S - 1)); x = int(np.clip(x0 + r.integers(-step // 2, step // 2 + 1), -P // 2, S - 1))
            cy, cx = min(S - 1, max(0, y + P // 2)), min(S - 1, max(0, x + P // 2)); pr = probs[:, cy, cx]
            li = int(r.choice(len(layers), p=pr / pr.sum())); T, n = layers[li]
            M = cv2.getRotationMatrix2D((float(r.uniform(n, 2 * n)), float(r.uniform(n, 2 * n))), float(r.uniform(0, 360)), 1.0)
            M[:, 2] -= M[:, :2] @ np.array([0.0, 0.0]); M[0, 2] -= M[0, 0] * 0 ; 
            # map patch pixel (i,j) -> source point centred at the random centre
            c = np.array([r.uniform(n, 2 * n), r.uniform(n, 2 * n)]); a = math.radians(r.uniform(0, 360)); R2 = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            Minv = np.c_[R2, c - R2 @ np.array([P / 2, P / 2])]
            patch = cv2.warpAffine(T, Minv, (P, P), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)
            acc[y + P:y + 2 * P, x + P:x + 2 * P] += patch * win[..., None]; wac[y + P:y + 2 * P, x + P:x + 2 * P] += win
    out = acc[P:P + S, P:P + S] / wac[P:P + S, P:P + S, None]
    return out
LA = small_tile("aerial_grass_rock", 15.0); LB = small_tile("grass_ground", 5.0); LC = small_tile("leafy_grass", 4.0); LD = small_tile("park_dirt", 4.0)
w = np.stack([fbm(70, seed=1) * 1.6, fbm(45, seed=2) * 1.6 - 0.3, fbm(55, seed=3) * 1.6 - 0.5]); w = np.exp(w); w /= w.sum(0, keepdims=True)
one = np.ones((1, S, S), np.float32)
Ls = [bomb([L], one, 7.0, 11 + k) for k, L in enumerate((LA, LB, LC))]
mu = np.mean([x.reshape(-1, 3).mean(0) for x in Ls], 0)
Ls = [x - 0.7 * (x.reshape(-1, 3).mean(0) - mu) for x in Ls]          # pull layer colours together (keeps texture, avoids camouflage blotches)
img = sum(w[k][..., None] * Ls[k] for k in range(3))
D = bomb([LD], np.ones((1, S, S), np.float32), 5.0, 12)
# colour grade towards a park lawn: lush <-> dry regions
lush = np.array([0.80, 1.04, 0.86], np.float32); dry = np.array([0.95, 1.00, 0.92], np.float32)   # BGR multipliers
m = 1 / (1 + np.exp(-1.5 * fbm(90, seed=4)))[..., None]; img = img * (m * lush + (1 - m) * dry)
img *= (1 + 0.07 * fbm(30, seed=5))[..., None]
ys, xs = np.mgrid[0:S, 0:S].astype(np.float32); X = -HALF + (xs + 0.5) * PX; Y = HALF - (ys + 0.5) * PX   # image top = +y (USD st convention)
Rr = np.sqrt(X ** 2 + Y ** 2)
# mowing stripes on the central lawn
ang = math.radians(rng.uniform(0, 180)); u = X * math.cos(ang) + Y * math.sin(ang)
stripe = np.tanh(2.5 * np.sin(u / 6.0 * math.pi)) * 0.03; fade = np.clip((90 - Rr) / 30, 0, 1)
img *= (1 + stripe * fade)[..., None]
# leaf litter / shade under tree canopies
lit = np.zeros((S, S), np.float32)
for t in trees:
    c = (int((t["x"] + HALF) / PX), int((HALF - t["y"]) / PX)); rad = max(3, int(0.28 * t["height_m"] / PX))
    cv2.circle(lit, c, rad, 1.0, -1)
lit = cv2.GaussianBlur(lit, (0, 0), 3.0 / PX) * (0.6 + 0.4 * (fbm(8, seed=6) > 0))
print("litter frac", float((lit > 0.3).mean())); lit = np.clip(lit, 0, 1)[..., None]; img = img * (1 - 0.6 * lit) + D * 0.7 * (0.6 * lit)
lum = img.mean(2, keepdims=True); ref = np.percentile(lum, 60); hi = np.maximum(lum - ref, 0)
img = img - hi * 0.55                                                    # compress pale patches (they read as fog under overcast light)
# paths
pm = np.zeros((S, S), np.float32)
for p in paths:
    P = np.array(p["points"]); q = np.stack([(P[:, 0] + HALF) / PX, (HALF - P[:, 1]) / PX], 1).astype(np.int32)
    cv2.polylines(pm, [q], False, 1.0, max(2, int(p["width_m"] / PX)), cv2.LINE_AA)
pm = cv2.GaussianBlur(pm, (0, 0), 0.25 / PX)[..., None]; gravel = D * np.array([1.05, 1.05, 1.0], np.float32) + 18
img = img * (1 - pm) + gravel * pm
img += np.random.default_rng(7).normal(0, 3, img.shape).astype(np.float32)
img = np.clip(img, 0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(OUT, "park_ground.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(os.path.join(OUT, "park_ground_preview.jpg"), cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA))
print("texture", S, "px", round(PX * 100, 2), "cm/px")
