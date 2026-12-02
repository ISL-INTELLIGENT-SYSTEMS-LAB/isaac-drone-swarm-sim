"""Builds the forest-field scene: tree layout (assets/park/park_layout.json) and the park ground texture (assets/park/park_ground.jpg).
The rendered trees come from tools/trees_nc.py (NC Piedmont-style species mix, clearings, field trees; TREES.md). The
older fixed tree scatter below is kept only because the ground texture / masks (leaf litter under crowns) and the edge
undergrowth were built from it: keeping it keeps the ground, grass and path exactly as they were.
Ground texture = Poly Haven CC0 photo textures (aerial_grass_rock, grass_ground, leafy_grass, park_dirt), tiled at their real size,
blended with large-scale noise masks, colour-graded as an unmown meadow (green / yellow / dry regions, bare dirt patches from the meadow density map, no mowing stripes), a dirt path, and leaf litter and moss on the forest floor.
python make_park.py <polyhaven_dir_with_*_2k.jpg> <out_dir> [size_px=8192]"""
import os, sys, json, math
import numpy as np, cv2
SRC, OUT = sys.argv[1], sys.argv[2]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
HALF = 450.0; PX = 2 * HALF / S; rng = np.random.default_rng(20261201)
os.makedirs(OUT, exist_ok=True)

# ---------------- layout (metres, scene centre = origin, z up) ----------------
# Forest-field scene: a dense forest fills the +x side; its edge is a wavy line x = edge(y) (about 20-70 m); the -x side is a
# large open grass field (about 430 m deep) closed by thin tree lines at its far end and sides.
SPECIES = {"Black_Oak": 19.7, "Red_Maple": 10.8, "Red_Oak": 21.3, "Douglas_Fir": 6.0,               # native model heights (m)
           "American_Beech": 6.0, "Sugar_Maple": 12.7, "Eastern_Hemlock": 5.9}
# Red_Oak ships autumn (red / orange) foliage: kept rare and away from the edge so red trees stay occasional
MIXED = {"Black_Oak": 0.27, "Red_Oak": 0.03, "Sugar_Maple": 0.22, "American_Beech": 0.17, "Eastern_Hemlock": 0.11, "Douglas_Fir": 0.10, "Red_Maple": 0.10}
EDGE_MIX = {"Black_Oak": 0.28, "Sugar_Maple": 0.24, "American_Beech": 0.18, "Eastern_Hemlock": 0.10, "Douglas_Fir": 0.10, "Red_Maple": 0.10}
ZONES = {  # zone: (species weights, height range m, min spacing m)
    "edge_canopy":    (EDGE_MIX, (14, 24), 5.0),
    "edge_understory": ({"American_Beech": 0.4, "Eastern_Hemlock": 0.3, "Douglas_Fir": 0.2, "Red_Maple": 0.1}, (4, 9), 3.2),
    "edge_outlier":   ({"Black_Oak": 0.4, "Sugar_Maple": 0.4, "Douglas_Fir": 0.2}, (9, 18), 14.0),
    "forest_inner":   (MIXED, (15, 26), 5.5),
    "forest_deep":    (MIXED, (18, 28), 10.0),
    "field_far_line": ({"Black_Oak": 0.3, "Sugar_Maple": 0.3, "Douglas_Fir": 0.2, "Eastern_Hemlock": 0.2}, (16, 28), 6.0),
}
EDGE_Y = np.arange(-HALF, HALF + 0.5, 1.0)
EDGE_X = 45 + 14 * np.sin(EDGE_Y / 61 + 0.7) + 6 * np.sin(EDGE_Y / 23 + 2.1) + 2.5 * np.sin(EDGE_Y / 7.3)
def edge(y): return np.interp(y, EDGE_Y, EDGE_X)
FIELD_END = -395.0                                    # far end of the field (tree line beyond)
def catmull(P, n=60):
    P = np.asarray(P, float); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)
# dirt path: across the field, through the forest edge and on into the forest
e40 = float(edge(40.0))
PATH_PTS = catmull([(-470, -260), (-390, -230), (-280, -170), (-170, -60), (-60, 10), (e40 - 25, 36), (e40 + 15, 44), (e40 + 60, 30), (e40 + 120, 55), (e40 + 200, 40), (e40 + 260, 60)], 80)
PATH_W = 2.2
def path_dist(x, y): return float(np.min(np.hypot(PATH_PTS[:, 0] - x, PATH_PTS[:, 1] - y)))
trees = []; CELL = 4.0; grid = {}
def near(x, y, d):
    i, j = int(math.floor(x / CELL)), int(math.floor(y / CELL)); r = int(math.ceil(d / CELL))
    for a in range(i - r, i + r + 1):
        for b in range(j - r, j + r + 1):
            for (tx, ty) in grid.get((a, b), ()):
                if (x - tx) ** 2 + (y - ty) ** 2 < d * d: return True
    return False
def add(x, y, zone):
    w, (hmin, hmax), _ = ZONES[zone]; nm = list(w); p = np.array([w[n] for n in nm]); sp = nm[int(rng.choice(len(nm), p=p / p.sum()))]
    h = float(rng.uniform(hmin, hmax))
    trees.append(dict(species=sp, x=round(float(x), 2), y=round(float(y), 2), yaw_deg=round(float(rng.uniform(0, 360)), 1), scale=round(h / SPECIES[sp], 4), height_m=round(h, 2), zone=zone))
    grid.setdefault((int(math.floor(x / CELL)), int(math.floor(y / CELL))), []).append((x, y))
def scatter(zone, xr, yr, inside, tries_per_m2):
    dmin = ZONES[zone][2]; n = int((xr[1] - xr[0]) * (yr[1] - yr[0]) * tries_per_m2)
    for _ in range(n):
        x, y = rng.uniform(*xr), rng.uniform(*yr)
        if abs(x) > HALF - 4 or abs(y) > HALF - 4 or not inside(x, y): continue
        if abs(x - e40) < 300 and abs(y - 40) < 120 and path_dist(x, y) < PATH_W / 2 + 2.0: continue     # keep the path clear
        if not near(x, y, dmin): add(x, y, zone)
B = HALF - 4
scatter("edge_canopy", (0, 100), (-B, B), lambda x, y: 0 <= x - edge(y) < 22, 0.8)
scatter("forest_inner", (15, 170), (-B, B), lambda x, y: 22 <= x - edge(y) < 90, 0.5)
scatter("forest_deep", (100, B), (-B, B), lambda x, y: x - edge(y) >= 90, 0.06)
scatter("edge_understory", (-10, 85), (-B, B), lambda x, y: -3 <= x - edge(y) < 12, 0.8)
scatter("edge_outlier", (-60, 70), (-B, B), lambda x, y: -30 <= x - edge(y) < -5 and rng.random() < 0.25, 0.02)
scatter("field_far_line", (-B, FIELD_END), (-B, B), lambda x, y: True, 0.15)
scatter("field_far_line", (FIELD_END, 70), (-B, B), lambda x, y: abs(y) > 405 and x - edge(y) < 0, 0.15)
# undergrowth at the forest edge (NVIDIA shrub / tall grass models): a thin band at the tree line only (privet just inside it, a few
# switchgrass clumps right at it), nothing out in the open field
undergrowth = []; ugrid = {}
def unear(x, y, d):
    i, j = int(x // 2), int(y // 2)
    return any((x - a) ** 2 + (y - b) ** 2 < d * d for ii in range(i - 2, i + 3) for jj in range(j - 2, j + 3) for (a, b) in ugrid.get((ii, jj), ()))
for kind, (d0, d1), dmin, (h0, h1), n in (("Privet", (0, 8), 4.5, (0.9, 2.0), 9000), ("Switchgrass", (-1.5, 2.5), 3.0, (0.6, 1.1), 7000)):
    for _ in range(n):
        y = rng.uniform(-B, B); x = float(edge(y)) + rng.uniform(d0, d1)
        if path_dist(x, y) < PATH_W / 2 + 0.8 or unear(x, y, dmin) or near(x, y, 1.2): continue
        undergrowth.append(dict(kind=kind, x=round(x, 2), y=round(float(y), 2), yaw_deg=round(float(rng.uniform(0, 360)), 1), height_m=round(float(rng.uniform(h0, h1)), 2)))
        ugrid.setdefault((int(x // 2), int(y // 2)), []).append((x, y))
paths = [dict(width_m=PATH_W, kind="dirt", points=np.round(PATH_PTS, 2).tolist())]
# rendered trees (tools/trees_nc.py) from the same edge / path / undergrowth the layout stores (so `python trees_nc.py layout.json` gives the same trees)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import trees_nc
_pp = np.round(PATH_PTS, 2); _ey, _ex = EDGE_Y[::2].round(1), EDGE_X[::2].round(2)
render_trees, clearings = trees_nc.build(lambda y: np.interp(y, _ey, _ex), FIELD_END, lambda x, y: float(np.min(np.hypot(_pp[:, 0] - x, _pp[:, 1] - y))), PATH_W, HALF, undergrowth)
layout = dict(scene="forest_field", units="metres, z up, scene centre at origin; ground plane z=0 spans +-450 m", trees=render_trees, clearings=clearings, paths=paths, undergrowth=undergrowth,
              forest_edge=dict(note="forest for x > edge(y); open field for FIELD_END < x < edge(y)", y=EDGE_Y[::2].round(1).tolist(), x=EDGE_X[::2].round(2).tolist()),
              field=dict(x_min=FIELD_END, note="open grass field, no trees except a few edge outliers within 30 m of the edge"),
              trees_note="tools/trees_nc.py (NC Piedmont-style mix; TREES.md). Ground masks / leaf litter use the earlier fixed scatter in make_park.py and are unchanged.")
json.dump(layout, open(os.path.join(OUT, "park_layout.json"), "w"), indent=1)
print("trees", trees_nc.summary(render_trees), "clearings", len(clearings), "(ground litter from", len(trees), "fixed-scatter trees)",
      "undergrowth", {k: sum(u["kind"] == k for u in undergrowth) for k in ("Privet", "Switchgrass")})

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
# colour grade towards an unmown meadow: green, yellow and dry-brown regions
lush = np.array([0.80, 1.04, 0.86], np.float32); dry = np.array([0.84, 0.98, 1.03], np.float32)   # BGR multipliers (dry = straw yellow-brown)
DRY = 1 / (1 + np.exp(-1.6 * (fbm(60, seed=4) + 0.35 * fbm(12, oct=3, seed=31))))                  # 0 lush .. 1 dry (also drives the grass tint)
m = (1 - DRY)[..., None]; img = img * (m * lush + (1 - m) * dry)
img *= (1 + 0.07 * fbm(30, seed=5))[..., None]
ys, xs = np.mgrid[0:S, 0:S].astype(np.float32); X = -HALF + (xs + 0.5) * PX; Y = HALF - (ys + 0.5) * PX   # image top = +y (USD st convention)
DEPTH = X - edge(Y)                                                         # >0 inside the forest
# meadow density (clumping) and bare / dirt patches: no mowing stripes, no mown track (the dirt path is the only track)
DENS = 1 / (1 + np.exp(-(1.5 * fbm(16, oct=4, seed=32) + 0.8 * fbm(4, oct=3, seed=33) + 0.9)))      # 0 bare .. 1 dense
bare = np.clip((0.07 - DENS) / 0.04, 0, 1) * (DEPTH < -2)                                              # a few small weedy-dirt spots
def lowres4(a, n=4096): return cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
GM = dict(dry=lowres4(DRY), bare=lowres4(cv2.GaussianBlur(bare.astype(np.float32), (0, 0), 0.25 / PX)))       # masks for the PBR ground material                                              # bare dirt patches in the field
th = (np.clip(DENS * 1.3, 0, 1) * (DEPTH < -1))[..., None]                                             # green-brown thatch between dense clumps
img = img * (1 + th * (np.array([0.80, 0.97, 0.78], np.float32) - 1))
bb = (cv2.GaussianBlur(bare.astype(np.float32), (0, 0), 0.3 / PX) * (0.75 + 0.25 * np.clip(fbm(0.8, oct=2, seed=34), -1, 1)))[..., None]
img = img * (1 - 0.85 * bb) + (D * np.array([0.82, 0.90, 0.98], np.float32)) * 0.85 * bb
img *= (1 - 0.10 * (1 - DENS) * (DEPTH < 0))[..., None]                                                 # sparse grass: a little darker / earthier
def lowres(a, n=1800): return cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).astype(np.float16)
np.savez_compressed(os.path.join(OUT, "meadow_maps.npz"), density=lowres(DENS), dry=lowres(DRY), bare=lowres(bare),
                    note="0.5 m/px over +-450 m, row 0 = +y (image convention); used by tools/grass.py")
del bare, bb
# leaf litter / shade under tree canopies
lit = np.zeros((S, S), np.float32)
for t in trees:
    c = (int((t["x"] + HALF) / PX), int((HALF - t["y"]) / PX)); rad = max(3, int(0.28 * t["height_m"] / PX))
    cv2.circle(lit, c, rad, 1.0, -1)
lit = cv2.GaussianBlur(lit, (0, 0), 3.0 / PX) * (0.6 + 0.4 * (fbm(8, seed=6) > 0))
print("litter frac", float((lit > 0.3).mean())); lit = np.clip(lit, 0, 1)[..., None]; img = img * (1 - 0.6 * lit) + D * 0.7 * (0.6 * lit)
GM["forest"] = lowres4(np.clip((DEPTH - 1.0 + 2.5 * fbm(4.0, oct=3, seed=40)) / 7.0, 0, 1)); GM["lit"] = lowres4(lit[..., 0])
fl = np.clip((DEPTH - 2) / 10, 0, 1)[..., None]; img = img * (1 - fl) + (0.55 * D + 0.25 * img) * fl     # forest floor: leaf litter, shaded (grass fades 2-12 m in)
moss = (np.clip(fbm(3.0, oct=3, seed=35) - 0.9, 0, 1) * np.clip((DEPTH - 8) / 10, 0, 1))[..., None]                         # moss patches deeper in the forest
img = img * (1 - 0.5 * moss) + img * np.array([0.75, 1.15, 0.85], np.float32) * 0.5 * moss
del DEPTH
lum = img.mean(2, keepdims=True); ref = np.percentile(lum, 60); hi = np.maximum(lum - ref, 0)
img = img - hi * 0.55                                                    # compress pale patches (they read as fog under overcast light)
# dirt path: noisy edges, compacted darker dirt, two worn ruts, a little grass in the middle strip
pm = np.zeros((S, S), np.uint8)
for p in paths:
    P = np.array(p["points"]); q = np.stack([(P[:, 0] + HALF) / PX, (HALF - P[:, 1]) / PX], 1).astype(np.int32)
    cv2.polylines(pm, [q], False, 255, 1, cv2.LINE_8)
dist = cv2.distanceTransform(255 - pm, cv2.DIST_L2, 5).astype(np.float32) * PX; del pm      # metres to the path centre line
edge_n = 0.25 * fbm(1.5, oct=3, seed=21) + 0.12 * fbm(0.4, oct=2, seed=22)                    # ragged path border
core = np.clip((PATH_W / 2 + edge_n - dist) / 0.25, 0, 1)                                     # 1 on the path, soft 25 cm border
rut = np.exp(-((dist - 0.5) / 0.16) ** 2) * core
mid = np.exp(-(dist / 0.18) ** 2) * core * np.clip(0.5 + 0.8 * fbm(2.0, oct=2, seed=23), 0, 1)  # grass tufts in the middle strip
dirt = D * np.array([0.78, 0.86, 0.95], np.float32) * (1 - 0.18 * rut[..., None]) * (1 + 0.06 * fbm(0.6, oct=2, seed=24))[..., None]
c = core[..., None]; img = img * (1 - c) + dirt * c; m_ = (0.55 * mid)[..., None]; img = img * (1 - m_) + Ls[1] * 0.9 * m_
GM["path"] = lowres4(np.clip((PATH_W / 2 + edge_n - dist) / 0.6 + 0.5, 0, 1))                          # worn path, 60 cm soft border
GM["shoulder"] = lowres4(np.exp(-((dist - PATH_W / 2 - 0.35) / 0.8) ** 2) * np.clip(0.55 + 0.6 * fbm(1.2, oct=3, seed=41), 0, 1))
np.save(os.path.join(OUT, "path_mask_lowres.npy"), cv2.resize(core, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float16))
del dist, core, rut, mid, dirt, c, m_
img += np.random.default_rng(7).normal(0, 3, img.shape).astype(np.float32)
img = np.clip(img, 0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(OUT, "park_ground.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(os.path.join(OUT, "park_ground_preview.jpg"), cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA))
print("texture", S, "px", round(PX * 100, 2), "cm/px")
# ---------------- PBR ground material masks + seamless noise (tools/ground_mdl.py) ----------------
GDIR = os.path.join(os.path.dirname(os.path.abspath(OUT)), "ground"); os.makedirs(GDIR, exist_ok=True)
fieldside = np.clip(1 - GM["forest"], 0, 1)
dirtm = np.clip(np.maximum(GM["bare"], 0.85 * GM["shoulder"]) * (1 - GM["path"]), 0, 1)
forestm = np.clip(np.maximum(GM["forest"], 0.75 * GM["lit"] * fieldside), 0, 1)
drym = np.clip(GM["dry"] * 1.1 - 0.15, 0, 1) * fieldside
mask = np.stack([forestm, dirtm, GM["path"], drym], -1)                                           # BGRA on disk = R path, G dirt, B forest, A dry
cv2.imwrite(os.path.join(GDIR, "ground_mask.png"), np.clip(mask * 255 + 0.5, 0, 255).astype(np.uint8))
def seamless(n, cycles, seed):
    r = np.random.default_rng(seed); F = np.fft.fft2(r.normal(0, 1, (n, n))); k = np.fft.fftfreq(n) * n; K = np.hypot(*np.meshgrid(k, k))
    g = np.real(np.fft.ifft2(F * np.exp(-(K / cycles) ** 2))); u = np.argsort(np.argsort(g.ravel())).reshape(n, n) / (n * n - 1.0)
    return u                                                                                     # uniform 0..1, tiles seamlessly
nz = np.stack([seamless(1024, 4, 52), seamless(1024, 9, 51), seamless(1024, 10, 50), seamless(1024, 8, 53)], -1)   # BGRA: B forest sel, G sel2, R sel1, A macro
cv2.imwrite(os.path.join(GDIR, "ground_noise.png"), np.clip(nz * 255 + 0.5, 0, 255).astype(np.uint8))
print("ground masks", os.path.join(GDIR, "ground_mask.png"), "path", round(float((GM["path"] > 0.5).mean()), 5), "dirt", round(float((dirtm > 0.5).mean()), 5),
      "forest", round(float((forestm > 0.5).mean()), 3), "dry", round(float((drym > 0.5).mean()), 3))
