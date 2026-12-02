"""Tree layout for the forest-field scene, modelled on North Carolina Piedmont forest edges (see TREES.md).
Only the trees are built here; the ground texture, ground masks, meadow grass, dirt path and edge undergrowth come from
make_park.py and are not changed by this file.

Look we aim for (qualitative, from the references in TREES.md):
  * pine-dominated stands (loblolly / shortleaf type: tall straight trunks, crowns high up, light under the canopy)
    next to mixed upland hardwood stands (oaks, red maple, beech, ash, a few sycamores), with a mixed transition between them;
  * a layered edge towards the field: eastern red cedar, young pines, dogwood and small hardwoods in front of the taller canopy,
    edge trees leaning a little towards the open field;
  * irregular spacing: clumps, sparse patches and canopy gaps (tree-fall gaps / small clearings) with open sky above;
  * a few open-grown trees standing alone in the field along its sides / near the edge (not in the middle of the views).

Models: NVIDIA Omniverse vegetation assets (assets/trees). Sweetgum, tulip poplar and true loblolly / longleaf pine models are not
in that library: "Yellow_Pine" stands in for the southern yellow pines, and oaks / maples / ash fill the hardwood canopy.
Per tree: species, height (realistic range per species and layer), yaw, crown width factor (sxy), lean (deg + direction),
leaf tint variant (0..N-1, applied as an OmniPBR diffuse_tint on the leaf shaders by gen_fma_v2.py), crown radius / crown base.
Neighbours never share the same (species, tint) and get different sizes and yaws.
Deterministic for a given seed. build() is called by make_park.py; `python trees_nc.py <park_layout.json>` rewrites only the
"trees" / "clearings" entries of an existing layout (same result as re-running make_park.py)."""
import math, json, sys
import numpy as np

# native model height (m, bounding box), crown radius / height, crown base / height (lowest live foliage, approximate)
MODELS = {
    "Yellow_Pine":    (27.0, 0.26, 0.45),
    "Red_Cedar":      (3.07, 0.17, 0.02),
    "Black_Oak":      (19.7, 0.45, 0.22),
    "Red_Oak":        (21.3, 0.42, 0.22),
    "Shumard_Oak":    (11.4, 0.37, 0.20),
    "Scarlet_Oak":    (12.75, 0.32, 0.22),
    "Red_Maple":      (10.8, 0.40, 0.25),
    "Sugar_Maple":    (13.0, 0.29, 0.20),
    "American_Beech": (6.0, 0.27, 0.20),
    "Sycamore":       (20.6, 0.35, 0.30),
    "White_Ash":      (9.56, 0.32, 0.28),
    "Red_Ash":        (8.4, 0.28, 0.28),
    "Fraxinus":       (5.34, 0.35, 0.25),
}
CONIFER_LOW = {"Red_Cedar"}                      # foliage down to the ground
# scene height range (m) per species and layer
H_CANOPY = {"Yellow_Pine": (20, 31), "Black_Oak": (17, 27), "Red_Oak": (17, 27), "Shumard_Oak": (15, 25), "Scarlet_Oak": (15, 24),
            "Red_Maple": (12, 21), "Sugar_Maple": (14, 22), "Sycamore": (19, 29), "White_Ash": (13, 21), "Red_Ash": (11, 19), "American_Beech": (12, 18)}
H_UNDER = {"Red_Cedar": (4, 11), "American_Beech": (5, 11), "Fraxinus": (4.5, 9), "Red_Maple": (6, 12),
           "Yellow_Pine": (7, 14), "Sugar_Maple": (6, 11), "Red_Ash": (6, 11)}
PINE = {"Yellow_Pine": 0.82, "Red_Maple": 0.07, "Red_Oak": 0.04, "Black_Oak": 0.04, "Sugar_Maple": 0.03}
HARD = {"Black_Oak": 0.17, "Red_Oak": 0.12, "Shumard_Oak": 0.13, "Scarlet_Oak": 0.13, "Red_Maple": 0.13, "Sugar_Maple": 0.06,
        "Red_Ash": 0.07, "White_Ash": 0.025, "Sycamore": 0.03, "American_Beech": 0.045, "Yellow_Pine": 0.07}
EDGE = {"Yellow_Pine": 0.30, "Red_Maple": 0.16, "Black_Oak": 0.13, "Red_Oak": 0.08, "Shumard_Oak": 0.09, "Scarlet_Oak": 0.09,
        "Red_Ash": 0.08, "Sugar_Maple": 0.05, "White_Ash": 0.02}          # sycamore (browner leaves) only inside the forest
UNDER = {"Red_Cedar": 0.30, "American_Beech": 0.18, "Fraxinus": 0.18, "Red_Maple": 0.14, "Yellow_Pine": 0.12,
         "Sugar_Maple": 0.04, "Red_Ash": 0.04}          # (the NVIDIA Dogwood model ships red autumn leaves only: not used)
FIELD = {"Black_Oak": 0.35, "Red_Oak": 0.2, "Yellow_Pine": 0.2, "Red_Cedar": 0.15, "Shumard_Oak": 0.1}
TINTS = [(1.0, 1.0, 1.0), (0.84, 0.94, 0.78), (1.06, 1.04, 0.84), (0.92, 0.90, 0.84)]   # neutral, deep green, yellow-green, olive / dull


class _Noise:
    """smooth 2D noise: a sum of random plane waves (deterministic, no lattice)."""
    def __init__(self, rng, scale_m, k=10):
        a = rng.uniform(0, 2 * math.pi, k); f = (2 * math.pi / scale_m) * rng.uniform(0.6, 1.5, k)
        self.kx, self.ky, self.ph = f * np.cos(a), f * np.sin(a), rng.uniform(0, 2 * math.pi, k); self.n = math.sqrt(k / 2)
    def __call__(self, x, y): return float(np.sum(np.cos(self.kx * x + self.ky * y + self.ph)) / self.n)


def build(edge, field_end, path_dist, path_w, half=450.0, undergrowth=(), seed=20261202):
    rng = np.random.default_rng(seed); B = half - 4
    stand_n, dens_n, dens2_n, gap_n = _Noise(rng, 260), _Noise(rng, 70), _Noise(rng, 25), _Noise(rng, 9, 6)
    def stand(x, y):            # >0.3 pine stand, <-0.25 hardwood, between: mixed
        return stand_n(x, y)
    # ---- clearings / canopy gaps: guaranteed ones in the camera band (|y| < 150, 8-40 m behind the edge), random ones elsewhere
    clear = []
    yy = np.linspace(-140, 140, 9) + rng.uniform(-10, 10, 9)
    for y in yy:
        clear.append((float(edge(y)) + float(rng.uniform(10, 36)), float(y), float(rng.uniform(7, 11)), "camera_band"))
    for _ in range(int(2 * B * (B - 60) / 9000)):     # tree-fall gaps / small clearings through the whole forest
        y = float(rng.uniform(-B, B)); x = float(rng.uniform(float(edge(y)) + 15, B))
        clear.append((x, y, float(rng.uniform(5, 13)), "gap"))
    for _ in range(14):                               # gaps in the far tree lines (sky visible through the line)
        if rng.random() < 0.6: x, y = float(rng.uniform(-B, field_end - 3)), float(rng.uniform(-380, 380))
        else: x, y = float(rng.uniform(field_end, 0)), float(rng.choice([-1, 1]) * rng.uniform(410, B))
        clear.append((x, y, float(rng.uniform(5, 11)), "line_gap"))
    C = np.array([(c[0], c[1], c[2]) for c in clear])
    def in_gap(x, y, crown=5.0):
        """trunk too close to a clearing: the clearing radius (ragged border, +-15 %) plus room for the tree's crown."""
        d = np.hypot(C[:, 0] - x, C[:, 1] - y)
        return bool(np.any(d < C[:, 2] * (1 + 0.15 * float(np.clip(gap_n(x, y), -1, 1))) + crown))
    UG = np.array([(u["x"], u["y"]) for u in undergrowth]) if len(undergrowth) else np.zeros((0, 2))
    trees, grid, CELL = [], {}, 4.0
    def near(x, y, d):
        i, j = int(math.floor(x / CELL)), int(math.floor(y / CELL)); r = int(math.ceil(d / CELL)); out = []
        for a in range(i - r, i + r + 1):
            for b in range(j - r, j + r + 1):
                for k in grid.get((a, b), ()):
                    t = trees[k]
                    if (x - t["x"]) ** 2 + (y - t["y"]) ** 2 < d * d: out.append(k)
        return out
    def pick(w, x, y, avoid):
        nm = list(w); p = np.array([w[n] for n in nm], float)
        for k in avoid:                                    # neighbours of the same species -> less likely (mixing)
            s = trees[k]["species"]
            if s in nm: p[nm.index(s)] *= 0.6
        return nm[int(rng.choice(len(nm), p=p / p.sum()))]
    def add(x, y, zone, w, hr_tab, lean_to=None):
        nb = near(x, y, 9.0); sp = pick(w, x, y, nb)
        h0, h1 = hr_tab.get(sp) or H_CANOPY.get(sp) or H_UNDER[sp]; h = float(rng.uniform(h0, h1))
        hn, cr, cb = MODELS[sp]
        for k in nb:                                       # same species next to each other: different height
            if trees[k]["species"] == sp and abs(trees[k]["height_m"] - h) < 0.12 * h: h = float(np.clip(h * rng.choice([0.82, 1.18]), h0, h1))
        used = {trees[k]["tint"] for k in nb if trees[k]["species"] == sp}
        free = [i for i in range(len(TINTS)) if i not in used] or list(range(len(TINTS)))
        tint = int(rng.choice(free)); sxy = float(rng.uniform(0.82, 1.18))
        if lean_to is not None: lean, laz = float(rng.uniform(1.5, 6.0)), float(lean_to + rng.uniform(-30, 30))
        else: lean, laz = float(abs(rng.normal(0, 1.6))), float(rng.uniform(0, 360))
        if sp == "Yellow_Pine": lean = min(lean, 3.5)
        s = h / hn
        trees.append(dict(species=sp, x=round(float(x), 2), y=round(float(y), 2), yaw_deg=round(float(rng.uniform(0, 360)), 1), scale=round(s, 4),
                          height_m=round(h, 2), zone=zone, sxy=round(sxy, 3), lean_deg=round(lean, 2), lean_az_deg=round(laz % 360, 1), tint=tint,
                          crown_r_m=round(cr * h * sxy, 2), crown_base_m=round(cb * h, 2)))
        grid.setdefault((int(math.floor(x / CELL)), int(math.floor(y / CELL))), []).append(len(trees) - 1)
    def ok(x, y, dmin, gaps=True, among=None, dall=0.0):
        """free spot: no tree within dmin (only trees accepted by among(t), if given; then any tree within dall)."""
        if abs(x) > B or abs(y) > B: return False
        if abs(x - float(edge(40.0))) < 320 and abs(y - 40) < 140 and path_dist(x, y) < path_w / 2 + 2.0: return False   # path stays clear
        if gaps and in_gap(x, y): return False
        if len(UG) and np.any(np.hypot(UG[:, 0] - x, UG[:, 1] - y) < 0.9): return False
        if among is None: return not near(x, y, dmin)
        return not any(among(trees[k]) for k in near(x, y, dmin)) and not near(x, y, dall)
    def mix(x, y, depth):
        s = stand(x, y)
        if depth < 14: return EDGE
        if s > 0.3: return PINE
        if s < -0.25: return HARD
        f = (s + 0.25) / 0.55; return {k: f * PINE.get(k, 0) + (1 - f) * HARD.get(k, 0) for k in sorted(set(PINE) | set(HARD))}
    def spacing(x, y, base):     # variable density: denser clumps and sparse patches (0.7x .. 1.9x the base spacing)
        v = 0.65 * dens_n(x, y) + 0.35 * dens2_n(x, y); return base * float(np.clip(1.2 + 0.45 * v, 0.7, 1.9))
    def scatter(zone, xr, yr, inside, per_m2, base, wfun, hr_tab=H_CANOPY, lean=None, among=None, dall=0.0):
        n = int((xr[1] - xr[0]) * (yr[1] - yr[0]) * per_m2)
        for _ in range(n):
            x, y = float(rng.uniform(*xr)), float(rng.uniform(*yr))
            if not inside(x, y): continue
            dep = x - float(edge(y)); d = spacing(x, y, base)
            if stand(x, y) > 0.3 and dep >= 14: d *= 1.15                  # pine stands: a little more open
            if ok(x, y, d, among=among, dall=dall): add(x, y, zone, wfun(x, y, dep), hr_tab, lean(x, y) if lean else None)
    def field_dir(x, y):          # lean of edge trees: towards the field (-x side, normal to the edge)
        d = (float(edge(y + 2)) - float(edge(y - 2))) / 4; return math.degrees(math.atan2(d, -1.0))
    scatter("edge_canopy", (0, 110), (-B, B), lambda x, y: 0 <= x - edge(y) < 14, 1.0, 4.4, mix, lean=field_dir)
    scatter("forest_inner", (10, 180), (-B, B), lambda x, y: 14 <= x - edge(y) < 90, 0.6, 5.0, mix)
    scatter("forest_deep", (90, B), (-B, B), lambda x, y: x - edge(y) >= 90, 0.07, 9.0, mix)
    # Matérn-type clumps: 2-4 stems close together (sprout clumps / regeneration) in the hardwood and mixed parts
    for _ in range(int(2 * B * 160 / 900)):
        y = float(rng.uniform(-B, B)); x = float(edge(y)) + float(rng.uniform(10, 170))
        if stand(x, y) > 0.3 or in_gap(x, y): continue
        for _k in range(int(rng.integers(2, 5))):
            a = rng.uniform(0, 2 * math.pi); r = rng.uniform(2.6, 4.2); xx, yy_ = x + r * math.cos(a), y + r * math.sin(a)
            if ok(xx, yy_, 2.6): add(xx, yy_, "clump", HARD, H_CANOPY)
    # understory: cedars / dogwood / young pines in front of and just inside the edge, sparse midstory inside the forest
    scatter("edge_understory", (-12, 95), (-B, B), lambda x, y: -4 <= x - edge(y) < 10, 0.7, 3.4, lambda x, y, d: UNDER, H_UNDER, lean=field_dir,
            among=lambda t: t["height_m"] < 12, dall=2.2)
    scatter("midstory", (10, 180), (-B, B), lambda x, y: 14 <= x - edge(y) < 90, 0.12, 7.0, lambda x, y, d: UNDER, H_UNDER,
            among=lambda t: t["height_m"] < 12, dall=2.8)
    # edge outliers a few metres into the field (old-field cedars / young pines), sparse
    scatter("edge_outlier", (-60, 80), (-B, B), lambda x, y: -14 <= x - edge(y) < -5 and rng.random() < 0.3, 0.02, 16.0,
            lambda x, y, d: {"Red_Cedar": 0.45, "Yellow_Pine": 0.3, "Red_Maple": 0.15, "Black_Oak": 0.1}, H_UNDER,
            among=lambda t: t["zone"] == "edge_outlier", dall=4.0)
    # far tree line and side lines of the field: irregular density, mixed, gaps (line_gap clearings)
    farmix = lambda x, y, d: {k: 0.5 * PINE.get(k, 0) + 0.5 * HARD.get(k, 0) for k in sorted(set(PINE) | set(HARD))}
    scatter("field_far_line", (-B, field_end), (-B, B), lambda x, y: True, 0.16, 6.2, farmix)
    scatter("field_far_line", (field_end, 70), (-B, B), lambda x, y: abs(y) > 405 and x - edge(y) < 0, 0.16, 6.2, farmix)
    scatter("far_line_understory", (-B, field_end + 4), (-B, B), lambda x, y: x > field_end - 12, 0.05, 4.0, lambda x, y, d: UNDER, H_UNDER,
            among=lambda t: t["height_m"] < 12, dall=2.2)
    # a few open-grown trees alone in the field: along its sides (|y| 190-380) or 20-35 m in front of the edge, never in the
    # middle of the field where the horizon_split cameras look; well away from the path
    n_f = 0
    for _ in range(4000):
        if n_f >= 9: break
        if rng.random() < 0.65: y = float(rng.choice([-1, 1]) * rng.uniform(190, 380)); x = float(rng.uniform(field_end + 40, float(edge(y)) - 30))
        else: y = float(rng.uniform(-380, 380)); x = float(edge(y)) - float(rng.uniform(20, 35))
        if path_dist(x, y) < 30 or not ok(x, y, 45.0, gaps=False): continue
        add(x, y, "field_tree", FIELD, {"Black_Oak": (13, 20), "Red_Oak": (13, 20), "Yellow_Pine": (15, 24), "Red_Cedar": (6, 11), "Shumard_Oak": (12, 18)})
        trees[-1]["sxy"] = round(float(rng.uniform(1.05, 1.25)), 3)           # open-grown: wider crowns
        trees[-1]["crown_r_m"] = round(MODELS[trees[-1]["species"]][1] * trees[-1]["height_m"] * trees[-1]["sxy"], 2); n_f += 1
    clearings = [dict(x=round(c[0], 2), y=round(c[1], 2), r_m=round(c[2], 2), kind=c[3]) for c in clear]
    return trees, clearings


def summary(trees):
    from collections import Counter
    return dict(n=len(trees), zones=dict(Counter(t["zone"] for t in trees)), species=dict(Counter(t["species"] for t in trees)))


if __name__ == "__main__":
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    L = json.load(open(sys.argv[1])); ey, ex = np.array(L["forest_edge"]["y"]), np.array(L["forest_edge"]["x"])
    P = np.array(L["paths"][0]["points"]); W = L["paths"][0]["width_m"]
    edge = lambda y: np.interp(y, ey, ex)
    pd = lambda x, y: float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)))
    T, CL = build(edge, float(L["field"]["x_min"]), pd, W, 450.0, L.get("undergrowth", []))
    L["trees"], L["clearings"] = T, CL; L.pop("zones_note", None)
    L["trees_note"] = "tools/trees_nc.py (NC Piedmont-style mix; TREES.md). Ground masks / leaf litter use the earlier fixed scatter in make_park.py and are unchanged."
    json.dump(L, open(sys.argv[1], "w"), indent=1); print(summary(T), "clearings", len(CL))
