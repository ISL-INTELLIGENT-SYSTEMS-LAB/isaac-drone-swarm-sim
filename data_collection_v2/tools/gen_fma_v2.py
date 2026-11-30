"""fma_dataset_v2 generator, forest-field scene (dense forest edge opening onto a large grass field), drones plus distractors (birds, small planes, helicopters), weather overlays.
Isaac Sim 6.2 + Replicator. One sequence = one static 4-camera rig x FRAMES time steps; every camera is also a normal single-camera clip.
Per camera and frame: rgb (with the weather overlay), rgb_clean (same render without overlay), distance_to_image_plane depth,
masks (drone ids only, 1..N), masks_all (drones 1..N plus distractors: bird 1001+, plane 2001+, helicopter 3001+), camera_params.
Per frame: 3D pose of every drone and every distractor. Pairs / clusters are written by postprocess.py after each sequence.
env: SEQ_START, SEQ_END, OUT (default <root>/data), FRAMES (60), RT (4), SEED (20261201), REPO_TOOLS (drone kit's common.py; read only),
NV_RADIUS (120 m: trees this close to a camera use the NVIDIA models, the rest are proxies), NV_MAX (200).
FMA_SHOWCASE=1 (set by showcase.py): build the same scene, then render the clean stills of showcase_stills.py instead of sequences.
Resumable: a sequence with meta.json is skipped."""
import os, sys, json, time, math, shutil
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.environ["DRONE_SCENE_ROOT"] = os.path.join(ROOT, "cache")
os.environ.setdefault("COLOR_MODE", "random")
REPO_TOOLS = os.environ.get("REPO_TOOLS") or (os.path.join(ROOT, "..", "ds_tools") if os.path.isdir(os.path.join(ROOT, "..", "ds_tools")) else r"A:\ISL-Research\isaac-drone-swarm-sim\ds_tools")
sys.path.insert(0, HERE); sys.path.insert(1, REPO_TOOLS)
from isaacsim import SimulationApp
SHOWCASE = os.environ.get("FMA_SHOWCASE") == "1"
W, H = (int(os.environ.get("SHOW_W", "1600")), int(os.environ.get("SHOW_H", "900"))) if SHOWCASE else (1280, 720)
app = SimulationApp({"headless": True, "width": W, "height": H})
import numpy as np
from common import ASSETS, make_pool, settle, log, peak, quat_from_euler_deg, sample_appearance, short_ap, open_layer, look_at_matrix, appearance_env, parse_mix
import omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Gf, Sdf
from PIL import Image
import fma_geom as G, weather as WX, distractors as DX

S0, S1 = int(os.environ.get("SEQ_START", "0")), int(os.environ.get("SEQ_END", "54"))
OUT = os.environ.get("OUT", os.path.join(ROOT, "data")); FR = int(os.environ.get("FRAMES", "60")); RT = int(os.environ.get("RT", "4"))
SEED = int(os.environ.get("SEED", "20261201")); FPS = 10.0; NCAM = int(os.environ.get("NCAM", "1")) if SHOWCASE else 4; LIGHT_SCALE = float(os.environ.get("LIGHT_SCALE", "1.0"))
S3 = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Skies/"
SKIES = {  # sky category -> HDRIs (Poly Haven HDRIs, CC0, hosted on NVIDIA's content server)
    "clear": ["Clear/noon_grass_4k.hdr", "Clear/qwantani_4k.hdr", "Clear/syferfontein_18d_clear_4k.hdr", "Clear/mealie_road_4k.hdr", "Clear/white_cliff_top_4k.hdr"],
    "cloudy": ["Cloudy/kloofendal_48d_partly_cloudy_4k.hdr", "Cloudy/champagne_castle_1_4k.hdr", "Cloudy/table_mountain_1_4k.hdr", "Cloudy/lakeside_4k.hdr"],
    "overcast": ["Storm/approaching_storm_4k.hdr", "Cloudy/table_mountain_1_4k.hdr", "Cloudy/champagne_castle_1_4k.hdr"],
    "dusk": ["Clear/signal_hill_sunrise_4k.hdr", "Evening/evening_road_01_4k.hdr"],
}
SKY_CATS = list(SKIES); OVERLAYS = ["none", "haze", "none", "fog", "rain_light", "rain_heavy"]; DX_LEVELS = ["none", "few", "many"]
VIEWS = ["up", "horizon", "down"]; DENS = {"sparse": (1, 10), "medium": (11, 50), "dense": (51, 150)}; PER = 6
PARK = json.load(open(os.path.join(ROOT, "assets", "park", "park_layout.json")))
TREES_XYH = np.array([[t["x"], t["y"], t["height_m"]] for t in PARK["trees"]])
EDGE_Y, EDGE_X = np.array(PARK["forest_edge"]["y"]), np.array(PARK["forest_edge"]["x"]); FIELD_END = float(PARK["field"]["x_min"])
def edge_x(y): return float(np.interp(y, EDGE_Y, EDGE_X))
def edge_frame(y):
    """forest edge point at y, unit tangent (+y direction) and unit normal pointing into the field (-x side)."""
    d = (edge_x(y + 2) - edge_x(y - 2)) / 4; tg = np.array([d, 1.0, 0]) / math.hypot(d, 1.0); return np.array([edge_x(y), y, 0.0]), tg, np.array([-tg[1], tg[0], 0.0])
# keep-out height map (1 m grid): drones must stay above tree top + 2 m anywhere within a crown radius (0.3 h + 1.2 m) of a tree
TOP = np.zeros((900, 900), np.float32)
for tx_, ty_, th_ in TREES_XYH:
    r_ = 0.3 * th_ + 1.2; i0, i1 = int(max(0, ty_ + 450 - r_)), int(min(899, ty_ + 450 + r_)) + 1; j0, j1 = int(max(0, tx_ + 450 - r_)), int(min(899, tx_ + 450 + r_)) + 1
    yy, xx = np.mgrid[i0:i1, j0:j1]; inside = np.hypot(xx + 0.5 - 450 - tx_, yy + 0.5 - 450 - ty_) < r_
    TOP[i0:i1, j0:j1] = np.where(inside, np.maximum(TOP[i0:i1, j0:j1], th_ + 2.0), TOP[i0:i1, j0:j1])
def top_at(P):
    P = np.asarray(P, float); j = np.clip((P[..., 0] + 450).astype(int), 0, 899); i = np.clip((P[..., 1] + 450).astype(int), 0, 899); return TOP[i, j]
EDGE_MODES = ["none", "along", "out_of"]   # up / horizon views: drones anywhere, flying along the forest edge, or coming out over the forest

def specs():
    """54 sequences: view (up / horizon / down) x density (sparse / medium / dense) x 6. Index k 0-3 train, 4 val, 5 test."""
    out = []
    for vi, v in enumerate(VIEWS):
        for di, d in enumerate(DENS):
            for k in range(PER):
                g = vi * 3 + di; sky = SKY_CATS[(k + g) % 4]; ov = OVERLAYS[(k + 2 * g) % 6]
                if ov.startswith("rain") and sky == "clear": sky = "overcast"
                em = "none" if v == "down" else EDGE_MODES[(k + di) % 3]
                out.append(dict(seq_id=f"{v}_{d}_{k:02d}", view=v, density=d, k=k, split="train" if k < 4 else ("val" if k == 4 else "test"),
                                sky=sky, overlay=ov, distractor_level=DX_LEVELS[(2 * k + g + 1) % 3], edge_mode=em, seed=SEED + 1000 * g + k))
    return sorted(out, key=lambda s: (s["k"], VIEWS.index(s["view"]), list(DENS).index(s["density"])))
SPECS = specs()

def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def dir_from(el_deg, az_deg):
    e, a = math.radians(el_deg), math.radians(az_deg); return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
def basis(fwd):
    fwd = unit(fwd); up0 = np.array([0, 0, 1.0]) if abs(fwd[2]) < 0.995 else np.array([0, 1.0, 0])
    rt = unit(np.cross(fwd, up0)); up = np.cross(rt, fwd); return rt, up, fwd
def rotz(v, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

def tree_clear(p, margin=6.0):
    """True if point p is not inside / right next to a tree crown (cameras must not sit in a tree)."""
    d = np.hypot(TREES_XYH[:, 0] - p[0], TREES_XYH[:, 1] - p[1]); return not np.any((d < margin + 0.25 * TREES_XYH[:, 2]) & (p[2] < TREES_XYH[:, 2] + 3))

def sight_clear(a, b, n=40):
    """True if the segment a->b does not pass through a tree crown (crown = cylinder of radius 0.3 h from 0.25 h to h)."""
    P = np.linspace(a, b, n)[1:]; dx = P[:, None, 0] - TREES_XYH[None, :, 0]; dy = P[:, None, 1] - TREES_XYH[None, :, 1]; h = TREES_XYH[None, :, 2]
    hit = (np.hypot(dx, dy) < 0.3 * h + 1.0) & (P[:, None, 2] < h + 1.0) & (P[:, None, 2] > 0.25 * h - 1.0); return not hit.any()

def design_rig(sp, rng):
    for _ in range(80):
        rig = design_rig_once(sp, rng)
        if all(tree_clear(c["eye"]) for c in rig["cams"]) and all(sight_clear(np.asarray(c["eye"]), np.asarray(rig["Tdr"])) for c in rig["cams"]): return rig
    return rig

def design_rig_once(sp, rng):
    """Cameras stand in the open field (or above it for down views). Up / horizon views mostly face the forest edge."""
    hfov = float(rng.uniform(50, 72)); vfov = 2 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2) * H / W))
    view, mode = sp["view"], sp.get("edge_mode", "none"); drift = np.zeros(3)
    if view == "down":          # open flat field below (ground target at least 95 m from the forest edge)
        el = -float(rng.uniform(52, 80)); az = float(rng.uniform(0, 360)); dist = float(rng.uniform(70, 130))
        ty = float(rng.uniform(-150, 150)); T = np.array([rng.uniform(FIELD_END + 140, edge_x(ty) - 95), ty, 0.0]); fwd = dir_from(el, az); eye = T - fwd * dist
        d_dr = float(rng.uniform(0.3, 0.6)) * dist; Tdr = eye + fwd * d_dr
    else:
        up_ = view == "up"; y0 = float(rng.uniform(-140, 140))
        back = float(rng.uniform(35, 80) if mode != "none" else rng.uniform(35, 150)) if up_ else float(rng.uniform(45, 200) if mode != "none" else rng.uniform(50, 220))
        eye = np.array([edge_x(y0) - back, y0, rng.uniform(1.5, 12) if up_ else rng.uniform(1.5, 6)])
        if mode == "none":
            az = float(rng.uniform(-55, 55) if rng.random() < 0.65 else rng.uniform(0, 360)); el = float(rng.uniform(15, 55) if up_ else rng.uniform(2, 12))
            fwd = dir_from(el, az); d_dr = float(rng.uniform(30, 90) if up_ else rng.uniform(25, 80)); Tdr = eye + fwd * d_dr
            Tdr[2] = max(Tdr[2], 14.0 if up_ else 10.0)
        else:
            E, tg, nf = edge_frame(y0 + float(rng.uniform(-35, 35)))
            if mode == "along":   # in front of the tree line, below the canopy top, moving along it
                Tdr = E + nf * float(rng.uniform(9, 14)); Tdr[2] = float(rng.uniform(10, 18) if up_ else rng.uniform(7, 14))
                drift = tg * float(rng.uniform(2.5, 5.0)) * float(rng.choice([-1, 1]))
            else:                 # out of the forest: start above the canopy behind the edge, fly out over the field, descending a little
                Tdr = E + nf * float(rng.uniform(0, 8)); Tdr[2] = float(rng.uniform(27, 33))
                drift = nf * float(rng.uniform(5, 8)) + np.array([0, 0, -float(rng.uniform(0.5, 1.5))])
            dv = unit(Tdr - eye); el_t = math.degrees(math.asin(dv[2])); az = math.degrees(math.atan2(dv[1], dv[0])) + float(rng.uniform(-0.25, 0.25)) * hfov / 2
            el = (max(el_t + float(rng.uniform(0.3, 0.7)) * vfov / 2, min(15.0, el_t + 0.8 * vfov / 2)) if up_ else
                  float(np.clip(el_t + float(rng.uniform(-0.2, 0.3)) * vfov / 2, 1.0, 18.0)))
            fwd = dir_from(el, az); d_dr = float(np.linalg.norm(Tdr - eye))
        dist = d_dr; T = eye + fwd * dist
    R = 0.42 * d_dr * math.tan(math.radians(vfov) / 2)
    if mode != "out_of": Tdr[2] = max(Tdr[2], float(top_at(Tdr[:2])) + (0.6 * R if mode == "none" else 0.0))   # drone volume not inside the canopy
    cams = [dict(eye=eye, tgt=eye + fwd * dist, hfov=hfov, role="reference")]
    # cam1: same centre, rotated -> rotation-only pair with cam0 (high overlap)
    yaw = float(rng.choice([-1, 1]) * rng.uniform(8, 30)); pit = float(rng.choice([-1, 1]) * rng.uniform(3, 8))
    f1 = rotz(fwd, yaw); rt, up, _ = basis(f1); f1 = unit(f1 + math.tan(math.radians(pit)) * up)
    cams.append(dict(eye=eye.copy(), tgt=eye + f1 * dist, hfov=hfov, role="same_centre_rotated", yaw_deg=yaw, pitch_deg=pit))
    # cam2: short baseline, looks at the drone volume (medium overlap, parallax)
    rt, up, _ = basis(fwd); a = float(rng.uniform(0, 2 * math.pi)); b = float(rng.uniform(0.12, 0.35)) * d_dr
    e2 = eye + b * (math.cos(a) * rt + math.sin(a) * up)
    if sp["view"] != "down": e2[2] = max(1.5, e2[2])
    cams.append(dict(eye=e2, tgt=Tdr + rng.normal(0, 0.1 * R, 3), hfov=hfov * float(rng.uniform(0.85, 1.15)), role="short_baseline", baseline_m=b))
    # cam3: wide baseline around the drone volume (low overlap, strong viewpoint change)
    ang = float(rng.choice([-1, 1]) * rng.uniform(35, 70)); rel = eye - Tdr; e3 = Tdr + rotz(rel, ang) * float(rng.uniform(0.85, 1.2))
    if sp["view"] != "down": e3[2] = float(np.clip(e3[2], 1.5, 20))
    z3 = float(rng.uniform(0.5, 0.85)) if sp["view"] == "down" else float(rng.uniform(0.85, 1.2))   # down: cam3 also zooms in, so overlap drops
    cams.append(dict(eye=e3, tgt=Tdr + rng.normal(0, 0.25 * R, 3), hfov=hfov * z3, role="wide_baseline", orbit_deg=ang))
    for c in cams:
        c["focal_mm"] = 20.955 / 2 / math.tan(math.radians(c["hfov"]) / 2)
    return dict(cams=cams, Tdr=Tdr, R=R, ground_target=T, d_dr=d_dr, fwd0=fwd, edge_mode=mode, drift=drift)

def poisson_offsets(rng, n, radius, dmin, tries=40):
    pts = []
    while len(pts) < n:
        ok = False
        for _ in range(tries):
            p = rng.uniform(-1, 1, 3) * radius
            if np.linalg.norm(p / [1, 1, 0.6]) > radius: continue
            if all(np.linalg.norm(p - q) >= dmin for q in pts): ok = True; break
        if not ok: radius *= 1.08; continue
        pts.append(p)
    return np.array(pts)

def design_motion(sp, rig, N, rng):
    """Plain-Python trajectories (metres, world). Returns Pos (F,N,3), group (N,), events list."""
    F = FR; t = np.arange(F) / FPS; Tc = rig["Tdr"]; R = rig["R"]; rt, up, fwd = basis(rig["fwd0"])
    def in_vol(): return Tc + rng.uniform(-1, 1) * R * rt + rng.uniform(-1, 1) * 0.6 * R * up + rng.uniform(-0.5, 0.5) * R * fwd
    def rand_vel(scale): d = unit(rng.normal(0, 1, 3) * [1, 1, 0.35]); return d * scale * float(rng.uniform(0.5, 1.0))
    span_t = F / FPS; Pos = np.zeros((F, N, 3)); grp = np.zeros(N, int); events = []
    if sp["density"] == "sparse":
        for n in range(N):
            p0 = in_vol(); v = rand_vel(0.8 * R / span_t); w = rng.uniform(0.3, 1.2); A = rng.normal(0, 0.03 * R, 3)
            Pos[:, n] = p0 - v * span_t / 2 + v[None] * t[:, None] + A[None] * np.sin(w * t[:, None] + rng.uniform(0, 6.28))
            grp[n] = n + 1
        if N >= 2:   # a crossing pair: drones 1 and 2 pass the same image point mid-clip, 2-4 m apart along the view axis
            C = Tc + rng.uniform(-0.3, 0.3) * R * rt; tm = span_t * float(rng.uniform(0.4, 0.6)); sep = float(rng.uniform(2, 4))
            sp_ = 0.9 * R / span_t; d1 = unit(rt + rng.normal(0, 0.2) * up); d2 = unit(-rt + rng.normal(0, 0.2) * up)
            Pos[:, 0] = C - fwd * sep / 2 + d1[None] * sp_ * (t[:, None] - tm); Pos[:, 1] = C + fwd * sep / 2 + d2[None] * sp_ * (t[:, None] - tm)
            events.append(dict(type="crossing", ids=[1, 2], frame=int(round(tm * FPS)) + 1))
    else:
        nG = int(rng.integers(1, 3)) if sp["density"] == "medium" else int(rng.integers(2, 4)); nG = min(nG, max(1, N // 6))
        sizes = np.full(nG, N // nG); sizes[: N % nG] += 1; spacing = float(rng.uniform(2.0, 4.0) if sp["density"] == "medium" else rng.uniform(1.3, 2.6))
        k0 = 0; cents = []
        for g in range(nG):
            r_g = spacing * sizes[g] ** (1 / 3) * 0.75; off = poisson_offsets(rng, int(sizes[g]), r_g, 0.8 * spacing)
            c0 = in_vol(); v = rand_vel(0.6 * R / span_t); cents.append((c0, v, r_g))
            ids = np.arange(k0, k0 + sizes[g]); grp[ids] = g + 1
            jit = rng.normal(0, 0.04 * spacing, (len(ids), 3)); ph = rng.uniform(0, 6.28, (len(ids), 1))
            Pos[:, ids] = (c0 - v * span_t / 2)[None, None] + v[None, None] * t[:, None, None] + off[None] + jit[None] * np.sin(1.5 * t[:, None, None] + ph[None])
            k0 += sizes[g]
        ev = rng.choice(["split", "merge", "none"], p=[0.45, 0.35, 0.2]) if nG >= 1 else "none"
        if ev == "merge" and nG < 2: ev = "split"
        if ev == "split":
            g = int(np.argmax(sizes)) + 1; ids = np.nonzero(grp == g)[0]
            if len(ids) >= 6:
                c = Pos[0, ids].mean(0); nrm = unit(rng.normal(0, 1, 3) * [1, 1, 0.3]); side = ((Pos[0, ids] - c) @ nrm) > 0
                fs = int(rng.integers(max(1, F // 5), max(2, F // 2))); ramp = np.clip((np.arange(F) - fs) / (F - fs), 0, None) ** 1.3
                sep = 1.6 * cents[g - 1][2] + 6 * spacing
                Pos[:, ids[side]] += ramp[:, None, None] * nrm[None, None] * sep / 2; Pos[:, ids[~side]] -= ramp[:, None, None] * nrm[None, None] * sep / 2
                events.append(dict(type="split", group=int(g), start_frame=fs + 1, part_a=[int(i) + 1 for i in ids[side]], part_b=[int(i) + 1 for i in ids[~side]]))
        elif ev == "merge":
            a, b = 1, 2; ia = np.nonzero(grp == a)[0]; ib = np.nonzero(grp == b)[0]
            fm = int(rng.integers(max(1, int(0.55 * F)), max(2, int(0.85 * F)))); ca = Pos[:, ia].mean(1); cb = Pos[:, ib].mean(1)
            fm = min(fm, F - 1); goal = ca[fm] + unit(cb[fm] - ca[fm] + 1e-6) * (cents[0][2] + cents[1][2] + spacing)    # side by side at fm
            lam = np.clip(np.arange(F) / fm, 0, 1) ** 1.2; shift = (goal - cb[fm])[None] * lam[:, None]
            # keep b moving with a after the merge
            after = np.arange(F) > fm; shift[after] += (ca[after] - ca[fm])[:, :] - (cb[after] - cb[fm])
            Pos[:, ib] += shift[:, None]
            events.append(dict(type="merge", groups=[a, b], frame=fm + 1, ids_a=[int(i) + 1 for i in ia], ids_b=[int(i) + 1 for i in ib]))
    Pos[..., 2] = np.maximum(Pos[..., 2], 6.0)
    mode = rig.get("edge_mode", "none")
    if mode != "none": Pos += (t - span_t / 2)[:, None, None] * rig["drift"][None, None]     # common drift along / out of the forest edge
    _, _, nf = edge_frame(float(Tc[1]))
    for g in np.unique(grp):   # keep every group out of the tree crowns (one rigid shift per group, so formations keep their shape)
        ids = np.nonzero(grp == g)[0]; need = np.maximum(0.0, top_at(Pos[:, ids]) - Pos[:, ids, 2])
        if need.max() <= 0: continue
        if mode == "along":     # step out towards the field
            for s_ in np.arange(1.0, 60.0, 1.0):
                Q = Pos[:, ids] + nf * s_
                if (top_at(Q) <= Q[..., 2]).all(): break
            Pos[:, ids] = Q
        elif mode == "out_of":  # above the canopy while over the forest, then descend at <= 2 m/s
            lift = need.max(1); env = np.maximum.accumulate(lift[::-1])[::-1].copy()
            for f in range(1, F): env[f] = max(env[f], env[f - 1] - 2.0 / FPS)
            Pos[:, ids, 2] += env[:, None]
        else: Pos[:, ids, 2] += need.max()
    if N > 1:   # keep drones from overlapping physically (smooth pairwise push, a few iterations per frame)
        dmin = 1.1
        for f in range(F):
            P = Pos[f]
            for _ in range(8):
                D = P[:, None] - P[None]; d = np.linalg.norm(D, axis=2) + np.eye(N) * 1e9; m = d < dmin
                if not m.any(): break
                push = (np.where(m, (dmin - d) / d, 0.0)[..., None] * D).sum(1) * 0.5; P += push
            Pos[f] = P
    return Pos, grp, events

def orientations(Pos):
    V = np.gradient(Pos, 1 / FPS, axis=0); sp = np.linalg.norm(V[..., :2], axis=-1)
    yaw = np.degrees(np.arctan2(V[..., 1], V[..., 0])); pitch = np.clip(sp * 2.0, 0, 20)
    return V, yaw, pitch

# ---------------- stage ----------------
todo = [] if SHOWCASE else [s for s in range(S0, min(S1, len(SPECS))) if not os.path.exists(os.path.join(OUT, SPECS[s]["seq_id"], "meta.json"))]
if not SHOWCASE:
    log("seqs", S0, S1, "todo", [SPECS[s]["seq_id"] for s in todo])
    if not todo: app.close(); sys.exit(0)
os.makedirs(os.path.join(ROOT, "cache", "stages"), exist_ok=True)
stage = open_layer(app, os.path.join(ROOT, "cache", "stages", f"fma2_{os.getpid()}.usda"), [])
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0); M = 1.0
root = UsdGeom.Xform.Define(stage, "/Root"); stage.SetDefaultPrim(root.GetPrim())
PARKDIR = os.path.join(ROOT, "assets", "park"); TREEDIR = os.path.join(ROOT, "assets", "trees")
def ground_plane(path, half, z, uv, mat):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]); m.CreateFaceVertexCountsAttr([4]); m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateNormalsAttr([(0, 0, 1)] * 4); m.SetNormalsInterpolation("vertex"); m.CreateExtentAttr([(-half, -half, z), (half, half, z)])
    st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex); st.Set([(0, 0), (uv, 0), (uv, uv), (0, uv)])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat); return m
def preview_mat(path, tex=None, color=(0.4, 0.38, 0.33)):
    mat = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    fin = None
    if tex:
        rd = UsdShade.Shader.Define(stage, path + "/st"); rd.CreateIdAttr("UsdPrimvarReader_float2"); rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, path + "/Tex"); tx.CreateIdAttr("UsdUVTexture"); fin = tx.CreateInput("file", Sdf.ValueTypeNames.Asset); fin.Set(tex)
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB"); tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp"); tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    else: sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); return mat, fin
gmat, gtex = preview_mat("/Root/Looks/Ground", os.path.join(PARKDIR, "park_ground.jpg").replace("\\", "/"))
omat, _ = preview_mat("/Root/Looks/Outer", None, (0.22, 0.27, 0.15))
GROUND_HALF = 450.0
ground_plane("/Root/Ground/Textured", GROUND_HALF, 0.0, 1.0, gmat)
ground_plane("/Root/Ground/Outer", 20000.0, -3.0, 1.0, omat)
# trees. Per sequence, trees within NV_RADIUS of a camera (at most NV_MAX) are NVIDIA vegetation assets (local copies, cm units -> scale 0.01);
# all other trees (deeper forest, far tree lines) are simple proxy trees (trunk + canopy primitives) so the render stays fast. Both via PointInstancers.
TREE_FRAC = float(os.environ.get("TREE_FRAC", "1.0")); TREE_USE = [t for j, t in enumerate(PARK["trees"]) if (j * 0.6180339) % 1.0 < TREE_FRAC]
def instancer(path, items, protos, idx_of, scale_of):
    inst = UsdGeom.PointInstancer.Define(stage, path); inst.CreatePrototypesRel().SetTargets(protos)
    inst.CreateProtoIndicesAttr([idx_of(t) for t in items]); inst.CreatePositionsAttr([Gf.Vec3f(t["x"], t["y"], 0.0) for t in items])
    inst.CreateOrientationsAttr([Gf.Quath(math.cos(math.radians(t["yaw_deg"]) / 2), 0, 0, math.sin(math.radians(t["yaw_deg"]) / 2)) for t in items])
    inst.CreateScalesAttr([Gf.Vec3f(*([scale_of(t)] * 3)) for t in items]); return inst
def refill(inst, items, idx_of, scale_of):
    inst.GetProtoIndicesAttr().Set([idx_of(t) for t in items]); inst.GetPositionsAttr().Set([Gf.Vec3f(t["x"], t["y"], 0.0) for t in items])
    inst.GetOrientationsAttr().Set([Gf.Quath(math.cos(math.radians(t["yaw_deg"]) / 2), 0, 0, math.sin(math.radians(t["yaw_deg"]) / 2)) for t in items])
    inst.GetScalesAttr().Set([Gf.Vec3f(*([scale_of(t)] * 3)) for t in items])
NV_RADIUS = float(os.environ.get("NV_RADIUS", "120")); NV_MAX = int(os.environ.get("NV_MAX", "200"))
TU_XY = np.array([[t["x"], t["y"]] for t in TREE_USE])
def split_trees(eyes):
    """trees within NV_RADIUS of a camera (at most NV_MAX, nearest first) -> NVIDIA models; all others -> proxies."""
    d = np.min([np.hypot(TU_XY[:, 0] - e[0], TU_XY[:, 1] - e[1]) for e in eyes], 0); o = np.argsort(d); nv = set(int(j) for j in o[:NV_MAX] if d[j] < NV_RADIUS)
    return [t for j, t in enumerate(TREE_USE) if j in nv], [t for j, t in enumerate(TREE_USE) if j not in nv]
NV, PX_ = split_trees([np.array([-100.0, 0.0])])
SPECIES = sorted({t["species"] for t in TREE_USE}); protos = []
for sp_ in SPECIES:
    pr = stage.DefinePrim(f"/Root/Park/Trees/Prototypes/{sp_}", "Xform"); pr.GetReferences().AddReference(os.path.join(TREEDIR, sp_ + ".usd").replace("\\", "/")); protos.append(pr.GetPath())
NV_IDX, NV_SC = (lambda t: SPECIES.index(t["species"])), (lambda t: 0.01 * t["scale"])
INST_NV = instancer("/Root/Park/Trees", NV, protos, NV_IDX, NV_SC)
# proxy trees: unit height 1 m prototypes (scaled by tree height): round broadleaf, tall narrow broadleaf, conifer
bark, _ = preview_mat("/Root/Looks/ProxyBark", None, (0.20, 0.15, 0.11)); leafs = [preview_mat(f"/Root/Looks/ProxyLeaf{k}", None, c)[0] for k, c in enumerate([(0.045, 0.085, 0.03), (0.06, 0.10, 0.035), (0.035, 0.07, 0.035), (0.08, 0.085, 0.035)])]
def gprim(path, kind, mat, t, sc):
    g = UsdGeom.Sphere.Define(stage, path) if kind == "sphere" else (UsdGeom.Cone.Define(stage, path) if kind == "cone" else UsdGeom.Cylinder.Define(stage, path))
    x = UsdGeom.Xformable(g); x.AddTranslateOp().Set(Gf.Vec3d(*t)); x.AddScaleOp().Set(Gf.Vec3f(*sc)); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    if kind == "sphere": g.CreateRadiusAttr(1.0)
    else: g.CreateRadiusAttr(1.0); g.CreateHeightAttr(1.0)
pp = []
for k in range(8):   # 8 proxy variants: shape x colour
    base = f"/Root/Park/Proxy/Prototypes/p{k}"; UsdGeom.Xform.Define(stage, base); shape = k % 3; lm = leafs[k % 4]
    gprim(base + "/trunk", "cyl", bark, (0, 0, 0.2), (0.025, 0.025, 0.4))
    if shape == 0:
        gprim(base + "/c0", "sphere", lm, (0, 0, 0.62), (0.3, 0.3, 0.3)); gprim(base + "/c1", "sphere", lm, (0.12, 0.05, 0.5), (0.22, 0.22, 0.2)); gprim(base + "/c2", "sphere", lm, (-0.1, -0.08, 0.52), (0.22, 0.2, 0.2))
    elif shape == 1:
        gprim(base + "/c0", "sphere", lm, (0, 0, 0.6), (0.16, 0.16, 0.4)); gprim(base + "/c1", "sphere", lm, (0.05, 0.03, 0.42), (0.14, 0.13, 0.22))
    else:
        gprim(base + "/c0", "cone", lm, (0, 0, 0.55), (0.2, 0.2, 0.8)); gprim(base + "/c1", "cone", lm, (0, 0, 0.42), (0.26, 0.26, 0.45))
    pp.append(stage.GetPrimAtPath(base).GetPath())
PX_IDX, PX_SC = (lambda t: (int(abs(t["x"] * 7.31 + t["y"] * 3.17)) % 8)), (lambda t: t["height_m"] * (0.8 if t["species"] == "Douglas_Fir" else 1.0))
INST_PX = instancer("/Root/Park/Proxy", PX_, pp, PX_IDX, PX_SC)
def set_trees(eyes):
    global NV, PX_
    NV, PX_ = split_trees(eyes); refill(INST_NV, NV, NV_IDX, NV_SC); refill(INST_PX, PX_, PX_IDX, PX_SC)
dome = UsdLux.DomeLight.Define(stage, "/Root/Sky"); dome.CreateTextureFileAttr(S3 + SKIES["clear"][0]); dome.CreateTextureFormatAttr("latlong"); dome.CreateIntensityAttr(900.0)
dome_rot = UsdGeom.Xformable(dome).AddRotateZOp()
sun = UsdLux.DistantLight.Define(stage, "/Root/Sun"); sun.CreateAngleAttr(0.53); sun.CreateIntensityAttr(3000.0)
sun.CreateEnableColorTemperatureAttr(True); sun_ct = sun.CreateColorTemperatureAttr(6000.0); sun_or = UsdGeom.Xformable(sun).AddOrientOp()
def set_sun(el, az, inten, ct):
    s = dir_from(el, az); q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*s)).GetQuat()
    sun_or.Set(Gf.Quatf(float(q.GetReal()), *[float(x) for x in q.GetImaginary()])); sun.GetIntensityAttr().Set(float(inten)); sun_ct.Set(float(ct))
settle(app, 60)
DXPOOL = DX.build_pool(stage)
MIX = parse_mix("isaac"); CMODE, CSTR, CWEAR = appearance_env()
pool = make_pool(stage, app, M, MIX, 150, CMODE != "none")
TYPES = np.array(pool.types); by_type = {k: np.nonzero(TYPES == k)[0] for k in MIX}
cams, cam_ops, rps, ANN = [], [], [], []
for i in range(NCAM):
    c = UsdGeom.Camera.Define(stage, f"/Root/Cams/cam{i}"); c.CreateFocalLengthAttr(20.0); c.CreateHorizontalApertureAttr(20.955); c.CreateVerticalApertureAttr(20.955 * H / W)
    c.CreateClippingRangeAttr(Gf.Vec2f(0.1, 30000.0)); cam_ops.append(UsdGeom.Xformable(c).AddTransformOp()); cams.append(c)
    rp = rep.create.render_product(str(c.GetPath()), (W, H)); rps.append(rp); A = {}
    for nm, ip in [("rgb", None), ("distance_to_image_plane", None), ("instance_id_segmentation_fast", {"colorize": False}), ("camera_params", None)]:
        a = rep.AnnotatorRegistry.get_annotator(nm, init_params=ip) if ip else rep.AnnotatorRegistry.get_annotator(nm); a.attach(rp); A[nm] = a
    ANN.append(A)
for _ in range(30): app.update()
rep.orchestrator.step(rt_subframes=4)
log("ready vram", peak["cur"], "trees", len(TREE_USE))

def light_params(cat, rng):
    s = LIGHT_SCALE
    if cat == "clear": return dict(el=rng.uniform(25, 75), inten=s * rng.uniform(1200, 2000), ct=rng.uniform(5200, 6800), dome=s * rng.uniform(300, 600))
    if cat == "cloudy": return dict(el=rng.uniform(25, 70), inten=s * rng.uniform(400, 900), ct=rng.uniform(5800, 7200), dome=s * rng.uniform(400, 800))
    if cat == "overcast": return dict(el=rng.uniform(25, 65), inten=s * rng.uniform(60, 220), ct=rng.uniform(6500, 7500), dome=s * rng.uniform(450, 800))
    return dict(el=rng.uniform(2, 10), inten=s * rng.uniform(500, 1100), ct=rng.uniform(2500, 3800), dome=s * rng.uniform(150, 320))   # dusk / low sun

def seg_maps(sdat, pool2k, dx2id):
    """instance segmentation -> (drone mask 1..N, full mask with distractor ids)."""
    seg = np.asarray(sdat["data"]).astype(np.int64); lut = np.zeros(int(seg.max()) + 1, np.int32)
    for key, pth in sdat["info"]["idToLabels"].items():
        pth = str(pth); kk = int(key)
        if kk >= len(lut): continue
        if pth.startswith("/Root/DS/d_"):
            k = pool2k.get(int(pth[11:15]))
            if k is not None: lut[kk] = k + 1
        elif pth.startswith("/Root/DX/"):
            did = dx2id.get(pth.split("/")[3])
            if did is not None: lut[kk] = did
    full = lut[seg].astype(np.uint16); return np.where(full < 1000, full, 0).astype(np.uint16), full

def boxes(mask, ids):
    ys, xs = np.nonzero(mask); out = {}
    if len(xs):
        v = mask[ys, xs]; order = np.argsort(v, kind="stable"); v, xs, ys = v[order], xs[order], ys[order]
        u, st = np.unique(v, return_index=True); en = np.r_[st[1:], len(v)]
        for val, a, b in zip(u, st, en):
            if int(val) in ids: out[int(val)] = ([int(xs[a:b].min()), int(ys[a:b].min()), int(xs[a:b].max()), int(ys[a:b].max())], int(b - a))
    return out

if SHOWCASE:
    exec(compile(open(os.path.join(HERE, "showcase_stills.py")).read(), os.path.join(HERE, "showcase_stills.py"), "exec"))
    rep.orchestrator.wait_until_complete(); app.close(); sys.exit(0)
for s in todo:
    sp = SPECS[s]; t0 = time.time(); rng = np.random.default_rng(sp["seed"])
    lo, hi = DENS[sp["density"]]; N = int(rng.integers(lo, hi + 1))
    rig = design_rig(sp, rng); Pos, grp, events = design_motion(sp, rig, N, rng); Vel, yaw, pitch = orientations(Pos)
    tsel = rng.choice(list(MIX), size=N, p=list(MIX.values()))
    from common import fit_types
    tsel = fit_types(tsel, by_type); used = {k: 0 for k in by_type}; idx = []
    for k in tsel: idx.append(int(by_type[k][used[k]])); used[k] += 1
    spans = rng.uniform(0.3, 1.0, N); aps = [sample_appearance(rng, CMODE, CSTR, CWEAR) for _ in range(N)]
    pool2k = {p: k for k, p in enumerate(idx)}
    # lighting / sky / weather
    L = light_params(sp["sky"], rng); L["az"] = float(rng.uniform(0, 360)); sky = SKIES[sp["sky"]][int(rng.integers(len(SKIES[sp["sky"]])))]
    L["dome_rot"] = float(rng.uniform(0, 360)); WP = WX.sample(sp["overlay"], sp["sky"], rng)
    set_sun(L["el"], L["az"], L["inten"], L["ct"]); dome.GetTextureFileAttr().Set(S3 + sky); dome.GetIntensityAttr().Set(float(L["dome"])); dome_rot.Set(L["dome_rot"])
    pool.set_appearance(idx, aps)
    set_trees([np.asarray(c["eye"], float) for c in rig["cams"]])
    for i, c in enumerate(rig["cams"]):
        cams[i].GetFocalLengthAttr().Set(float(c["focal_mm"])); cam_ops[i].Set(look_at_matrix(c["eye"], c["tgt"], M))
    # distractors: plan with the reference camera geometry (pinhole from the rig, same as what the annotator reports)
    c0 = rig["cams"][0]
    fx0 = W / 2 / math.tan(math.radians(c0["hfov"]) / 2); K0 = np.array([[fx0, 0, W / 2 - 0.5], [0, fx0, H / 2 - 0.5], [0, 0, 1.0]])
    fwd0 = unit(np.asarray(c0["tgt"]) - np.asarray(c0["eye"])); rt0, up0, _ = basis(fwd0); R0 = np.stack([rt0, -up0, fwd0])     # OpenCV world->cam
    tmax_ground = float(c0["eye"][2] / max(1e-3, -fwd0[2])) if fwd0[2] < -0.05 else 1e4
    items = DX.plan(sp["distractor_level"], sp["view"], dict(K=K0, R=R0, C=np.asarray(c0["eye"], float)), W, H, FR, FPS, rng, TREES_XYH, tmax_ground)
    cnt = {"bird": 0, "plane": 0, "helicopter": 0}; dmodels = []; dx2id = {}
    for cl in DXPOOL:
        for M_ in DXPOOL[cl]: M_.show(False)
    for it in items:
        cl = it["cls"]; Mdl = DXPOOL[cl][cnt[cl]]; cnt[cl] += 1; it["id"] = DX.ID_BASE[cl] + cnt[cl]; dx2id[Mdl.path.split("/")[-1]] = it["id"]
        Mdl.cols[0].Set(Gf.Vec3f(*it["colors"][0])); Mdl.cols[1].Set(Gf.Vec3f(*it["colors"][1])); Mdl.show(True); dmodels.append(Mdl)
    DIDS = set(dx2id.values()); ND = len(items)
    sd = os.path.join(OUT, sp["seq_id"]); tmp = sd + "_tmp"
    if os.path.exists(tmp): shutil.rmtree(tmp)
    for i in range(NCAM):
        for d in ("rgb", "rgb_clean", "depth", "masks", "masks_all", "gt"): os.makedirs(os.path.join(tmp, f"cam{i}", d))
    fj = [open(os.path.join(tmp, f"cam{i}", "frames.jsonl"), "w") for i in range(NCAM)]; pj = open(os.path.join(tmp, "poses.jsonl"), "w")
    mot = [[] for _ in range(NCAM)]; motd = [[] for _ in range(NCAM)]; nvis = np.zeros((NCAM, FR), int); nvisd = np.zeros((NCAM, FR), int)
    pool.set(idx, Pos[0], [quat_from_euler_deg(0, float(pitch[0, n]), float(yaw[0, n])) for n in range(N)], spans); DX.apply_frame(dmodels, items, 0)
    settle(app, 20)
    for _ in range(3): app.update(); rep.orchestrator.step(rt_subframes=8)
    AIR = None
    for f in range(FR):
        quats = [quat_from_euler_deg(0.0, float(pitch[f, n]), float(yaw[f, n])) for n in range(N)]
        ts0 = time.time(); pool.set(idx, Pos[f], quats, spans); DX.apply_frame(dmodels, items, f); app.update(); rep.orchestrator.step(rt_subframes=RT if f else 12); ts1 = time.time()
        fo = f + 1
        pj.write(json.dumps({"frame": fo, "time_s": round(f / FPS, 3), "drones": [{"id": n + 1, "group": int(grp[n]), "pos_m": [round(float(x), 4) for x in Pos[f, n]],
                 "vel_mps": [round(float(x), 3) for x in Vel[f, n]], "quat_wxyz": [round(float(x), 5) for x in quats[n]], "yaw_deg": round(float(yaw[f, n]), 2), "pitch_deg": round(float(pitch[f, n]), 2)} for n in range(N)],
                 "distractors": [{"id": it["id"], "class": it["cls"], "pos_m": [round(float(x), 4) for x in it["pos"][f]], "quat_wxyz": [round(float(x), 5) for x in it["quat"][f]]} for it in items]}, separators=(",", ":")) + "\n")
        for i in range(NCAM):
            A = ANN[i]
            img = np.asarray(A["rgb"].get_data())[..., :3].astype(np.uint8)
            dep = np.asarray(A["distance_to_image_plane"].get_data(), np.float32)
            mask, mall = seg_maps(A["instance_id_segmentation_fast"].get_data(), pool2k, dx2id)
            cp = A["camera_params"].get_data(); camd = {"cameraViewTransform": np.asarray(cp["cameraViewTransform"], float).ravel().tolist(), "cameraProjection": np.asarray(cp["cameraProjection"], float).ravel().tolist()}
            cg = G.camera(camd, W, H); uv, z = G.project(cg, Pos[f])
            if AIR is None: AIR = WX.airlight(img, dep, sp["sky"])
            imw = WX.apply(img, dep, cg["K"], WP, AIR, np.random.default_rng([sp["seed"], i, f]))
            bx = boxes(mask, set(range(1, N + 1))); fx = cg["K"][0, 0]; drones = []
            for k in range(N):
                ui, vi = int(round(uv[k, 0])), int(round(uv[k, 1])); inimg = bool(z[k] > 0 and 0 <= ui < W and 0 <= vi < H)
                cocc, oby = None, None
                if inimg:   # projected 3D centre covered by something nearer: another drone (id), a distractor (id >= 1001) or the scene (tree / ground: 0)
                    mv_ = int(mall[vi, ui]); cocc = bool(mv_ != k + 1 and dep[vi, ui] < z[k] - 0.5 * spans[k]); oby = mv_ if cocc else None
                tb, mp_ = bx.get(k + 1, (None, 0))
                drones.append({"id": k + 1, "group": int(grp[k]), "center_px": [round(float(uv[k, 0]), 2), round(float(uv[k, 1]), 2)], "depth_m": round(float(z[k]), 3), "in_image": inimg,
                               "span_px": round(float(fx * spans[k] / max(z[k], 1e-3)), 2), "mask_px": mp_, "bbox_tight": tb, "centre_occluded": cocc, "occluded_by": oby})
                if tb is not None:
                    x1, y1, x2, y2 = tb; mot[i].append(f"{fo},{k + 1},{x1},{y1},{x2 - x1 + 1},{y2 - y1 + 1},1,1,1")
            dxl = []
            if ND:
                bd = boxes(mall, DIDS); Pd = np.array([it["pos"][f] for it in items]); uvd, zd = G.project(cg, Pd)
                for q, it in enumerate(items):
                    ui, vi = int(round(uvd[q, 0])), int(round(uvd[q, 1])); inimg = bool(zd[q] > 0 and 0 <= ui < W and 0 <= vi < H); tb, mp_ = bd.get(it["id"], (None, 0))
                    dxl.append({"id": it["id"], "class": it["cls"], "class_id": DX.CLASS_ID[it["cls"]], "center_px": [round(float(uvd[q, 0]), 2), round(float(uvd[q, 1]), 2)], "depth_m": round(float(zd[q]), 3),
                                "in_image": inimg, "span_px": round(float(fx * it["span_m"] / max(zd[q], 1e-3)), 2), "mask_px": mp_, "bbox_tight": tb})
                    if tb is not None:
                        x1, y1, x2, y2 = tb; motd[i].append(f"{fo},{it['id']},{x1},{y1},{x2 - x1 + 1},{y2 - y1 + 1},1,{DX.CLASS_ID[it['cls']]},1")
            nvis[i, f] = len(bx); nvisd[i, f] = sum(1 for d in dxl if d["bbox_tight"] is not None)
            rec = {"frame": fo, "time_s": round(f / FPS, 3), "rgb": f"rgb/{fo:06d}.jpg", "rgb_clean": f"rgb_clean/{fo:06d}.jpg", "depth": f"depth/{fo:06d}.npz", "mask": f"masks/{fo:06d}.png",
                   "mask_all": f"masks_all/{fo:06d}.png", "n_visible": int(nvis[i, f]), "n_visible_distractors": int(nvisd[i, f]),
                   "camera": dict(camd, K=np.round(cg["K"], 6).tolist(), R=np.round(cg["R"], 9).tolist(), t=np.round(cg["t"], 6).tolist(), center_m=np.round(cg["C"], 4).tolist()), "drones": drones, "distractors": dxl}
            fj[i].write(json.dumps(rec, separators=(",", ":")) + "\n")
            Image.fromarray(imw).save(os.path.join(tmp, f"cam{i}", "rgb", f"{fo:06d}.jpg"), quality=95)
            Image.fromarray(img).save(os.path.join(tmp, f"cam{i}", "rgb_clean", f"{fo:06d}.jpg"), quality=95)
            np.savez_compressed(os.path.join(tmp, f"cam{i}", "depth", f"{fo:06d}.npz"), depth=dep)
            Image.fromarray(mask).save(os.path.join(tmp, f"cam{i}", "masks", f"{fo:06d}.png"), compress_level=6)
            Image.fromarray(mall).save(os.path.join(tmp, f"cam{i}", "masks_all", f"{fo:06d}.png"), compress_level=6)
        if f % 10 == 0 or f < 3: log(sp["seq_id"], "frame", fo, "step s", round(ts1 - ts0, 2), "io s", round(time.time() - ts1, 2), "drones visible per cam", nvis[:, f].tolist(), "distractors", nvisd[:, f].tolist(), "vram", peak["cur"])
    for x in fj: x.close()
    pj.close()
    for i in range(NCAM):
        open(os.path.join(tmp, f"cam{i}", "gt", "gt.txt"), "w").write("\n".join(mot[i]) + ("\n" if mot[i] else ""))
        open(os.path.join(tmp, f"cam{i}", "gt", "gt_distractors.txt"), "w").write("\n".join(motd[i]) + ("\n" if motd[i] else ""))
        open(os.path.join(tmp, f"cam{i}", "seqinfo.ini"), "w").write(f"[Sequence]\nname={sp['seq_id']}_cam{i}\nimDir=rgb\nframeRate={int(FPS)}\nseqLength={FR}\nimWidth={W}\nimHeight={H}\nimExt=.jpg\n")
    wx = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in WP.items()}
    meta = dict(sp, frames=FR, fps=FPS, width=W, height=H, n_drones=N, n_distractors=ND, n_cameras=NCAM,
                cameras=[{"cam": f"cam{i}", "role": c["role"], "eye_m": np.round(c["eye"], 3).tolist(), "look_at_m": np.round(c["tgt"], 3).tolist(), "hfov_deg": round(c["hfov"], 3), "focal_mm": round(c["focal_mm"], 4),
                          **{k: round(float(c[k]), 3) for k in ("yaw_deg", "pitch_deg", "baseline_m", "orbit_deg") if k in c}} for i, c in enumerate(rig["cams"])],
                drone_volume_center_m=np.round(rig["Tdr"], 3).tolist(), drone_volume_radius_m=round(rig["R"], 2), ground_plane_z_m=0.0, textured_ground_half_size_m=GROUND_HALF,
                drones=[{"id": k + 1, "group": int(grp[k]), "model": str(tsel[k]), "model_file": ASSETS[str(tsel[k])][0].split("/")[-1], "license": ASSETS[str(tsel[k])][1], "span_m": round(float(spans[k]), 3), "appearance": short_ap(aps[k])} for k in range(N)],
                distractors=[{"id": it["id"], "class": it["cls"], "class_id": DX.CLASS_ID[it["cls"]], "type": it["type"], "span_m": it["span_m"], **({"flock": it["flock"], "flock_size": it["flock_size"], "flap_hz": it["flap_hz"], "glides": it["glide"]} if it["cls"] == "bird" else {}),
                              "colors_rgb": [list(c) for c in it["colors"]], "frames_in_cam0_image": int(sum(1 for f_ in range(FR) if True))} for it in items],
                id_scheme={"drone": "1..N (masks, masks_all, gt.txt)", "bird": "1001+", "plane": "2001+", "helicopter": "3001+", "class_id": DX.CLASS_ID, "note": "distractors appear only in masks_all, gt_distractors.txt and the 'distractors' lists"},
                events=events, lighting=dict(sky=sp["sky"], hdri=sky.split("/")[-1], sun_elevation_deg=round(float(L["el"]), 2), sun_azimuth_deg=round(L["az"], 2), sun_intensity=round(float(L["inten"]), 1),
                                              sun_color_temp_k=round(float(L["ct"]), 0), dome_intensity=round(float(L["dome"]), 1), dome_rotation_deg=round(L["dome_rot"], 2)),
                weather=dict(wx, airlight_rgb=np.round(AIR, 1).tolist(), applied_to="rgb only (rgb_clean = same render without overlay); depth, masks and labels are unchanged"),
                scene=dict(name="forest_field", ground="park_ground.jpg (z = 0 plane, +-450 m)", trees=len(TREE_USE), trees_nvidia_assets=len(NV), trees_proxy=len(PX_), layout="assets/park/park_layout.json",
                           edge_mode=rig["edge_mode"], drift_mps=np.round(rig["drift"], 3).tolist(), forest_edge_x_at_cam0_y=round(edge_x(float(rig["cams"][0]["eye"][1])), 2),
                           cam0_distance_to_forest_edge_m=round(edge_x(float(rig["cams"][0]["eye"][1])) - float(rig["cams"][0]["eye"][0]), 2)),
                visible_per_camera={f"cam{i}": dict(min=int(nvis[i].min()), median=float(np.median(nvis[i])), max=int(nvis[i].max())) for i in range(NCAM)},
                distractors_visible_per_camera={f"cam{i}": dict(min=int(nvisd[i].min()), median=float(np.median(nvisd[i])), max=int(nvisd[i].max())) for i in range(NCAM)},
                render_seconds=round(time.time() - t0, 1), rt_subframes=RT, pinhole="USD camera, no distortion", seed=sp["seed"])
    for d_ in meta["distractors"]: d_.pop("frames_in_cam0_image", None)
    json.dump(meta, open(os.path.join(tmp, "meta_pending.json"), "w"), indent=1)
    if os.path.exists(sd): shutil.rmtree(sd)
    os.replace(tmp, sd)
    try:
        import postprocess; postprocess.run(sd)
    except Exception as e:
        import traceback; log("postprocess failed", sp["seq_id"], repr(e), traceback.format_exc()[-1200:])
    os.replace(os.path.join(sd, "meta_pending.json"), os.path.join(sd, "meta.json"))
    log("DONE", sp["seq_id"], "N", N, "distractors", ND, "sec", round(time.time() - t0, 1), "vram peak", peak["mb"])
rep.orchestrator.wait_until_complete()
app.close()
