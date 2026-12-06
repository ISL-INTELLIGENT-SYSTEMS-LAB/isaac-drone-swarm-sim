"""fma_dataset_v2 generator, forest-field scene (dense forest edge opening onto a large grass field), drones plus distractors (birds, small planes, helicopters), weather overlays.
Isaac Sim 6.2 + Replicator. One sequence = one static 4-camera rig x FRAMES time steps; every camera is also a normal single-camera clip.
Per camera and frame: rgb (with the weather overlay), rgb_clean (same render without overlay), distance_to_image_plane depth,
masks (drone ids only, 1..N), masks_all (drones 1..N plus distractors: bird 1001+, plane 2001+, helicopter 3001+), camera_params.
Per frame: 3D pose of every drone and every distractor, occlusion (centre covered by the scene, under a canopy). Pairs / clusters are written by postprocess.py after each sequence.
env: QUALITY (max | preview, see below), SEQ_START, SEQ_END (72), SEQ_IDS (comma list, overrides the range), PATTERN, CAMS (field|trees|mixed), VIEW, DENSITY, WEATHER, OVERLAY, DISTRACTORS, NCAM (4), OUT (default <root>/data), FRAMES (60), FRAMES_SPLIT (150, horizon_split), SPLIT_GROUPS (2 or 3; 3 = scripted 3-group horizon split), SPLIT_GROUPS_SEQ (optional seq_id limit), MOTION_EVENT (merge|split|none, groups pattern only), MOTION_EVENT_SEQ (optional seq_id limit), N_DRONES (optional exact drone count for every rendered sequence, 1..999; unset = the density range), RT (profile), SEED (20261201), REPO_TOOLS (drone kit's common.py; read only),
CAM_H_MIN / CAM_H_MAX (tripod height, 1.0 / 2.0 m), GRASS (1: 3D grass + undergrowth, 0: ground texture only), GRASS_MAX (profile: 1500000 / 450000 clumps).
Every tree is a real NVIDIA vegetation model (13 species x 4 leaf tints, per-tree height / crown width / lean, PointInstancer; layout: tools/trees_nc.py). Memory fallback (instance segmentation of ~5k instanced trees
needs more than 12 GB of GPU memory):
  MASK_PASS=same   (default) one pass, every output (needs a large GPU, e.g. 24 GB)
  MASK_PASS=rgb    pass 1: rgb, rgb_clean, depth only (no segmentation annotator), all trees -> <seq>_rgbpass/
  MASK_PASS=masks  pass 2: same sequence again (same seeds, so identical drones / cameras / distractors), trees culled to the
                   camera frusta (exact for masks and depth: a tree outside every frustum cannot cover a pixel), writes masks,
                   masks_all, frames.jsonl, gt, poses, meta and runs postprocess -> <seq>/
  TREE_CULL=none|frustum (default: frustum in the masks pass, none otherwise).
FMA_SHOWCASE=1 (set by showcase.py): build the same scene, then render the clean stills of showcase_stills.py instead of sequences.
Single still camera batches (sequences/sc_*.json; SEQ_IDS=sc_..., BATCH, CAM_VIEW, FRAMES_SC): ONE ground-level tripod camera per sequence,
the viewpoint changes across sequences (design_rig_sc); NCAM is forced to 1 for them and they cannot share a run with the 72 4-camera sequences.
Resumable: a sequence with meta.json is skipped."""
import os, sys, json, time, math, shutil, re
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.environ["DRONE_SCENE_ROOT"] = os.path.join(ROOT, "cache")
os.environ.setdefault("COLOR_MODE", "random")
REPO_TOOLS = os.environ.get("REPO_TOOLS") or next((p for p in (os.path.join(ROOT, "..", "data_collection_v1", "ds_tools"), os.path.join(ROOT, "..", "ds_tools")) if os.path.isdir(p)), r"A:\ISL-Research\isaac-drone-swarm-sim\ds_tools")
sys.path.insert(0, HERE); sys.path.insert(1, REPO_TOOLS)
from isaacsim import SimulationApp
SHOWCASE = os.environ.get("FMA_SHOWCASE") == "1"
# QUALITY=max (default, for the Vector machines): path tracing, 4k ground scans, dense grass out to 450 m, every tree, no culling.
# QUALITY=preview: RTX real-time renderer, 2k ground scans, preview grass density; only for check images on a 12 GB GPU.
# Each setting can still be overridden by its own environment variable (RENDERER, RT, PT_SPP, GROUND_RES, GRASS_PROFILE, GRASS_MAX).
QUALITY = os.environ.get("QUALITY", "max"); assert QUALITY in ("max", "preview"), QUALITY
PROFILE = dict(max=dict(RENDERER="PathTracing", RT="8", PT_SPP="16", PT_BOUNCES="6", GROUND_RES="4k", GRASS_PROFILE="max", GRASS_MAX="1500000"),
               preview=dict(RENDERER="RayTracedLighting", RT="4", PT_SPP="16", PT_BOUNCES="4", GROUND_RES="2k", GRASS_PROFILE="preview", GRASS_MAX="450000"))[QUALITY]
for _k, _v in PROFILE.items(): os.environ.setdefault(_k, _v)
W, H = (int(os.environ.get("SHOW_W", "1600")), int(os.environ.get("SHOW_H", "900"))) if SHOWCASE else (1280, 720)
app = SimulationApp({"headless": True, "width": W, "height": H, "renderer": os.environ["RENDERER"]})
import numpy as np

import fma_catalog as CAT
from common import ASSETS, make_pool, settle, log, peak, quat_from_euler_deg, sample_appearance, short_ap, open_layer, look_at_matrix, appearance_env, parse_mix
import omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Gf, Sdf
from PIL import Image
import fma_geom as G, weather as WX, distractors as DX

S0, S1 = int(os.environ.get("SEQ_START", "0")), int(os.environ.get("SEQ_END", "72"))
OUT = os.environ.get("OUT", os.path.join(ROOT, "data")); FR = int(os.environ.get("FRAMES", "60")); RT = int(os.environ["RT"]); FR0 = FR
FR_SPLIT = int(os.environ.get("FRAMES_SPLIT", "150"))   # horizon_split sequences are longer (approach + split + divergence)
SEED = int(os.environ.get("SEED", "20261201")); FPS = 10.0; NCAM = min(4, max(1, int(os.environ.get("NCAM", "1" if SHOWCASE else "4")))); LIGHT_SCALE = float(os.environ.get("LIGHT_SCALE", "1.0"))
# NCAM < 4: only the first NCAM cameras of the rig (same rig and seeds as with 4)
S3 = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Skies/"
SKIES = {  # sky category -> HDRIs (Poly Haven HDRIs, CC0, hosted on NVIDIA's content server)
    # flat-horizon skies only (no mountains / cliffs / water behind the forest)
    "clear": ["Clear/mealie_road_4k.hdr", "Clear/syferfontein_18d_clear_4k.hdr", "Clear/sunflowers_4k.hdr"],  # no noon_grass: its horizon has a park, a house and large trees
    "cloudy": ["Cloudy/sunflowers_4k.hdr", "Cloudy/evening_road_01_4k.hdr", "Cloudy/kloofendal_48d_partly_cloudy_4k.hdr"],
    "overcast": ["Storm/approaching_storm_4k.hdr", "Cloudy/evening_road_01_4k.hdr"],
    "dusk": ["Clear/mealie_road_4k.hdr", "Evening/evening_road_01_4k.hdr"],   # was kloppenheim_02: a night sky (stars, street lights; also in
    # the S3 Night folder). mealie_road is a 7 deg golden-hour sun. Same list length, so every sequence draws the same index as before.
}
# dome texture: assets/skies/<file>_nosun.hdr (tools/fetch_skies.py: the HDRI's own sun disk removed, scaled to a sky irradiance of 1.0 per unit
# dome intensity) when it exists, so the DistantLight is the only sun; else the original S3 HDRI (sun included). SKY_LOCAL=0: always S3.
# SKY_E_RAW: measured horizontal irradiance per unit intensity of the S3 files (their sun + sky), used by the exposure meter.
SKY_LOCAL = os.environ.get("SKY_LOCAL", "1") == "1"
SKY_E_RAW = {"Clear/mealie_road_4k.hdr": 2.18, "Clear/syferfontein_18d_clear_4k.hdr": 4.79, "Clear/sunflowers_4k.hdr": 4.32, "Cloudy/sunflowers_4k.hdr": 4.32,
             "Cloudy/evening_road_01_4k.hdr": 3.27, "Cloudy/kloofendal_48d_partly_cloudy_4k.hdr": 4.79, "Storm/approaching_storm_4k.hdr": 3.22,
             "Clear/kloppenheim_02_4k.hdr": 1.01, "Evening/evening_road_01_4k.hdr": 3.27}
def sky_tex(rel):
    """-> (dome texture path, irradiance per unit intensity, sun removed)"""
    loc = os.path.join(ROOT, "assets", "skies", rel.replace(".hdr", "_nosun.hdr"))
    if SKY_LOCAL and os.path.exists(loc): return loc.replace("\\", "/"), 1.0, True
    return S3 + rel, SKY_E_RAW.get(rel, 3.5), False
SKY_CATS, OVERLAYS, DX_LEVELS = CAT.SKY_CATS, CAT.OVERLAYS, CAT.DX_LEVELS
VIEWS, DENS, PER = CAT.VIEWS, CAT.DENS, CAT.PER
PARK = json.load(open(os.path.join(ROOT, "assets", "park", "park_layout.json")))
TREES_XYH = np.array([[t["x"], t["y"], t["height_m"]] for t in PARK["trees"]])
CONIFERS = {"Douglas_Fir", "Eastern_Hemlock", "Red_Cedar"}; TREE_CON = np.array([t["species"] in CONIFERS for t in PARK["trees"]])   # foliage to the ground
# crown radius and crown base per tree (tools/trees_nc.py); older layouts without them: 0.3 h and 0.25 h
TREES_CR = np.array([t.get("crown_r_m", 0.3 * t["height_m"]) for t in PARK["trees"]]); TREES_CB = np.array([t.get("crown_base_m", 0.25 * t["height_m"]) for t in PARK["trees"]])
CLEARINGS = [c for c in PARK.get("clearings", []) if c["kind"] == "camera_band"]   # forest clearings kept for the in-trees tripods
EDGE_Y, EDGE_X = np.array(PARK["forest_edge"]["y"]), np.array(PARK["forest_edge"]["x"]); FIELD_END = float(PARK["field"]["x_min"])
def edge_x(y): return float(np.interp(y, EDGE_Y, EDGE_X))
def edge_frame(y):
    """forest edge point at y, unit tangent (+y direction) and unit normal pointing into the field (-x side)."""
    d = (edge_x(y + 2) - edge_x(y - 2)) / 4; tg = np.array([d, 1.0, 0]) / math.hypot(d, 1.0); return np.array([edge_x(y), y, 0.0]), tg, np.array([-tg[1], tg[0], 0.0])
# keep-out height map (1 m grid): drones must stay above tree top + 2 m anywhere within a crown radius (+ 1.2 m) of a tree
TOP = np.zeros((900, 900), np.float32)
for (tx_, ty_, th_), cr_ in zip(TREES_XYH, TREES_CR):
    r_ = cr_ + 1.2; i0, i1 = int(max(0, ty_ + 450 - r_)), int(min(899, ty_ + 450 + r_)) + 1; j0, j1 = int(max(0, tx_ + 450 - r_)), int(min(899, tx_ + 450 + r_)) + 1
    yy, xx = np.mgrid[i0:i1, j0:j1]; inside = np.hypot(xx + 0.5 - 450 - tx_, yy + 0.5 - 450 - ty_) < r_
    TOP[i0:i1, j0:j1] = np.where(inside, np.maximum(TOP[i0:i1, j0:j1], th_ + 2.0), TOP[i0:i1, j0:j1])
def top_at(P):
    P = np.asarray(P, float); j = np.clip((P[..., 0] + 450).astype(int), 0, 899); i = np.clip((P[..., 1] + 450).astype(int), 0, 899); return TOP[i, j]
CAM_H = (float(os.environ.get("CAM_H_MIN", "1.0")), float(os.environ.get("CAM_H_MAX", "2.0")))   # tripod height above the local ground (m)
EDGE_MODES, H_MODES, C_MODES = CAT.EDGE_MODES, CAT.H_MODES, CAT.C_MODES   # used by the catalog; kept here as names for docs / debug
SPECS = CAT.specs(SEED, FR_SPLIT)   # 72 sequences (tools/fma_catalog.py): view x density x 6, then horizon_split x density x 6
N_MAIN = len(SPECS)                 # SEQ_START / SEQ_END index these 72 only
SPECS = SPECS + CAT.sc_specs(SEED)  # single still camera batches (sequences/sc_*.json), picked with SEQ_IDS / BATCH / CAM_VIEW
# Drone-count ceiling. Drone instance ids are 1..999 (distractors start at bird 1001), so 999 is the hard limit of this build.
# The catalog densities stay sparse 1-10, medium 11-50, dense 51-150; N_DRONES overrides the count per rendered sequence.
DRONE_ID_LIMIT = 999
N_DRONES = os.environ.get("N_DRONES", "").strip()
if N_DRONES:
    N_DRONES = int(N_DRONES)
    if not 1 <= N_DRONES <= DRONE_ID_LIMIT:
        raise SystemExit(f"N_DRONES must be between 1 and {DRONE_ID_LIMIT} (drone instance ids 1..999; distractors use 1001+)")
else:
    N_DRONES = None

def n_drones(sp, rng):
    lo, hi = DENS[sp["density"]]; n = int(rng.integers(lo, hi + 1))
    if N_DRONES is not None:
        n = N_DRONES   # drawn after the density sample so the rest of the sequence's random stream is unchanged
    if sp.get("scenario") == "horizon_split" or sp.get("edge_mode") == "horizon_split":
        return max(n, 9 if _split_n(sp) >= 3 else 6)   # 2-way: 3+3; 3-way: 3+3+3
    return n

# Optional 3-way / forced merge: env defaults leave every catalog sequence unchanged.
# SPLIT_GROUPS=3 applies to horizon_split; if SPLIT_GROUPS_SEQ is set, only that seq_id is 3-way.
# MOTION_EVENT=merge|split|none forces the groups-pattern event; MOTION_EVENT_SEQ limits it to one seq_id.
def _split_n(sp):
    ng = int(os.environ.get("SPLIT_GROUPS", "2"))
    only = os.environ.get("SPLIT_GROUPS_SEQ", "").strip()
    if only and sp.get("seq_id") != only: return 2
    return 3 if ng >= 3 else 2

def _motion_event(sp, default):
    ev = os.environ.get("MOTION_EVENT", "").strip().lower()
    only = os.environ.get("MOTION_EVENT_SEQ", "").strip()
    if not ev or ev not in ("merge", "split", "none"): return default
    if only and sp.get("seq_id") != only: return default
    return ev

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
    """True if the segment a->b does not pass through a tree crown (crown = cylinder of the tree's crown radius from its crown base to its top)."""
    P = np.linspace(a, b, n)[1:]; dx = P[:, None, 0] - TREES_XYH[None, :, 0]; dy = P[:, None, 1] - TREES_XYH[None, :, 1]; h = TREES_XYH[None, :, 2]
    hit = (np.hypot(dx, dy) < TREES_CR[None] + 1.0) & (P[:, None, 2] < h + 1.0) & (P[:, None, 2] > TREES_CB[None] - 1.0); return not hit.any()

def foliage_dist(p, rad=60.0):
    """distance (m) from point p to the nearest foliage (crown cylinder: crown radius, crown base .. top) or trunk."""
    d = np.hypot(TREES_XYH[:, 0] - p[0], TREES_XYH[:, 1] - p[1]); k = d < rad
    if not k.any(): return float("inf")
    d, cr, cb, h = d[k], TREES_CR[k], TREES_CB[k], TREES_XYH[k, 2]
    crown = np.hypot(np.maximum(d - cr, 0), np.maximum(np.maximum(cb - p[2], p[2] - h), 0)); trunk = d - (0.25 + 0.02 * h)
    return float(min(crown.min(), trunk.min()))

def sky_open(eye, fwd, hfov, n=7, reach=90.0, step=1.5):
    """fraction of view rays (n x n over the central 80 % of the frame) that leave every tree crown within reach m (open sky / far view)."""
    eye = np.asarray(eye, float); rt, up, fw = basis(fwd); tx = math.tan(math.radians(hfov) / 2) * 0.8; ty = tx * H / W
    d = np.hypot(TREES_XYH[:, 0] - eye[0], TREES_XYH[:, 1] - eye[1]); k = d < reach + 15
    if not k.any(): return 1.0
    T, cr, cb = TREES_XYH[k], TREES_CR[k], TREES_CB[k]; s_ = np.arange(step, reach, step)
    u, v = np.meshgrid(np.linspace(-tx, tx, n), np.linspace(-ty, ty, n)); D = fw[None] + u.reshape(-1, 1) * rt[None] + v.reshape(-1, 1) * up[None]
    D /= np.linalg.norm(D, axis=1, keepdims=True); P = eye[None, None] + D[:, None] * s_[None, :, None]          # rays x samples x 3
    hit = np.zeros(P.shape[:2], bool)
    for j in range(len(T)):
        hit |= (np.hypot(P[..., 0] - T[j, 0], P[..., 1] - T[j, 1]) < cr[j]) & (P[..., 2] > cb[j]) & (P[..., 2] < T[j, 2])
    return float((~hit.any(1)).mean())

def clearing_spot(rng, cl=None, rmax=0.5):
    """a tripod spot inside a forest clearing (layout 'clearings', camera_band): random clearing if cl is None."""
    cl = cl or CLEARINGS[int(rng.integers(len(CLEARINGS)))]; a = float(rng.uniform(0, 2 * math.pi)); r = float(rng.uniform(0, rmax)) * cl["r_m"]
    return np.array([cl["x"] + r * math.cos(a), cl["y"] + r * math.sin(a), tripod(rng)]), cl
FOLIAGE_CLEAR = float(os.environ.get("FOLIAGE_CLEAR_M", "2.5"))   # in-trees tripods: no leaves / branches within this distance of the lens
SKY_OPEN_MIN = float(os.environ.get("SKY_OPEN_MIN", "0.12"))      # canopy (not through_trees): min fraction of cam0 rays that leave the crowns (sky / far gaps)

def trunk_clear(p, margin=0.8):
    """True if point p is not inside / right next to a tree trunk (forest cameras stand between the trunks)."""
    d = np.hypot(TREES_XYH[:, 0] - p[0], TREES_XYH[:, 1] - p[1])     # conifers: branches reach the ground, keep out of the whole lower crown
    h = TREES_XYH[:, 2]                                               # small broadleaf (understory) trees: their crown starts low, keep out of it too
    return not np.any(d < np.where(TREE_CON, 0.6 + 0.30 * h, np.where(h < 10, 0.6 + 0.35 * h, margin + 0.02 * h)))

def design_rig(sp, rng):
    if sp.get("single_cam"): return design_rig_sc(sp, rng)   # one still tripod camera (sequences/sc_*.json)
    best = None
    for _ in range(120):
        rig = design_rig_once(sp, rng)
        if sp.get("edge_mode") == "horizon_split": return rig                  # far swarm: cameras already placed clear of trees
        if sp["view"] == "canopy" or sp.get("edge_mode") == "through_trees":   # in / at the trees: clear of trunks and foliage near the lens
            fd = min(foliage_dist(c["eye"]) for c in rig["cams"]) if all(trunk_clear(c["eye"]) for c in rig["cams"]) else -1.0
            so = sky_open(rig["cams"][0]["eye"], np.asarray(rig["cams"][0]["tgt"]) - np.asarray(rig["cams"][0]["eye"]), rig["cams"][0]["hfov"]) if sp["view"] == "canopy" else 1.0
            rig["placement"] = dict(min_foliage_dist_m=round(fd, 2), sky_open_frac_cam0=round(so, 3))
            score = min(fd / FOLIAGE_CLEAR, so / SKY_OPEN_MIN)
            if best is None or score > best[0]: best = (score, rig)
            if fd >= FOLIAGE_CLEAR and (sp["view"] != "canopy" or sp.get("edge_mode") == "through_trees" or so >= SKY_OPEN_MIN): return rig
            continue
        elif all(tree_clear(c["eye"]) for c in rig["cams"]) and all(sight_clear(np.asarray(c["eye"]), np.asarray(rig["Tdr"])) for c in rig["cams"]): return rig
    return best[1] if best else rig
def tripod(rng): return float(rng.uniform(*CAM_H))

def design_rig_once(sp, rng):
    """Every camera is static for the whole sequence and stands on a tripod CAM_H (1-2 m) above the ground: in the open field
    (up / horizon views, mostly facing the forest edge) or inside the forest (canopy views, looking toward the tree line / out through gaps)."""
    hfov = float(rng.uniform(50, 72)); vfov = 2 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2) * H / W))
    view, mode = sp["view"], sp.get("edge_mode", "none"); drift = np.zeros(3)
    if mode == "horizon_split": return rig_horizon_split(sp, rng, hfov, vfov)
    if mode == "through_trees":   # drones start 8-15 m inside the forest at 1.6-4.5 m and fly out to the field between the trunks
        y0 = float(rng.uniform(-140, 140)); E, tg, nf = edge_frame(y0)
        if view == "canopy":      # camera in a forest clearing 10-36 m behind the edge, looking out towards the field (level / slightly up)
            if CLEARINGS: eye, cl0 = clearing_spot(rng); E, tg, nf = edge_frame(float(eye[1]))
            else: eye = E - nf * float(rng.uniform(10, 35)) + tg * float(rng.uniform(-4, 4)); eye[2] = tripod(rng)
            az = math.degrees(math.atan2(nf[1], nf[0])) + float(rng.uniform(-35, 35)); el = float(rng.uniform(-5, 20)); fwd = dir_from(el, az)
            d_dr = float(rng.uniform(9, 18)); Tdr = eye + unit(fwd * [1, 1, 0]) * d_dr; Tdr[2] = float(rng.uniform(2.0, 3.0))
            S = Tdr - nf * float(rng.uniform(1, 4))
        else:                     # camera in the field 25-90 m in front of the edge, facing it
            E2, _, _ = edge_frame(y0 + float(rng.uniform(-25, 25))); Tdr = E2 - nf * float(rng.uniform(2, 6)); Tdr[2] = float(rng.uniform(2.0, 3.0))
            eye = E + nf * float(rng.uniform(25, 90)); eye[2] = tripod(rng); S = E2 - nf * float(rng.uniform(8, 15))
            dv = unit(Tdr - eye); el_t = math.degrees(math.asin(dv[2])); az = math.degrees(math.atan2(dv[1], dv[0])) + float(rng.uniform(-0.2, 0.2)) * hfov / 2
            el = float(np.clip(el_t + float(rng.uniform(-0.1, 0.35)) * vfov / 2, -2.0, 10.0)); fwd = dir_from(el, az); d_dr = float(np.linalg.norm(Tdr - eye))
        S[2] = Tdr[2]; drift = nf.copy(); dist = d_dr; T = eye + fwd * dist
    elif view == "canopy":      # in a forest clearing 10-36 m behind the edge, looking 5-30 deg up toward the tree line / out through gaps
        if CLEARINGS: eye, cl0 = clearing_spot(rng)
        else: y0 = float(rng.uniform(-140, 140)); eye = np.array([edge_x(y0) + rng.uniform(6, 40), y0, tripod(rng)])
        E, tg, nf = edge_frame(float(eye[1])); az0 = math.degrees(math.atan2(nf[1], nf[0]))   # toward the field (out through the tree line)
        az = (az0 + float(rng.uniform(-80, 80))) if rng.random() < 0.75 else (az0 + 180.0 + float(rng.uniform(-50, 50)))
        el = float(rng.uniform(5, 30)); fwd = dir_from(el, az)
        d_dr = float(rng.uniform(35, 80)); Tdr = eye + fwd * d_dr; dist = d_dr; T = eye + fwd * dist
    else:
        up_ = view == "up"; y0 = float(rng.uniform(-140, 140))
        back = float(rng.uniform(35, 80) if mode != "none" else rng.uniform(35, 150)) if up_ else float(rng.uniform(45, 200) if mode != "none" else rng.uniform(50, 220))
        eye = np.array([edge_x(y0) - back, y0, tripod(rng)])
        if mode == "none":
            az = float(rng.uniform(-55, 55) if rng.random() < 0.65 else rng.uniform(0, 360)); el = float(rng.uniform(15, 60) if up_ else rng.uniform(1, 25))   # horizon views include oblique (up to 25 deg)
            fwd = dir_from(el, az); d_dr = float(rng.uniform(30, 90) if up_ else rng.uniform(25, 80)); Tdr = eye + fwd * d_dr
            Tdr[2] = max(Tdr[2], 14.0 if up_ else 10.0)
        else:
            E, tg, nf = edge_frame(y0 + float(rng.uniform(-35, 35)))
            if mode == "along":   # in front of the tree line, below the canopy top, moving along it
                Tdr = E + nf * float(rng.uniform(9, 14)); Tdr[2] = float(rng.uniform(10, 18) if up_ else rng.uniform(7, 14))
                drift = tg * float(rng.uniform(1.5, 3.0) if up_ else rng.uniform(2.5, 5.0)) * float(rng.choice([-1, 1]))
            else:                 # out of the forest: start above the canopy behind the edge, fly out over the field, descending a little
                Tdr = E + nf * float(rng.uniform(0, 8)); Tdr[2] = float(rng.uniform(27, 33))
                drift = nf * float(rng.uniform(5, 8)) + np.array([0, 0, -float(rng.uniform(0.5, 1.5))])
            dv = unit(Tdr - eye); el_t = math.degrees(math.asin(dv[2])); az = math.degrees(math.atan2(dv[1], dv[0])) + float(rng.uniform(-0.25, 0.25)) * hfov / 2
            el = (max(el_t + float(rng.uniform(0.15, 0.45)) * vfov / 2, min(15.0, el_t + 0.6 * vfov / 2)) if up_ else
                  float(np.clip(el_t + float(rng.uniform(-0.2, 0.3)) * vfov / 2, 1.0, 18.0)))
            fwd = dir_from(el, az); d_dr = float(np.linalg.norm(Tdr - eye))
        dist = d_dr; T = eye + fwd * dist
    R = 0.42 * d_dr * math.tan(math.radians(vfov) / 2)
    if mode not in ("out_of", "through_trees"): Tdr[2] = max(Tdr[2], float(top_at(Tdr[:2])) + (0.6 * R if mode == "none" else 0.0))   # drone volume not inside the canopy
    cams = [dict(eye=eye, tgt=eye + fwd * dist, hfov=hfov, role="reference")]
    # cam1: same centre, rotated -> rotation-only pair with cam0 (high overlap)
    yaw = float(rng.choice([-1, 1]) * rng.uniform(8, 30)); pit = float(rng.choice([-1, 1]) * rng.uniform(3, 8))
    f1 = rotz(fwd, yaw); rt, up, _ = basis(f1); f1 = unit(f1 + math.tan(math.radians(pit)) * up)
    cams.append(dict(eye=eye.copy(), tgt=eye + f1 * dist, hfov=hfov, role="same_centre_rotated", yaw_deg=yaw, pitch_deg=pit))
    # cam2: short baseline, looks at the drone volume (medium overlap, parallax)
    rt, up, _ = basis(fwd); a = float(rng.uniform(0, 2 * math.pi)); b = float(rng.uniform(0.12, 0.35)) * d_dr
    e2 = eye + b * (math.cos(a) * rt + math.sin(a) * up)
    e2[2] = tripod(rng)                                     # every camera on a tripod at ground level
    if view == "canopy" and CLEARINGS: e2, _ = clearing_spot(rng, cl0, 0.75)                # in-trees: another spot in the same clearing
    cams.append(dict(eye=e2, tgt=Tdr + rng.normal(0, 0.1 * R, 3), hfov=hfov * float(rng.uniform(0.85, 1.15)), role="short_baseline", baseline_m=b))
    # cam3: wide baseline around the drone volume (low overlap, strong viewpoint change)
    ang = float(rng.choice([-1, 1]) * rng.uniform(35, 70)); rel = eye - Tdr; e3 = Tdr + rotz(rel, ang) * float(rng.uniform(0.85, 1.2))
    e3[2] = tripod(rng)
    if view == "canopy":                                    # canopy: a neighbouring clearing (up to ~70 m away) or the same one
        if CLEARINGS:
            nb = [c for c in CLEARINGS if c is not cl0 and math.hypot(c["x"] - cl0["x"], c["y"] - cl0["y"]) < 70]
            e3, _ = clearing_spot(rng, nb[int(rng.integers(len(nb)))] if nb and rng.random() < 0.6 else cl0, 0.75)
        else:
            e3[:2] = eye[:2] + rng.uniform(-25, 25, 2); e3[0] = max(e3[0], edge_x(float(e3[1])) + 4)
            if mode == "through_trees": e3[:2] = eye[:2] + rng.uniform(-12, 12, 2); e3[0] = max(e3[0], edge_x(float(e3[1])) + 6); e3[2] = tripod(rng)
    z3 = float(rng.uniform(0.85, 1.2))
    cams.append(dict(eye=e3, tgt=Tdr + rng.normal(0, 0.25 * R, 3), hfov=hfov * z3, role="wide_baseline", orbit_deg=ang))
    for c in cams:
        c["focal_mm"] = 20.955 / 2 / math.tan(math.radians(c["hfov"]) / 2)
    out = dict(cams=cams, Tdr=Tdr, R=R, ground_target=T, d_dr=d_dr, fwd0=fwd, edge_mode=mode, drift=drift)
    if mode == "through_trees": out["tt_start"] = S
    return out

def rig_horizon_split(sp, rng, hfov, vfov):
    """Tripods 40-160 m out in the field, facing across it (away from the forest, +-25 deg) towards its far tree line, where the
    swarm comes in. cam1 = same centre rotated; cam2 / cam3 = tripods 4-15 m / 30-70 m along the field aimed at the split point."""
    for _ in range(200):
        y0 = float(rng.uniform(-110, 110)); eye = np.array([edge_x(y0) - float(rng.uniform(40, 160)), y0, tripod(rng)])
        if tree_clear(eye): break
    az = 180.0 + float(rng.uniform(-25, 25)); d0 = dir_from(0.0, az)
    hs = dict(dist0=float(rng.uniform(480, 620)), alt0=float(rng.uniform(40, 70)), speed=float(rng.uniform(22, 30)), lat0=float(rng.uniform(-0.06, 0.06)),
              head=float(rng.uniform(-6, 6)), fsplit=float(rng.uniform(0.38, 0.5)), vlat=float(rng.uniform(8, 13)), vz=float(rng.uniform(0.5, 2.5)), ratio=float(rng.uniform(0.35, 0.65)))
    ts = hs["fsplit"] * sp.get("frames", FR) / FPS; dh = rotz(d0, hs["head"])
    S = eye + d0 * hs["dist0"] + np.array([-d0[1], d0[0], 0.0]) * hs["lat0"] * hs["dist0"]
    Tdr = S - dh * hs["speed"] * ts; Tdr[2] = hs["alt0"] - 0.25 * hs["speed"] * ts * math.tan(math.radians(2.0))
    dv = unit(Tdr - eye); el = float(np.clip(math.degrees(math.asin(dv[2])) + float(rng.uniform(-0.1, 0.15)) * vfov / 2, 1.0, 12.0))
    fwd = dir_from(el, math.degrees(math.atan2(dv[1], dv[0]))); d_dr = float(np.linalg.norm(Tdr - eye)); dist = d_dr
    R = 0.42 * d_dr * math.tan(math.radians(vfov) / 2)
    cams = [dict(eye=eye, tgt=eye + fwd * dist, hfov=hfov, role="reference")]
    yaw = float(rng.choice([-1, 1]) * rng.uniform(8, 20)); pit = float(rng.uniform(1, 4))
    f1 = rotz(fwd, yaw); rt, up, _ = basis(f1); f1 = unit(f1 + math.tan(math.radians(pit)) * up)
    cams.append(dict(eye=eye.copy(), tgt=eye + f1 * dist, hfov=hfov, role="same_centre_rotated", yaw_deg=yaw, pitch_deg=pit))
    rt, up, _ = basis(fwd); flat = unit(fwd * [1, 1, 0])
    for role, (b0, b1) in (("short_baseline", (4, 15)), ("wide_baseline", (30, 70))):
        for _ in range(100):
            b = float(rng.uniform(b0, b1)); e2 = eye + rt * b * float(rng.choice([-1, 1])) + flat * float(rng.uniform(-10, 10)); e2[2] = tripod(rng)
            if e2[0] < edge_x(float(e2[1])) - 15 and tree_clear(e2): break
        cams.append(dict(eye=e2, tgt=Tdr + rng.normal(0, 0.1 * R, 3), hfov=hfov * float(rng.uniform(0.85, 1.15)), role=role, baseline_m=round(float(np.linalg.norm(e2 - eye)), 2)))
    for c in cams: c["focal_mm"] = 20.955 / 2 / math.tan(math.radians(c["hfov"]) / 2)
    return dict(cams=cams, Tdr=Tdr, R=R, ground_target=eye + fwd * dist, d_dr=d_dr, fwd0=fwd, edge_mode="horizon_split", drift=np.zeros(3),
                hsplit=dict(hs, start=S.tolist(), dir=dh.tolist()))

def horizon_split(sp, rig, N, rng, t):
    """One swarm enters over the horizon (480-620 m out, 40-70 m up: about 4-8 deg elevation, above the far tree line), flies at
    the cameras at 22-30 m/s descending gently, then splits into two groups (35-65 % / rest, by lateral position) that diverge
    sideways at 8-13 m/s (one climbing a little, one descending). The split starts at the scripted frame with a 1.5 s smooth ramp."""
    hs = rig["hsplit"]; F = len(t); dh = np.asarray(hs["dir"], float); lat = np.array([-dh[1], dh[0], 0.0]); S = np.asarray(hs["start"], float)
    spacing = float(rng.uniform(*{"sparse": (2.5, 4.0), "medium": (3.0, 5.0), "dense": (2.2, 4.0)}[sp["density"]])); r_s = spacing * N ** (1 / 3) * 0.8
    off = poisson_offsets(rng, N, r_s, 0.8 * spacing) * [1.0, 1.0, 0.45]   # compact formation: every drone within a few m of a neighbour
    C = S[None] - dh[None] * hs["speed"] * t[:, None]; C[:, 2] = hs["alt0"] - 0.25 * hs["speed"] * t * math.tan(math.radians(2.0))
    side = off @ lat; order = np.argsort(side)
    fs = int(round(hs["fsplit"] * F)); ts = fs / FPS; ramp = 1.5
    u = np.clip((t - ts) / ramp, 0, 1); tau = np.where(u < 1, ramp * (u ** 3 - 0.5 * u ** 4), np.maximum(t - ts, 0) - 0.5 * ramp)   # integral of smoothstep speed
    jit = rng.normal(0, 0.05 * spacing, (N, 3)); ph = rng.uniform(0, 6.28, (N, 1))
    Pos = C[:, None] + off[None] + jit[None] * np.sin(1.3 * t[:, None, None] + ph[None])
    ng = _split_n(sp)
    grp = np.ones(N, int)
    if ng >= 3 and N >= 9:
        # three lateral bands (left / centre / right); centre climbs, the sides diverge
        n1 = min(max(N // 3, 3), N - 6); n2 = min(max((N - n1) // 2, 3), N - n1 - 3)
        ga, gc, gb = order[:n1], order[n1:n1 + n2], order[n1 + n2:]
        grp[ga], grp[gc], grp[gb] = 1, 3, 2
        dA = -lat * hs["vlat"] + np.array([0, 0, hs["vz"]])
        dB = lat * hs["vlat"] - np.array([0, 0, 0.6 * hs["vz"]])
        dC = np.array([0.0, 0.0, 1.15 * hs["vz"]])   # stay more central, climb
        Pos[:, ga] += tau[:, None, None] * dA[None, None]
        Pos[:, gb] += tau[:, None, None] * dB[None, None]
        Pos[:, gc] += tau[:, None, None] * dC[None, None]
        gnote = "one swarm (all ids) until split_frame (1-based), then groups a, b and c diverge (a left, b right, c climbs)"
        evg = dict(n_groups=3, group_a_ids=[int(i) + 1 for i in ga], group_b_ids=[int(i) + 1 for i in gb],
                   group_c_ids=[int(i) + 1 for i in gc], note=gnote)
    else:
        na = min(max(int(round(hs["ratio"] * N)), 3), N - 3)
        A = np.zeros(N, bool); A[order[:na]] = True                        # group a = one lateral side of the swarm, group b = the other
        grp = np.where(A, 1, 2)
        dA = -lat * hs["vlat"] + np.array([0, 0, hs["vz"]]); dB = lat * hs["vlat"] - np.array([0, 0, 0.6 * hs["vz"]])
        Pos[:, A] += tau[:, None, None] * dA[None, None]; Pos[:, ~A] += tau[:, None, None] * dB[None, None]
        evg = dict(n_groups=2, group_a_ids=[int(i) + 1 for i in np.nonzero(A)[0]], group_b_ids=[int(i) + 1 for i in np.nonzero(~A)[0]],
                   note="one swarm (all ids) until split_frame (1-based), then groups a and b diverge sideways")
    Pos[..., 2] = np.maximum(Pos[..., 2], 20.0)
    for f in range(F):   # no physical overlaps
        P = Pos[f]
        for _ in range(8):
            D = P[:, None] - P[None]; d = np.linalg.norm(D, axis=2) + np.eye(N) * 1e9; m = d < 1.1
            if not m.any(): break
            P += (np.where(m, (1.1 - d) / d, 0.0)[..., None] * D).sum(1) * 0.5
        Pos[f] = P
    ev = [dict(type="horizon_split", split_frame=fs + 1, divergence_ramp_s=ramp, start_distance_m=round(hs["dist0"], 1), start_altitude_m=round(hs["alt0"], 1),
               approach_speed_mps=round(hs["speed"], 2), lateral_speed_mps=round(hs["vlat"], 2), spacing_m=round(spacing, 2), **evg)]
    return Pos, grp, ev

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
    F = sp.get("frames", FR); t = np.arange(F) / FPS; Tc = rig["Tdr"]; R = rig["R"]; rt, up, fwd = basis(rig["fwd0"])
    def in_vol(): return Tc + rng.uniform(-1, 1) * R * rt + rng.uniform(-1, 1) * 0.6 * R * up + rng.uniform(-0.5, 0.5) * R * fwd
    def rand_vel(scale): d = unit(rng.normal(0, 1, 3) * [1, 1, 0.35]); return d * scale * float(rng.uniform(0.5, 1.0))
    span_t = F / FPS; Pos = np.zeros((F, N, 3)); grp = np.zeros(N, int); events = []
    if rig.get("edge_mode") == "through_trees": return through_trees(sp, rig, N, rng, t)
    if rig.get("edge_mode") == "horizon_split": return horizon_split(sp, rig, N, rng, t)
    if rig.get("edge_mode") == "treeline": return treeline(sp, rig, N, rng, t)
    if rig.get("edge_mode") == "orbit": return orbit_camera(sp, rig, N, rng, t)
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
        if _motion_event(sp, "") == "merge" and N >= 6: nG = max(nG, 2)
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
        ev = _motion_event(sp, ev)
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
            for s_ in np.arange(1.0, 13.0, 1.0):
                Q = Pos[:, ids] + nf * s_
                if (top_at(Q) <= Q[..., 2]).all(): break
            if (top_at(Q) <= Q[..., 2]).all(): Pos[:, ids] = Q
            else: Pos[:, ids, 2] += need.max()          # would have to move too far from the edge: lift above the crowns instead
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

def avoid_trees(Pos, spans, iters=40):
    """trunk / crown avoidance for drones flying between the trees.
    Broadleaf trees: keep clear of the trunk (0.6 m + 3 % of the height, lateral elastic-band push) and stay below the crown
    (crown base ~30 % of the height, 0.5 m margin, within a crown radius of 30 % of the height: altitude cap, min 1.2 m).
    Conifers (branches almost to the ground): lateral keep-out of 0.6 m + 15 % of the height at every altitude.
    Paths are smoothed in time after every iteration. Returns (Pos, min clearance margin in m, >= 0 means no keep-out entered)."""
    F, N, _ = Pos.shape; lo = Pos[..., :2].min((0, 1)) - 12; hi = Pos[..., :2].max((0, 1)) + 12
    sel = np.nonzero((TREES_XYH[:, 0] > lo[0]) & (TREES_XYH[:, 0] < hi[0]) & (TREES_XYH[:, 1] > lo[1]) & (TREES_XYH[:, 1] < hi[1]))[0]
    if not len(sel): return Pos, (float("inf"), 0)
    T = TREES_XYH[sel]; con = TREE_CON[sel]; h = T[:, 2]
    c_lat = np.where(con, 0.6 + 0.15 * h, 0.6 + 0.03 * h) + spans.max() / 2; r_cr = TREES_CR[sel]; z_cap = np.where(con, np.inf, np.maximum(1.2, TREES_CB[sel] - 0.5))
    P = Pos.copy(); z0 = Pos[..., 2].copy()
    def zcap(P):
        d = np.linalg.norm(P[..., None, :2] - T[:, :2], axis=-1); return np.where(d < r_cr, z_cap, np.inf).min(-1)
    for it in range(iters):
        D = P[..., None, :2] - T[:, :2]; d = np.linalg.norm(D, axis=-1) + 1e-6
        pen = np.maximum(0.0, c_lat - d); push = (pen / d)[..., None] * D
        P[..., :2] += 0.6 * push.sum(-2)
        P[1:-1, :, :2] = 0.25 * P[:-2, :, :2] + 0.5 * P[1:-1, :, :2] + 0.25 * P[2:, :, :2]
        if pen.max() < 0.01 and it > 3: break
    zc = zcap(P)
    zt = np.minimum(z0, zc)
    for _ in range(3):   # smooth the altitude, then re-apply the cap (descents / climbs over ~1 s)
        zt[1:-1] = 0.25 * zt[:-2] + 0.5 * zt[1:-1] + 0.25 * zt[2:]; zt = np.minimum(zt, zc)
    P[..., 2] = np.maximum(zt, 1.2)
    D = P[..., None, :2] - T[:, :2]; d = np.linalg.norm(D, axis=-1)
    m = float((d - c_lat).min())
    contact = (d < np.where(con, 0.1 * h, 0.25 + 0.015 * h) + spans.max() / 2).any(-1)    # drone body touching a trunk / conifer branches (rough tree radius)
    return P, (m, int(contact.sum()))

def through_trees(sp, rig, N, rng, t):
    """drones start 8-15 m inside the forest at 1.6-3 m (medium / dense up to 4.5 m) and fly out to the field at 3-5 m/s,
    weaving between the trunks (avoid_trees), below the crowns; one group (medium / dense: 1-3 lateral groups); no split / merge."""
    F = len(t); span_t = F / FPS; nf = unit(rig["drift"] * [1, 1, 0]); lat = np.array([-nf[1], nf[0], 0.0]); S = np.asarray(rig["tt_start"], float)
    v = float(rng.uniform(3, 5)); zhi = 3.0 if sp["density"] == "sparse" else 4.5
    Wl = max(2.0, rig["R"] if sp["view"] != "canopy" else 3.0, math.sqrt(N) * 0.9); Ll = max(3.0, N * 2.4 / (2 * Wl))
    off = np.c_[rng.uniform(-Wl, Wl, N), -rng.uniform(0, Ll, N), rng.uniform(1.6, zhi, N)]
    if sp["view"] == "canopy": t_pass = span_t * 0.15
    else: t_pass = 0.0
    vn = v * (1 + rng.normal(0, 0.05, N)); ph = rng.uniform(0, 6.28, N); wob = rng.uniform(0.05, 0.25, N)
    Pos = (S[None, None] + off[None, :, 0:1] * lat[None, None] + off[None, :, 1:2] * nf[None, None]
           + (vn[None, :, None] * (t[:, None, None] - t_pass)) * nf[None, None])
    Pos[..., 2] = off[None, :, 2] + wob[None] * np.sin(1.3 * t[:, None] + ph[None])
    Pos += (wob[None, :, None] * np.sin(0.9 * t[:, None, None] + 2 * ph[None, :, None])) * lat[None, None]
    if N <= 10: grp = np.arange(1, N + 1)
    else: nG = int(rng.integers(1, 4)); edges_ = np.quantile(off[:, 0], np.linspace(0, 1, nG + 1)[1:-1]); grp = np.searchsorted(edges_, off[:, 0]) + 1
    spans_ = np.full(N, 0.6)
    Pos, _ = avoid_trees(Pos, spans_)
    if N > 1:
        for f in range(F):
            P = Pos[f]
            for _ in range(8):
                D = P[:, None] - P[None]; d = np.linalg.norm(D, axis=2) + np.eye(N) * 1e9; m = d < 1.1
                if not m.any(): break
                P += (np.where(m, (1.1 - d) / d, 0.0)[..., None] * D).sum(1) * 0.5
            Pos[f] = P
    Pos, (mclr, ncont) = avoid_trees(Pos, spans_, iters=60); Pos[..., 2] = np.maximum(Pos[..., 2], 1.2)
    ev = [dict(type="through_trees", start_frame=1, speed_mps=round(v, 2), direction_xy=np.round(nf[:2], 4).tolist(), start_depth_in_forest_m=round(float(S[0] - edge_x(float(S[1]))), 2),
               min_keepout_margin_m=round(mclr, 3), drone_frames_touching_a_tree=ncont, note="drones fly from inside the forest out to the field between the trunks, below the crowns")]
    return Pos, grp, ev

# ---------------- single still camera batches (sequences/sc_*.json, tools/fma_catalog.py sc_specs) ----------------
# One ground-level tripod per sequence (cam0 only, NCAM is forced to 1); the viewpoint (cam_view) changes across sequences:
#   field_edge  open field, 40-160 m from the forest edge, facing the tree line, pitch 2-10 deg
#   path        beside the dirt path (1.6-3 m off its centre line, 30-220 m before the forest), looking along it toward the forest, pitch 2-10 deg
#   edge_out    4-12 m in front of the tree line, looking out over the field (away from the forest), pitch 3-14 deg
#   clearing    in the trees: a forest clearing, looking toward the tree line / up through the gaps, pitch 10-35 deg (groups: up to 60 deg to keep
#               the volume above the crowns in the frame; treeline: 18-60 deg)
#   sky_up      open field, 35-150 m from the edge, looking up 35-65 deg (orbit: 28-45 deg)
#   oblique     open field, 30-120 m from the edge, heading 35-70 deg off the forest normal (across the field and the tree line), pitch 3-14 deg
# Patterns: groups / along / out_of (same motion as in the 72), treeline (over the canopy, hidden by the crowns part of the time),
# orbit (approach the camera, then circle it).
SC_PATH = np.array(PARK["paths"][0]["points"], float) if PARK.get("paths") else None
def sc_yaw(v): return math.degrees(math.atan2(float(v[1]), float(v[0])))
def sc_field_ok(p):
    """open-field tripod: clear of every tree (tree_clear), 25 m or more in front of the forest edge, not at the far end of the field."""
    return bool(tree_clear(p) and p[0] < edge_x(float(p[1])) - 25.0 and p[0] > FIELD_END + 25.0)
def sc_edge_hit(eye, az, reach=450.0):
    """first forest-edge point on the horizontal ray from eye at heading az (deg); None if the ray does not reach the edge."""
    d = dir_from(0.0, az)
    for s in np.arange(5.0, reach, 2.0):
        p = eye + d * s
        if abs(p[1]) > 400.0: return None
        if p[0] >= edge_x(float(p[1])): return np.array([edge_x(float(p[1])), float(p[1]), 0.0])
    return None

def sc_eye(sp, rng):
    """tripod position, heading (deg) and pitch range (deg) of the single still camera for the sequence's cam_view."""
    cv = sp["cam_view"]; tl = sp.get("edge_mode") == "treeline"
    if cv == "clearing":
        eye, _ = clearing_spot(rng); _, _, nf = edge_frame(float(eye[1])); az0 = sc_yaw(nf)
        az = az0 + float(rng.uniform(-80, 80)) if rng.random() < 0.75 else az0 + 180.0 + float(rng.uniform(-50, 50))
        return eye, az, ((18.0, 45.0) if tl else (10.0, 35.0))
    if cv == "path" and SC_PATH is not None and len(SC_PATH) > 2:
        P = SC_PATH; ex = np.interp(P[:, 1], EDGE_Y, EDGE_X)
        ok = np.nonzero((P[:-1, 0] < ex[:-1] - 30) & (P[:-1, 0] > ex[:-1] - 220) & (P[:-1, 0] > FIELD_END + 30))[0]
        if len(ok):
            i = int(ok[int(rng.integers(len(ok)))]); tg = unit(np.r_[P[i + 1] - P[i], 0.0]); lat = np.array([-tg[1], tg[0], 0.0])
            eye = np.r_[P[i], 0.0] + lat * float(rng.choice([-1, 1])) * float(rng.uniform(1.6, 3.0)); eye[2] = tripod(rng)
            return eye, sc_yaw(tg) + float(rng.uniform(-12, 12)), (2.0, 10.0)
    y0 = float(rng.uniform(-130, 130)); E, tg, nf = edge_frame(y0); az_f = sc_yaw(-nf)
    if cv == "edge_out":
        eye = E + nf * float(rng.uniform(4, 12)); eye[2] = tripod(rng); return eye, sc_yaw(nf) + float(rng.uniform(-35, 35)), (3.0, 14.0)
    if cv == "sky_up":
        eye = E + nf * float(rng.uniform(35, 150)); eye[2] = tripod(rng)
        return eye, (az_f + float(rng.uniform(-55, 55)) if rng.random() < 0.65 else float(rng.uniform(0, 360))), (35.0, 65.0)
    if cv == "oblique":
        eye = E + nf * float(rng.uniform(30, 120)); eye[2] = tripod(rng)
        return eye, az_f + float(rng.choice([-1, 1])) * float(rng.uniform(35, 70)), (3.0, 14.0)
    eye = E + nf * float(rng.uniform(40, 160)); eye[2] = tripod(rng); return eye, az_f + float(rng.uniform(-20, 20)), (2.0, 10.0)   # field_edge

def design_rig_sc(sp, rng):
    """single still ground-level camera (cam0, role single_still) and the drone volume / flight path of the sequence's pattern."""
    mode, cv = sp.get("edge_mode", "none"), sp["cam_view"]; best = None
    for _ in range(400):
        hfov = float(rng.uniform(50, 72)); vfov = 2 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2) * H / W))
        eye, az, (el0, el1) = sc_eye(sp, rng); el = float(rng.uniform(el0, el1)); drift = np.zeros(3); extra = {}; ok = True; score = 1.0
        placement = dict(cam_view=cv)
        if cv in ("clearing", "edge_out"):
            if not trunk_clear(eye): continue
        elif not sc_field_ok(eye): continue
        if mode in ("along", "out_of"):
            E = sc_edge_hit(eye, az)
            if E is None: continue
            _, tg, nf = edge_frame(float(E[1]))
            if mode == "along":     # in front of the tree line, below the canopy top, moving along it
                Tdr = E + nf * float(rng.uniform(9, 14)); Tdr[2] = float(rng.uniform(7, 14)); drift = tg * float(rng.uniform(2.5, 5.0)) * float(rng.choice([-1, 1]))
            else:                   # start above the canopy at the edge, fly out over the field, descending a little
                Tdr = E + nf * float(rng.uniform(0, 8)); Tdr[2] = float(rng.uniform(27, 33)); drift = nf * float(rng.uniform(5, 8)) + np.array([0, 0, -float(rng.uniform(0.5, 1.5))])
            dv = unit(Tdr - eye); el_t = math.degrees(math.asin(dv[2])); az = sc_yaw(dv) + float(rng.uniform(-0.2, 0.2)) * hfov / 2
            el = float(np.clip(el_t + float(rng.uniform(-0.1, 0.35)) * vfov / 2, 1.0, 18.0)); fwd = dir_from(el, az); d_dr = float(np.linalg.norm(Tdr - eye))
        elif mode == "treeline":
            tm = sp.get("treeline_mode", "cross"); spd = float(rng.uniform(6, 11) if tm == "cross" else rng.uniform(6, 10)); clr = float(rng.uniform(0.5, 5.0))
            if cv == "clearing":   # over the canopy around the clearing, crossing the camera's view
                tm = "cross"; S = eye + dir_from(0.0, az) * float(rng.uniform(5, 25)); S[2] = 0.0; dirc = dir_from(0.0, float(rng.uniform(0, 360))); aimP = S.copy()
            else:
                E = sc_edge_hit(eye, az)
                if E is None: continue
                _, tg, nf = edge_frame(float(E[1]))
                if tm == "cross": S = E - nf * float(rng.uniform(15, 60)); dirc = tg * float(rng.choice([-1, 1])); aimP = S.copy()
                else: S = E - nf * float(rng.uniform(60, 110)) + tg * float(rng.uniform(-20, 20)); dirc = unit(nf + tg * float(rng.uniform(-0.3, 0.3))); aimP = E - nf * 8.0
                S[2] = 0.0
            ctop = max(float(top_at(aimP[:2])), 15.0); Tdr = aimP.copy(); Tdr[2] = ctop + clr
            dv = unit(Tdr - eye); el_t = math.degrees(math.asin(dv[2])); az = sc_yaw(dv) + float(rng.uniform(-0.15, 0.15)) * hfov / 2
            el = (float(np.clip(el_t + float(rng.uniform(-0.15, 0.15)) * vfov / 2, 18.0, 60.0)) if cv == "clearing"
                  else float(np.clip(el_t - float(rng.uniform(0.0, 0.3)) * vfov / 2, 1.0, 25.0)))
            fwd = dir_from(el, az); d_dr = float(np.linalg.norm(Tdr - eye))
            extra = dict(treeline=dict(mode=tm, start=S.tolist(), dir=unit(dirc * [1, 1, 0]).tolist(), speed=spd, clearance=clr, canopy_m=round(ctop, 2)))
            # the crowns must hide the drones part of the time, not always: line of sight from the lens to the path over the canopy
            # (same altitude logic as treeline(): a small probe formation, 10 m ahead / behind and 4 m to the sides, lifted with sc_lift)
            F_ = 150; t_ = np.arange(F_) / FPS; L0 = -spd * F_ / FPS / 2 if tm == "cross" else 0.0   # fixed 15 s probe: the camera does not depend on FRAMES_SC
            dd = unit(dirc * [1, 1, 0]); ll = np.array([-dd[1], dd[0], 0.0]); po = np.array([[0, 0], [10, 0], [-10, 0], [0, 4], [0, -4]], float)
            Qs = S[None, None] + (L0 + spd * t_[:, None] + po[None, :, 0])[..., None] * dd + po[None, :, 1:2] * ll; Qs[..., 2] = 0.0
            Q = sc_lift(Qs, np.ones(len(po), int), clear=clr, floor=(17.5 if tm == "emerge" else 10.0), exact=True)[::6, 0]
            Q = Q[[bool(q[0] > edge_x(float(q[1])) - 5.0) for q in Q]] if tm == "emerge" else Q   # emerge: the part over the forest
            occ = float(np.mean([not sight_clear(np.asarray(eye), q) for q in Q])) if len(Q) else 0.0
            lo_, hi_ = (0.1, 0.95) if cv == "clearing" else (0.25, 0.85); placement["treeline_line_of_sight_through_crowns_est"] = round(occ, 3)
            if not lo_ <= occ <= hi_: ok = False; score = 0.3 - abs(occ - 0.5) * 0.1
        elif mode == "orbit":
            el = float(rng.uniform(28, 45)) if cv == "sky_up" else float(rng.uniform(6, 16))
            r = float(rng.uniform(16, 32)); z_orb = float(rng.uniform(9, 20)); D0 = float(rng.uniform(70, 120)); z0 = float(rng.uniform(18, 35))
            az_a = az + float(rng.uniform(-0.3, 0.3)) * hfov / 2                       # the drones come in from where the camera looks
            P0 = eye + dir_from(0.0, az_a) * D0; P0[2] = z0
            a_ = np.linspace(0, 2 * np.pi, 72, endpoint=False); ring = eye[None] * [1, 1, 0] + np.c_[np.cos(a_), np.sin(a_), np.zeros(72)] * (r + 8.0)
            ring_ok = bool((top_at(ring) <= 0).all() and all(p[0] < edge_x(float(p[1])) - 10.0 and p[0] > FIELD_END + 15.0 for p in ring))
            fwd = dir_from(el, az); Tdr = eye + dir_from(0.0, az_a) * r; Tdr[2] = z_orb; d_dr = float(np.linalg.norm(Tdr - eye))
            extra = dict(orbit=dict(radius=r, alt=z_orb, start=P0.tolist(), start_alt=z0, dir_sign=float(rng.choice([-1, 1])), ring_clear=ring_ok))
            ok = ring_ok; score = 0.0 if not ring_ok else 1.0
        else:                       # groups: a drone volume in front of the camera, above the crowns
            fwd = dir_from(el, az); d_dr = float(rng.uniform(35, 80) if cv == "clearing" else (rng.uniform(30, 90) if cv == "sky_up" else rng.uniform(25, 80)))
            Tdr = eye + fwd * d_dr; Tdr[2] = max(Tdr[2], 14.0 if cv == "sky_up" else 10.0)
        R = 0.42 * d_dr * math.tan(math.radians(vfov) / 2)
        if mode in ("none", "along"): Tdr[2] = max(Tdr[2], float(top_at(Tdr[:2])) + (0.6 * R if mode == "none" else 0.0))   # drone volume not inside the canopy
        if mode == "none":          # re-aim at the lifted volume (it must stay in the frame)
            dv = unit(Tdr - eye); el_t = math.degrees(math.asin(dv[2]))
            if abs(el_t - el) > 0.4 * vfov / 2: el = float(np.clip(el_t + float(rng.uniform(-0.2, 0.2)) * vfov / 2, el0, max(el1, 60.0))); fwd = dir_from(el, az); d_dr = float(np.linalg.norm(Tdr - eye)); R = 0.42 * d_dr * math.tan(math.radians(vfov) / 2)
        if cv in ("clearing", "edge_out"):
            fd = foliage_dist(eye); so = sky_open(eye, fwd, hfov) if cv == "clearing" else 1.0
            placement.update(min_foliage_dist_m=round(fd, 2), sky_open_frac_cam0=round(so, 3))
            score = min(score, fd / FOLIAGE_CLEAR, so / SKY_OPEN_MIN); ok = ok and fd >= FOLIAGE_CLEAR and so >= SKY_OPEN_MIN
        if mode in ("none", "along") and cv != "clearing" and not sight_clear(np.asarray(eye), np.asarray(Tdr)): ok = False; score = min(score, 0.5)
        cam = dict(eye=eye, tgt=eye + fwd * d_dr, hfov=hfov, role="single_still", cam_view=cv); cam["focal_mm"] = 20.955 / 2 / math.tan(math.radians(hfov) / 2)
        rig = dict(cams=[cam], Tdr=Tdr, R=R, ground_target=eye + fwd * d_dr, d_dr=d_dr, fwd0=fwd, edge_mode=mode, drift=drift, placement=placement, **extra)
        if ok: return rig
        if best is None or score > best[0]: best = (score, rig)
    if best is None: raise RuntimeError(f"{sp['seq_id']}: no single-camera placement for cam_view {cv} / pattern {mode}")
    log("single camera: no fully clear placement for", sp["seq_id"], "using the best one, score", round(best[0], 3))
    return best[1]

def sc_formation(rng, N, density):
    """formation offsets (N, 3) in the path frame (along, across, up) and group ids. sparse: a loose single-file trail, one group per
    drone; medium / dense: 1-3 compact groups one behind the other along the path."""
    if density == "sparse":
        gap = float(rng.uniform(4, 8)); off = np.c_[-gap * np.arange(N) + rng.normal(0, 0.8, N), rng.normal(0, 2.0, N), rng.normal(0, 1.0, N)]
        off[:, 0] -= off[:, 0].mean(); return off, np.arange(1, N + 1)
    nG = int(rng.integers(1, 3)) if density == "medium" else int(rng.integers(2, 4)); nG = min(nG, max(1, N // 6))
    sizes = np.full(nG, N // nG); sizes[: N % nG] += 1; spacing = float(rng.uniform(2.0, 4.0) if density == "medium" else rng.uniform(1.6, 2.8))
    off = np.zeros((N, 3)); grp = np.zeros(N, int); k0 = 0; x0 = 0.0
    for g in range(nG):
        r_g = spacing * sizes[g] ** (1 / 3) * 0.75; o = poisson_offsets(rng, int(sizes[g]), r_g, 0.8 * spacing) * [1.0, 1.0, 0.5]
        o[:, 0] += x0; ids = np.arange(k0, k0 + sizes[g]); off[ids] = o; grp[ids] = g + 1; k0 += sizes[g]
        x0 -= 2.2 * r_g + float(rng.uniform(6, 14))
    off[:, 0] -= off[:, 0].mean(); return off, grp

def sc_sep(Pos, dmin=1.1):
    """keep drones from overlapping physically (smooth pairwise push, a few iterations per frame)."""
    F, N, _ = Pos.shape
    if N < 2: return Pos
    for f in range(F):
        P = Pos[f]
        for _ in range(8):
            D = P[:, None] - P[None]; d = np.linalg.norm(D, axis=2) + np.eye(N) * 1e9; m = d < dmin
            if not m.any(): break
            P += (np.where(m, (dmin - d) / d, 0.0)[..., None] * D).sum(1) * 0.5
        Pos[f] = P
    return Pos

def sc_lift(Pos, grp, clear=0.0, floor=6.0, exact=False, up=3.0, down=2.0):
    """rigid per-group altitude change so every drone stays clear m or more above the crown keep-out (tree top + 2 m within a crown
    radius + 1.2 m) and floor m or more above the ground. exact=True also brings the group down to that height (canopy following);
    climbs start early (<= up m/s), descents are slow (<= down m/s)."""
    F = Pos.shape[0]
    for g in np.unique(grp):
        ids = np.nonzero(grp == g)[0]; top = top_at(Pos[:, ids])
        req = np.maximum(np.where(top > 0, top + clear, 0.0), floor)
        need = (req - Pos[:, ids, 2]).max(1)
        if not exact: need = np.maximum(need, 0.0)
        env = need.copy()
        for f in range(F - 2, -1, -1): env[f] = max(env[f], env[f + 1] - up / FPS)
        for f in range(1, F): env[f] = max(env[f], env[f - 1] - down / FPS)
        Pos[:, ids, 2] += env[:, None]
    return Pos

def treeline(sp, rig, N, rng, t):
    """drones fly over the forest canopy at the tree line. cross: along the tree line 15-60 m behind the edge (clearing cameras: over the
    canopy around the clearing); emerge: from 60-110 m inside the forest out over the tree line, then down to 15-25 m over the field.
    Altitude follows the crowns (tree top + 2 m + 0.5-5 m clearance; climbs <= 3 m/s, descents <= 2 m/s), so the crowns between the
    tripod and the drones hide them part of the time. Every drone stays in the ground truth while hidden (centre_occluded,
    occluded_by = 0, occluded_by_scene in frames.jsonl; under_canopy stays false: they are above the crowns)."""
    tl = rig["treeline"]; F = len(t); span_t = F / FPS; S = np.asarray(tl["start"], float); d = unit(np.asarray(tl["dir"], float) * [1, 1, 0])
    lat = np.array([-d[1], d[0], 0.0]); off, grp = sc_formation(rng, N, sp["density"])
    s0 = -tl["speed"] * span_t / 2 if tl["mode"] == "cross" else 0.0
    sarc = s0 + tl["speed"] * t[:, None] + off[None, :, 0]
    Pos = S[None, None] + sarc[..., None] * d[None, None] + off[None, :, 1:2] * lat[None, None]
    ph = rng.uniform(0, 6.28, N); Pos[..., 2] = off[None, :, 2] + 0.4 * np.sin(1.1 * t[:, None] + ph[None])
    floor = float(rng.uniform(15, 25)) if tl["mode"] == "emerge" else 10.0
    Pos = sc_sep(Pos); Pos = sc_lift(Pos, grp, clear=tl["clearance"], floor=floor, exact=True)
    over = top_at(Pos) > 0
    ev = [dict(type="treeline_" + tl["mode"], start_frame=1, speed_mps=round(tl["speed"], 2), clearance_above_crown_keepout_m=round(tl["clearance"], 2),
               direction_xy=np.round(d[:2], 4).tolist(), path_centre_m=np.round(S, 2).tolist(), field_altitude_m=round(floor, 1) if tl["mode"] == "emerge" else None,
               fraction_drone_frames_over_canopy=round(float(over.mean()), 4),
               note="drones over the canopy at the tree line; crowns between the camera and the drones hide them part of the time (still in the GT)")]
    return Pos, grp, ev

def orbit_camera(sp, rig, N, rng, t):
    """drones approach the still camera from 70-120 m out (18-35 m up, from where it looks), join a circle of 16-32 m radius around
    the tripod at 9-20 m above the ground on its tangent and circle it: one full turn for the whole formation when the clip is long
    enough (speed 6-16 m/s fitted to the clip length). The circle is in the open field clear of every crown (checked in design_rig_sc);
    any crown on the approach is cleared by a rigid lift. The formation is kept narrow enough to stay 12 m or more inside the circle."""
    o = rig["orbit"]; F = len(t); span_t = F / FPS; eye = np.asarray(rig["cams"][0]["eye"], float); C = eye * [1, 1, 0]
    P0 = np.asarray(o["start"], float) * [1, 1, 0]; D0 = float(np.linalg.norm((P0 - C)[:2])); off, grp = sc_formation(rng, N, sp["density"])
    width = float(np.abs(off[:, 1]).max()) if N else 0.0; r = min(max(o["radius"], width + 12.0), D0 - 5.0)
    a0 = math.atan2(P0[1] - C[1], P0[0] - C[0]); aT = a0 + o["dir_sign"] * math.acos(r / D0)
    T = C + r * np.array([math.cos(aT), math.sin(aT), 0.0]); L = float(np.linalg.norm((T - P0)[:2])); dA = unit(T - P0)
    sgn = 1.0 if ((T - C)[0] * dA[1] - (T - C)[1] * dA[0]) > 0 else -1.0       # +1: counter-clockwise seen from above
    trail = float(max(0.0, -off[:, 0].min())); v = float(np.clip((L + 2 * math.pi * r + trail) / (0.92 * span_t), 6.0, 16.0))
    s = v * t[:, None] + off[None, :, 0]; P = np.zeros(s.shape + (3,)); Hd = np.zeros(s.shape + (3,)); a = s < L
    P[a] = P0 + s[a][:, None] * dA; Hd[a] = dA
    ang = aT + sgn * (s[~a] - L) / r; P[~a] = C + r * np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], -1)
    Hd[~a] = sgn * np.stack([-np.sin(ang), np.cos(ang), np.zeros_like(ang)], -1)
    lat = np.stack([-Hd[..., 1], Hd[..., 0], np.zeros_like(Hd[..., 0])], -1); Pos = P + off[None, :, 1:2] * lat
    u = np.clip(s / max(L, 1e-3), 0, 1); w = u * u * (3 - 2 * u); ph = rng.uniform(0, 6.28, N)
    Pos[..., 2] = o["start_alt"] * (1 - w) + o["alt"] * w + off[None, :, 2] + 0.5 * np.sin(0.7 * t[:, None] + ph[None])
    Pos = sc_sep(Pos); Pos = sc_lift(Pos, grp, clear=1.0, floor=6.0, exact=False)
    turns = float(max(0.0, (v * span_t + off[:, 0].min() - L) / (2 * math.pi * r))) if N else 0.0
    ev = [dict(type="orbit_camera", orbit_start_frame=int(math.ceil(L / v * FPS)) + 1, radius_m=round(r, 2), altitude_m=round(o["alt"], 2),
               approach_start_distance_m=round(D0, 1), approach_start_altitude_m=round(o["start_alt"], 1), speed_mps=round(v, 2),
               direction="ccw" if sgn > 0 else "cw", turns_completed_by_whole_formation=round(min(turns, 9.0), 3),
               min_distance_to_camera_m=round(float(np.linalg.norm(Pos - eye, axis=-1).min()), 2), circle_clear_of_trees=bool(o.get("ring_clear", True)),
               note="drones fly in toward the still camera, then circle it; the camera does not move, so they leave and re-enter the frame")]
    return Pos, grp, ev

def orientations(Pos):
    V = np.gradient(Pos, 1 / FPS, axis=0); sp = np.linalg.norm(V[..., :2], axis=-1)
    yaw = np.degrees(np.arctan2(V[..., 1], V[..., 0])); pitch = np.clip(sp * 2.0, 0, 20)
    return V, yaw, pitch

# ---------------- stage ----------------
PASS = os.environ.get("MASK_PASS", "same"); assert PASS in ("same", "rgb", "masks"), PASS
CULL = os.environ.get("TREE_CULL", "frustum" if PASS == "masks" else "none"); NO_SEG = PASS == "rgb" or (SHOWCASE and os.environ.get("NO_SEG", "1") == "1")
OUT_DIRS = ("rgb", "rgb_clean", "depth") + (() if PASS == "rgb" else ("masks", "masks_all", "gt"))
def _done(sid): return os.path.exists(os.path.join(OUT, sid, "meta.json"))
def _rgb_done(sid): return os.path.exists(os.path.join(OUT, sid + "_rgbpass", "rgb_done.json"))
# WEATHER / OVERLAY / SKY_OVERRIDE / OVERLAY_OVERRIDE replace the scheduled sky and overlay (recorded in meta).
# PATTERN / CAMS / VIEW / DENSITY / SPLIT select sequences (with SEQ_IDS if set, otherwise the SEQ_START/SEQ_END range).
_w_sky, _w_ov = CAT.parse_weather(os.environ.get("WEATHER", ""))
SKY_OVERRIDE = os.environ.get("SKY_OVERRIDE", "") or _w_sky
OVERLAY_OVERRIDE = os.environ.get("OVERLAY_OVERRIDE", "") or os.environ.get("OVERLAY", "") or _w_ov
if OVERLAY_OVERRIDE == "rain": OVERLAY_OVERRIDE = "rain_light"
assert not SKY_OVERRIDE or SKY_OVERRIDE in SKIES, ("SKY_OVERRIDE / WEATHER sky must be one of", list(SKIES))
assert not OVERLAY_OVERRIDE or OVERLAY_OVERRIDE in CAT.OVERLAY_NAMES, ("OVERLAY / WEATHER overlay must be one of", CAT.OVERLAY_NAMES)
DISTRACTORS = os.environ.get("DISTRACTORS", "") or os.environ.get("DX_OVERRIDE", "")
SEQ_IDS = [x for x in os.environ.get("SEQ_IDS", "").split(",") if x]      # explicit list of seq_ids (overrides SEQ_START / SEQ_END)
_sel = [i for i, s_ in enumerate(SPECS) if s_["seq_id"] in SEQ_IDS] if SEQ_IDS else list(range(S0, min(S1, N_MAIN)))
assert not SEQ_IDS or len(_sel) == len(SEQ_IDS), ("unknown seq_id in SEQ_IDS", sorted(set(SEQ_IDS) - {s_["seq_id"] for s_ in SPECS}))
_filt = CAT.filters_from_env()
if CAT.has_select(_filt):
    _keep = {s_["seq_id"] for s_ in CAT.select(SPECS, pattern=_filt["pattern"] or None, cams=_filt["cams"] or None,
                                               view=_filt["view"] or None, density=_filt["density"] or None, split=_filt["split"] or None,
                                               batch=_filt["batch"] or None, cam_view=_filt["cam_view"] or None)}
    _sel = [i for i in _sel if SPECS[i]["seq_id"] in _keep]
    if not _sel: raise SystemExit("no sequences match PATTERN / CAMS / VIEW / DENSITY / SPLIT; run: ./tools/run_preset.sh list")
_SC = [bool(SPECS[i].get("single_cam")) for i in _sel]   # single still camera sequences: exactly one camera (cam0)
if any(_SC):
    if not all(_SC): raise SystemExit("single still camera sequences (sc_*) and 4-camera sequences cannot share one run (NCAM is per run): render them separately")
    if NCAM != 1: log("single still camera sequences: NCAM", NCAM, "-> 1")
    NCAM = 1
todo = [] if SHOWCASE else [s for s in _sel if not _done(SPECS[s]["seq_id"]) and
                            (PASS == "same" or (PASS == "rgb" and not _rgb_done(SPECS[s]["seq_id"])) or (PASS == "masks" and _rgb_done(SPECS[s]["seq_id"])))]
if not SHOWCASE:
    log("seqs", S0, S1, "pass", PASS, "tree cull", CULL, "todo", [SPECS[s]["seq_id"] for s in todo])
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
# ground: GROUND_MAT=pbr (default) blends six CC0 PBR scans in an MDL material (tools/ground_mdl.py, textures from fetch_ground_textures.py,
# masks from make_park.py); GROUND_MAT=preview is the old single 8192 px colour texture (no normal / roughness maps).
GROUND_MAT = os.environ.get("GROUND_MAT", "pbr"); GROUND_RES = os.environ["GROUND_RES"]; gtex = None
if GROUND_MAT == "pbr":
    import ground_mdl
    _mdl, _miss = ground_mdl.write_mdl(os.path.join(ROOT, "assets", "ground"), GROUND_RES)
    for _alt in [r_ for r_ in ("4k", "2k") if r_ != GROUND_RES]:     # the other resolution if only that one was fetched
        if not _miss: break
        log("ground: no", GROUND_RES, "scans, trying", _alt); _mdl, _miss2 = ground_mdl.write_mdl(os.path.join(ROOT, "assets", "ground"), _alt)
        if not _miss2: GROUND_RES, _miss = _alt, []
    if _miss: log("ground: missing", _miss, "-> run tools/fetch_ground_textures.py and make_park.py; using GROUND_MAT=preview"); GROUND_MAT = "preview"
    else: gmat = ground_mdl.bind_material(stage, "/Root/Looks/GroundPBR", _mdl); log("ground: PBR material", _mdl, GROUND_RES)
if GROUND_MAT != "pbr":
    gmat, gtex = preview_mat("/Root/Looks/Ground", os.path.join(PARKDIR, "park_ground.jpg").replace("\\", "/"))
omat, _ = preview_mat("/Root/Looks/Outer", None, (0.22, 0.27, 0.15))
GROUND_HALF = 450.0
ground_plane("/Root/Ground/Textured", GROUND_HALF, 0.0, 1.0, gmat)
ground_plane("/Root/Ground/Outer", 20000.0, -3.0, 1.0, omat)
# trees: every tree of the layout is a real NVIDIA vegetation model (local copies, cm units -> scale 0.01), one PointInstancer with one
# prototype per species. TREE_CULL=frustum keeps only the trees whose bounding sphere touches a camera frustum (used by the masks pass).
TREE_FRAC = float(os.environ.get("TREE_FRAC", "1.0")); TREE_USE = [t for j, t in enumerate(PARK["trees"]) if (j * 0.6180339) % 1.0 < TREE_FRAC]
def instancer(path, items, protos, idx_of, scale_of):
    inst = UsdGeom.PointInstancer.Define(stage, path); inst.CreatePrototypesRel().SetTargets(protos)
    for a_ in ("ProtoIndices", "Positions", "Orientations", "Scales"): getattr(inst, f"Create{a_}Attr")([])
    refill(inst, items, idx_of, scale_of); return inst
def tree_quat(t):
    """yaw about z, then a lean of lean_deg towards lean_az_deg (tools/trees_nc.py; 0 for older layouts)."""
    qy = Gf.Quatd(math.cos(math.radians(t["yaw_deg"]) / 2), 0, 0, math.sin(math.radians(t["yaw_deg"]) / 2)); ln = math.radians(t.get("lean_deg", 0.0))
    if ln == 0: q = qy
    else:
        a = math.radians(t.get("lean_az_deg", 0.0)); q = Gf.Quatd(math.cos(ln / 2), Gf.Vec3d(-math.sin(a), math.cos(a), 0) * math.sin(ln / 2)) * qy
    return Gf.Quath(q.GetReal(), *q.GetImaginary())
def refill(inst, items, idx_of, scale_of):
    inst.GetProtoIndicesAttr().Set([idx_of(t) for t in items]); inst.GetPositionsAttr().Set([Gf.Vec3f(t["x"], t["y"], 0.0) for t in items])
    inst.GetOrientationsAttr().Set([tree_quat(t) for t in items])
    inst.GetScalesAttr().Set([Gf.Vec3f(*scale_of(t)) for t in items])
TU = np.array([[t["x"], t["y"], t["height_m"]] for t in TREE_USE])
def frustum_trees(cams_, margin=1.1):
    """indices of TREE_USE whose bounding sphere (centre 0.55 h, radius 0.6 h + 1 m) is inside / touches any camera frustum, or within 5 m of a camera."""
    keep = np.zeros(len(TU), bool); C = np.c_[TU[:, 0], TU[:, 1], 0.55 * TU[:, 2]]; r = 0.6 * TU[:, 2] + 1.0
    for c in cams_:
        e = np.asarray(c["eye"], float); rt, up, fw = basis(np.asarray(c["tgt"], float) - e); D = C - e; z = D @ fw
        tx = math.tan(math.radians(c["hfov"]) / 2) * margin; ty = tx * H / W
        keep |= (z > -r) & (np.abs(D @ rt) < tx * z + r * math.sqrt(1 + tx * tx)) & (np.abs(D @ up) < ty * z + r * math.sqrt(1 + ty * ty))
        keep |= np.hypot(TU[:, 0] - e[0], TU[:, 1] - e[1]) < 5.0
    return np.nonzero(keep)[0]
# one prototype per (species, leaf tint): TREE_TINTS leaf colour variants (OmniPBR diffuse_tint on the leaf shaders; tools/trees_nc.py TINTS)
import trees_nc
TREE_TINTS = max(1, min(len(trees_nc.TINTS), int(os.environ.get("TREE_TINTS", str(len(trees_nc.TINTS))))))
SPECIES = sorted({t["species"] for t in TREE_USE}); PKEYS = sorted({(t["species"], int(t.get("tint", 0)) % TREE_TINTS) for t in TREE_USE}); PIDX = {k: i for i, k in enumerate(PKEYS)}; protos = []
for sp_, k_ in PKEYS:
    pr = stage.DefinePrim(f"/Root/Park/Trees/Prototypes/{sp_}_t{k_}", "Xform"); pr.GetReferences().AddReference(os.path.join(TREEDIR, sp_ + ".usd").replace("\\", "/")); protos.append(pr.GetPath())
NV_IDX = lambda t: PIDX[(t["species"], int(t.get("tint", 0)) % TREE_TINTS)]
NV_SC = lambda t: (0.01 * t["scale"] * t.get("sxy", 1.0), 0.01 * t["scale"] * t.get("sxy", 1.0), 0.01 * t["scale"])   # crown width x sxy, height as laid out
# summer foliage: the Red_Oak model ships autumn (red / orange) leaf materials and Red_Maple one red variant -> rebind them to the green leaf materials
LEAF_SWAP = {"Red_Oak_leaves_Mat": "Shumard_Oak_leaf_Mat2", "Red_Oak_leaves_v2_Mat": "Shumard_Oak_leaf_v2_Mat2", "Red_Oak_leaves_v3_Mat": "Shumard_Oak_leaf_v3_Mat2",
             "Red_Oak_leaves_v4_Mat": "Shumard_Oak_leaf_v4_Mat2", "Red_Maple_Leaf_v2_Mat": "Red_Maple_Leaf_Mat"} if os.environ.get("SUMMER_LEAVES", "1") == "1" else {}
n_swap = 0
for pr_ in stage.Traverse():
    if not str(pr_.GetPath()).startswith("/Root/Park/Trees/Prototypes/") or pr_.GetTypeName() != "Shader": continue
    a_ = pr_.GetAttribute("info:mdl:sourceAsset")
    if not a_ or not a_.Get(): continue
    stem = os.path.splitext(os.path.basename(a_.Get().path))[0]
    if stem in LEAF_SWAP:
        new = LEAF_SWAP[stem]; rp = a_.Get().resolvedPath or os.path.join(TREEDIR, "materials", stem + ".mdl")   # absolute: the override lives in our stage layer
        new_mdl = os.path.join(os.path.dirname(rp), new + ".mdl"); a_.Set(Sdf.AssetPath(new_mdl.replace("\\", "/"))); n_swap += 1
        sub = pr_.GetAttribute("info:mdl:sourceAsset:subIdentifier")
        if sub and sub.Get(): sub.Set(new)
        # textures authored on the shader prim (e.g. Red_Oak's autumn diffuse_texture) override the new material's defaults: point them
        # at the new material's own textures
        _txt = open(new_mdl, errors="ignore").read() if os.path.exists(new_mdl) else ""
        for _in in ("diffuse_texture", "normalmap_texture", "reflectionroughness_texture"):
            _a = pr_.GetAttribute("inputs:" + _in); _m = re.search(_in + r'\s*:\s*texture_2d\("([^"]+)"', _txt)
            if _a and _a.HasAuthoredValue() and _m: _a.Set(Sdf.AssetPath(os.path.normpath(os.path.join(os.path.dirname(new_mdl), _m.group(1))).replace("\\", "/")))
log("summer leaves: rebound", n_swap, "leaf shaders")
BARK_KEYS = ("bark", "trunk"); n_tint = 0; _omnipbr = {}
for pr_ in stage.Traverse():
    ps_ = str(pr_.GetPath())
    if not ps_.startswith("/Root/Park/Trees/Prototypes/") or pr_.GetTypeName() != "Shader": continue
    k_ = int(ps_.split("/")[5].rsplit("_t", 1)[1])
    if k_ == 0: continue
    a_ = pr_.GetAttribute("info:mdl:sourceAsset")
    if not a_ or not a_.Get(): continue
    stem = os.path.splitext(os.path.basename(a_.Get().path))[0]
    if any(b_ in stem.lower() for b_ in BARK_KEYS): continue
    rp = a_.Get().resolvedPath or os.path.join(TREEDIR, "materials", stem + ".mdl")
    if rp not in _omnipbr: _omnipbr[rp] = os.path.exists(rp) and "OmniPBR(" in open(rp, errors="ignore").read()
    if not _omnipbr[rp]: continue                                      # only OmniPBR-based leaf materials have diffuse_tint
    UsdShade.Shader(pr_).CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*trees_nc.TINTS[k_])); n_tint += 1
log("tree prototypes", len(PKEYS), "species", len(SPECIES), "leaf tints", TREE_TINTS, "tinted leaf shaders", n_tint,
    "non-OmniPBR leaf mdl", sorted(os.path.basename(k) for k, v in _omnipbr.items() if not v))
TREE_ON = TREE_USE if CULL == "none" else []
INST_NV = instancer("/Root/Park/Trees", TREE_ON, protos, NV_IDX, NV_SC)
def set_trees(cams_):
    """all trees (TREE_CULL=none) or the frustum-culled subset for this rig."""
    global TREE_ON
    if CULL == "none":
        if len(TREE_ON) != len(TREE_USE): TREE_ON = TREE_USE; refill(INST_NV, TREE_ON, NV_IDX, NV_SC)
    else: TREE_ON = [TREE_USE[j] for j in frustum_trees(cams_)]; refill(INST_NV, TREE_ON, NV_IDX, NV_SC)
    log("trees rendered", len(TREE_ON), "of", len(TREE_USE), "cull", CULL)
# meadow grass + wildflowers (frustum bands up to the tree line, wind sway), forest-floor undergrowth and edge shrubs: see tools/grass.py
VEG = None
if os.environ.get("GRASS", "1") == "1":
    import grass as GR
    VEG = GR.Vegetation(stage, ROOT, PARK, edge_x, FIELD_END, TREES_XYH, under_crown=lambda X, Y: top_at(np.stack([X, Y], -1)) > 0)
dome = UsdLux.DomeLight.Define(stage, "/Root/Sky"); dome.CreateTextureFileAttr(sky_tex(SKIES["clear"][0])[0]); dome.CreateTextureFormatAttr("latlong"); dome.CreateIntensityAttr(900.0)
dome_rot = UsdGeom.Xformable(dome).AddRotateZOp()
sun = UsdLux.DistantLight.Define(stage, "/Root/Sun"); sun.CreateAngleAttr(0.53); sun.CreateIntensityAttr(3000.0)
sun.CreateEnableColorTemperatureAttr(True); sun_ct = sun.CreateColorTemperatureAttr(6000.0); sun_or = UsdGeom.Xformable(sun).AddOrientOp()
# forest fill for path tracing: two shadowless distant lights (straight down, and along cam0's view axis), intensity 0 except in forest
# sequences under path tracing (set_exposure). The RTX real-time renderer keeps its ambient fill instead.
FILL = []
for _nm in ("FillTop", "FillCam"):
    _fl = UsdLux.DistantLight.Define(stage, f"/Root/{_nm}"); _fl.CreateAngleAttr(20.0); _fl.CreateIntensityAttr(0.0)
    _fl.CreateEnableColorTemperatureAttr(True); _fl.CreateColorTemperatureAttr(7000.0)
    UsdLux.ShadowAPI.Apply(_fl.GetPrim()).CreateShadowEnableAttr(False)
    FILL.append((_fl, UsdGeom.Xformable(_fl).AddOrientOp()))
def set_sun(el, az, inten, ct):
    s = dir_from(el, az); q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*s)).GetQuat()
    sun_or.Set(Gf.Quatf(float(q.GetReal()), *[float(x) for x in q.GetImaginary()])); sun.GetIntensityAttr().Set(float(inten)); sun_ct.Set(float(ct))
settle(app, 60)
import carb
_CS = carb.settings.get_settings()
_D0 = dict(amb=_CS.get("/rtx/sceneDb/ambientLightIntensity"), gi=_CS.get("/rtx/indirectDiffuse/enabled"))
print("rtx defaults", _D0, flush=True)
PT = os.environ["RENDERER"] == "PathTracing"
def set_render_quality():
    """QUALITY=max: path tracing (sun + sky light, multi-bounce GI, soft shadows), PT_SPP samples per subframe x RT subframes per
    frame, PT_BOUNCES bounces, denoiser on. QUALITY=preview: the RTX real-time renderer (RayTracedLighting).
    The path-tracing carb keys are the documented Kit RTX settings; check them on a new Isaac release (see VECTOR.md)."""
    if not PT: return dict(renderer="RayTracedLighting", rt_subframes=RT)
    spp, bounces = int(os.environ["PT_SPP"]), int(os.environ["PT_BOUNCES"])
    _CS.set_string("/rtx/rendermode", "PathTracing"); _CS.set_int("/rtx/pathtracing/spp", spp); _CS.set_int("/rtx/pathtracing/totalSpp", spp * RT)
    _CS.set_int("/rtx/pathtracing/maxBounces", bounces); _CS.set_int("/rtx/pathtracing/maxSpecularAndTransmissionBounces", bounces)
    _CS.set_bool("/rtx/pathtracing/optixDenoiser/enabled", os.environ.get("PT_DENOISE", "1") == "1")
    return dict(renderer="PathTracing", spp_per_subframe=spp, rt_subframes=RT, samples_per_pixel=spp * RT, max_bounces=bounces, denoiser=os.environ.get("PT_DENOISE", "1") == "1")
RENDER_INFO = dict(quality=QUALITY, **set_render_quality()); print("render", RENDER_INFO, flush=True)
EXPOSURE = os.environ.get("EXPOSURE", "metered"); assert EXPOSURE in ("metered", "fixed"), EXPOSURE
E_REF = float(os.environ.get("E_REF", "1750"))     # metered: ground irradiance (sun + sky) that ISO 100 (field) / FOREST_ISO (forest) is set for
METER_GAMMA = float(os.environ.get("METER_GAMMA", "0.75"))   # 1 = full compensation; < 1 keeps dusk / overcast a little darker than noon
def ground_irradiance(L, sky_e):
    """horizontal irradiance in the open: DistantLight sun (intensity x sin elevation) + dome (intensity x irradiance per unit, see sky_tex)."""
    return float(L["inten"]) * max(math.sin(math.radians(float(L["el"]))), 0.0) + float(L["dome"]) * float(sky_e)
def set_exposure(forest, sky_open=0.0, e_ground=None, fwd=None):
    """film ISO (one setting for all cameras of a sequence) and extra light under the canopy for forest sequences (all cameras in the forest).
    EXPOSURE=metered (default): ISO x (E_REF / ground irradiance) ^ METER_GAMMA, so dusk and overcast are not underexposed and clear noon is
    not blown out (field ISO 50-1600; forest FOREST_ISO x the same factor but never below FOREST_ISO, up to 12800).
    EXPOSURE=fixed: ISO 100 (field) / FOREST_ISO (forest) as before.
    Real-time renderer: under the canopy it is far darker than reality (opaque leaf cards, little multi-bounce light), so forest sequences get
    indirect diffuse GI and an ambient fill (FOREST_GI / FOREST_AMBIENT). Path tracing ignores both settings, so forest sequences there get
    FOREST_FILL x ground irradiance from two shadowless distant lights (60 % from above, 40 % along cam0's view axis) instead.
    The values used go into meta lighting.exposure."""
    eg = float(e_ground or E_REF); k = (E_REF / max(eg, 1.0)) ** METER_GAMMA if EXPOSURE == "metered" else 1.0
    if forest:
        iso = float(os.environ.get("FOREST_ISO", "800")) * max(k, 1.0)
        if sky_open > 0.2: iso = max(150.0, iso * (1.0 - 0.8 * min(1.0, (sky_open - 0.2) / 0.5)))   # looking up out of a clearing: mostly sky
        iso = float(np.clip(iso, 100.0, 12800.0))
    else: iso = float(np.clip(100.0 * k, 50.0, 1600.0))
    amb = float(os.environ.get("FOREST_AMBIENT", "0.0" if PT else "0.5")) if forest else float(_D0["amb"] or 0.0)   # path tracing: FOREST_FILL lights
    gi = (os.environ.get("FOREST_GI", "1") == "1") if forest else bool(_D0["gi"])
    fill = float(os.environ.get("FOREST_FILL", "0.05" if PT else "0.0")) if forest else 0.0; w = fill * eg
    FILL[0][0].GetIntensityAttr().Set(0.6 * w); FILL[0][1].Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))          # light travels -z: straight down
    if fwd is not None:
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*[-float(x) for x in fwd])).GetQuat(); FILL[1][1].Set(Gf.Quatf(float(q.GetReal()), *[float(x) for x in q.GetImaginary()]))
    FILL[1][0].GetIntensityAttr().Set(0.4 * w if fwd is not None else 0.0)
    _CS.set_bool("/rtx/post/histogram/enabled", False); _CS.set_float("/rtx/post/tonemap/filmIso", iso)
    _CS.set_float("/rtx/sceneDb/ambientLightIntensity", amb); _CS.set_bool("/rtx/indirectDiffuse/enabled", bool(gi))
    return dict(mode=EXPOSURE, film_iso=round(iso, 1), ground_irradiance=round(eg, 1), ambient_fill=amb, indirect_diffuse=bool(gi),
                fill_fraction=fill, fill_intensity=round(w, 1), sky_open=round(float(sky_open), 3))
set_exposure(False)
DXPOOL = DX.build_pool(stage)
MIX = parse_mix("isaac"); CMODE, CSTR, CWEAR = appearance_env()
pool = make_pool(stage, app, M, MIX, max(150, N_DRONES or 0), CMODE != "none")   # 150 prims by default; grows with N_DRONES
TYPES = np.array(pool.types); by_type = {k: np.nonzero(TYPES == k)[0] for k in MIX}
cams, cam_ops, rps, ANN = [], [], [], []
for i in range(NCAM):
    c = UsdGeom.Camera.Define(stage, f"/Root/Cams/cam{i}"); c.CreateFocalLengthAttr(20.0); c.CreateHorizontalApertureAttr(20.955); c.CreateVerticalApertureAttr(20.955 * H / W)
    c.CreateClippingRangeAttr(Gf.Vec2f(0.1, 30000.0)); cam_ops.append(UsdGeom.Xformable(c).AddTransformOp()); cams.append(c)
    rp = rep.create.render_product(str(c.GetPath()), (W, H)); rps.append(rp); A = {}
    for nm, ip in [("rgb", None), ("distance_to_image_plane", None), ("instance_id_segmentation_fast", {"colorize": False}), ("camera_params", None)]:
        if (NO_SEG and nm.startswith("instance")) or (PASS == "masks" and nm == "rgb"): continue
        a = rep.AnnotatorRegistry.get_annotator(nm, init_params=ip) if ip else rep.AnnotatorRegistry.get_annotator(nm); a.attach(rp); A[nm] = a
    ANN.append(A)
for _ in range(30): app.update()
rep.orchestrator.step(rt_subframes=4)
log("ready vram", peak["cur"], "trees", len(TREE_ON), "of", len(TREE_USE), "undergrowth", VEG.n_under if VEG else 0, "pass", PASS, "segmentation", not NO_SEG)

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
    _ss = os.path.join(HERE, os.environ.get("SHOW_SCRIPT", "showcase_stills.py")); exec(compile(open(_ss).read(), _ss, "exec"))
    rep.orchestrator.wait_until_complete(); app.close(); sys.exit(0)
for s in todo:
    sp = SPECS[s]; t0 = time.time(); rng = np.random.default_rng(sp["seed"]); FR = sp.get("frames", FR0)   # horizon_split: FRAMES_SPLIT
    if SKY_OVERRIDE or OVERLAY_OVERRIDE or DISTRACTORS:
        sp = CAT.apply_overrides(sp, weather=f"{SKY_OVERRIDE},{OVERLAY_OVERRIDE}".strip(","), overlay=OVERLAY_OVERRIDE, distractors=DISTRACTORS)
    N = n_drones(sp, rng)
    rig = design_rig(sp, rng); Pos, grp, events = design_motion(sp, rig, N, rng); Vel, yaw, pitch = orientations(Pos); rig["cams"] = rig["cams"][:NCAM]
    tsel = rng.choice(list(MIX), size=N, p=list(MIX.values()))
    from common import fit_types
    tsel = fit_types(tsel, by_type); used = {k: 0 for k in by_type}; idx = []
    for k in tsel: idx.append(int(by_type[k][used[k]])); used[k] += 1
    spans = rng.uniform(0.3, 1.0, N); aps = [sample_appearance(rng, CMODE, CSTR, CWEAR) for _ in range(N)]
    pool2k = {p: k for k, p in enumerate(idx)}
    # lighting / sky / weather
    L = light_params(sp["sky"], rng); L["az"] = float(rng.uniform(0, 360)); sky = SKIES[sp["sky"]][int(rng.integers(len(SKIES[sp["sky"]])))]
    L["dome_rot"] = float(rng.uniform(0, 360)); WP = WX.sample(sp["overlay"], sp["sky"], rng)
    set_sun(L["el"], L["az"], L["inten"], L["ct"]); SKY_TEX, SKY_E, SKY_LOC = sky_tex(sky); dome.GetTextureFileAttr().Set(SKY_TEX); dome.GetIntensityAttr().Set(float(L["dome"])); dome_rot.Set(L["dome_rot"])
    pool.set_appearance(idx, aps)
    set_trees(rig["cams"]); FOREST_EXP = all(float(c["eye"][0]) > edge_x(float(c["eye"][1])) for c in rig["cams"]); EXPO = set_exposure(FOREST_EXP, rig.get("placement", {}).get("sky_open_frac_cam0", 0.0) if (sp["view"] == "canopy" and rig.get("edge_mode") != "through_trees") else 0.0,
                         e_ground=ground_irradiance(L, SKY_E), fwd=unit(np.asarray(rig["cams"][0]["tgt"], float) - np.asarray(rig["cams"][0]["eye"], float)))
    if VEG is not None: VEG.place([dict(c, aim=rig["Tdr"]) for c in rig["cams"]], W, H, seed=sp["seed"], drones=Pos); log("grass clumps", VEG.n, VEG.counts)
    for i, c in enumerate(rig["cams"]):
        cams[i].GetFocalLengthAttr().Set(float(c["focal_mm"])); cam_ops[i].Set(look_at_matrix(c["eye"], c["tgt"], M))
    # distractors: plan with the reference camera geometry (pinhole from the rig, same as what the annotator reports)
    c0 = rig["cams"][0]
    fx0 = W / 2 / math.tan(math.radians(c0["hfov"]) / 2); K0 = np.array([[fx0, 0, W / 2 - 0.5], [0, fx0, H / 2 - 0.5], [0, 0, 1.0]])
    fwd0 = unit(np.asarray(c0["tgt"]) - np.asarray(c0["eye"])); rt0, up0, _ = basis(fwd0); R0 = np.stack([rt0, -up0, fwd0])     # OpenCV world->cam
    tmax_ground = float(c0["eye"][2] / max(1e-3, -fwd0[2])) if fwd0[2] < -0.05 else 1e4
    items = DX.plan(sp["distractor_level"], sp["view"], dict(K=K0, R=R0, C=np.asarray(c0["eye"], float)), W, H, FR, FPS, rng, TREES_XYH, tmax_ground, drones=Pos)
    cnt = {"bird": 0, "plane": 0, "helicopter": 0}; dmodels = []; dx2id = {}
    DX.release(DXPOOL)
    for it in items:
        cl = it["cls"]; Mdl = DX.take(DXPOOL, it); cnt[cl] += 1; it["id"] = DX.ID_BASE[cl] + cnt[cl]; dx2id[Mdl.path.split("/")[-1]] = it["id"]
        it["model_used"] = Mdl.model; dmodels.append(Mdl)
    DIDS = set(dx2id.values()); ND = len(items)
    sd = os.path.join(OUT, sp["seq_id"]); tmp = sd + ("_rgbpass" if PASS in ("rgb", "masks") else "_tmp")
    if PASS == "masks":
        prev = json.load(open(os.path.join(tmp, "rgb_done.json")))
        for i in range(NCAM):
            for d in ("masks", "masks_all", "gt"):
                if os.path.exists(os.path.join(tmp, f"cam{i}", d)): shutil.rmtree(os.path.join(tmp, f"cam{i}", d))
                os.makedirs(os.path.join(tmp, f"cam{i}", d))
    else:
        if os.path.exists(tmp): shutil.rmtree(tmp)
        for i in range(NCAM):
            for d in OUT_DIRS: os.makedirs(os.path.join(tmp, f"cam{i}", d))
    LBL = PASS != "rgb"
    fj = [open(os.path.join(tmp, f"cam{i}", "frames.jsonl"), "w") for i in range(NCAM)] if LBL else []; pj = open(os.path.join(tmp, "poses.jsonl"), "w") if LBL else None
    mot = [[] for _ in range(NCAM)]; motd = [[] for _ in range(NCAM)]; nvis = np.zeros((NCAM, FR), int); nvisd = np.zeros((NCAM, FR), int)
    nocc = np.zeros((NCAM, FR), int); ninimg = np.zeros((NCAM, FR), int); under = np.zeros((FR, N), bool)
    pool.set(idx, Pos[0], [quat_from_euler_deg(0, float(pitch[0, n]), float(yaw[0, n])) for n in range(N)], spans); DX.apply_frame(dmodels, items, 0)
    if VEG is not None: VEG.set_time(0.0)
    settle(app, 20)
    for _ in range(3): app.update(); rep.orchestrator.step(rt_subframes=8)
    AIR = np.asarray(prev["airlight_rgb"]) if PASS == "masks" else None
    for f in range(FR):
        quats = [quat_from_euler_deg(0.0, float(pitch[f, n]), float(yaw[f, n])) for n in range(N)]
        ts0 = time.time(); pool.set(idx, Pos[f], quats, spans); DX.apply_frame(dmodels, items, f)
        if VEG is not None: VEG.set_time(f / FPS)
        app.update(); rep.orchestrator.step(rt_subframes=(RT if f else 12) if PASS != "masks" else 1); ts1 = time.time()
        fo = f + 1; under[f] = Pos[f, :, 2] < top_at(Pos[f]) - 2.0      # drone below the crown top of a tree it is under (inside / below a canopy)
        if LBL:
            pj.write(json.dumps({"frame": fo, "time_s": round(f / FPS, 3), "drones": [{"id": n + 1, "group": int(grp[n]), "pos_m": [round(float(x), 4) for x in Pos[f, n]],
                     "vel_mps": [round(float(x), 3) for x in Vel[f, n]], "quat_wxyz": [round(float(x), 5) for x in quats[n]], "yaw_deg": round(float(yaw[f, n]), 2), "pitch_deg": round(float(pitch[f, n]), 2),
                     "under_canopy": bool(under[f, n])} for n in range(N)],
                     "distractors": [{"id": it["id"], "class": it["cls"], "pos_m": [round(float(x), 4) for x in it["pos"][f]], "quat_wxyz": [round(float(x), 5) for x in it["quat"][f]]} for it in items]}, separators=(",", ":")) + "\n")
        for i in range(NCAM):
            A = ANN[i]
            dep = np.asarray(A["distance_to_image_plane"].get_data(), np.float32)
            if PASS != "masks":
                img = np.asarray(A["rgb"].get_data())[..., :3].astype(np.uint8)
                if AIR is None: AIR = WX.airlight(img, dep, sp["sky"])
            cp = A["camera_params"].get_data(); camd = {"cameraViewTransform": np.asarray(cp["cameraViewTransform"], float).ravel().tolist(), "cameraProjection": np.asarray(cp["cameraProjection"], float).ravel().tolist()}
            cg = G.camera(camd, W, H); uv, z = G.project(cg, Pos[f])
            if PASS != "masks":
                imw = WX.apply(img, dep, cg["K"], WP, AIR, np.random.default_rng([sp["seed"], i, f]))
                Image.fromarray(imw).save(os.path.join(tmp, f"cam{i}", "rgb", f"{fo:06d}.jpg"), quality=95)
                Image.fromarray(img).save(os.path.join(tmp, f"cam{i}", "rgb_clean", f"{fo:06d}.jpg"), quality=95)
                np.savez_compressed(os.path.join(tmp, f"cam{i}", "depth", f"{fo:06d}.npz"), depth=dep)
            if not LBL: continue
            mask, mall = seg_maps(A["instance_id_segmentation_fast"].get_data(), pool2k, dx2id)
            bx = boxes(mask, set(range(1, N + 1))); fx = cg["K"][0, 0]; drones = []
            for k in range(N):
                ui, vi = int(round(uv[k, 0])), int(round(uv[k, 1])); inimg = bool(z[k] > 0 and 0 <= ui < W and 0 <= vi < H)
                cocc, oby = None, None
                if inimg:   # projected 3D centre covered by something nearer: another drone (id), a distractor (id >= 1001) or the scene (tree trunk / leaves / shrub / grass / ground: 0)
                    mv_ = int(mall[vi, ui]); cocc = bool(mv_ != k + 1 and dep[vi, ui] < z[k] - 0.5 * spans[k]); oby = mv_ if cocc else None
                    ninimg[i, f] += 1; nocc[i, f] += int(bool(cocc and oby == 0))
                tb, mp_ = bx.get(k + 1, (None, 0))
                drones.append({"id": k + 1, "group": int(grp[k]), "center_px": [round(float(uv[k, 0]), 2), round(float(uv[k, 1]), 2)], "depth_m": round(float(z[k]), 3), "in_image": inimg,
                               "span_px": round(float(fx * spans[k] / max(z[k], 1e-3)), 2), "mask_px": mp_, "bbox_tight": tb, "centre_occluded": cocc, "occluded_by": oby,
                               "occluded_by_scene": bool(cocc and oby == 0) if inimg else None, "under_canopy": bool(under[f, k])})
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
                   "n_in_image": int(ninimg[i, f]), "n_occluded_by_scene": int(nocc[i, f]),
                   "camera": dict(camd, K=np.round(cg["K"], 6).tolist(), R=np.round(cg["R"], 9).tolist(), t=np.round(cg["t"], 6).tolist(), center_m=np.round(cg["C"], 4).tolist()), "drones": drones, "distractors": dxl}
            fj[i].write(json.dumps(rec, separators=(",", ":")) + "\n")
            Image.fromarray(mask).save(os.path.join(tmp, f"cam{i}", "masks", f"{fo:06d}.png"), compress_level=6)
            Image.fromarray(mall).save(os.path.join(tmp, f"cam{i}", "masks_all", f"{fo:06d}.png"), compress_level=6)
        if f % 10 == 0 or f < 3: log(sp["seq_id"], PASS, "frame", fo, "step s", round(ts1 - ts0, 2), "io s", round(time.time() - ts1, 2), "drones visible per cam", nvis[:, f].tolist(), "occluded by scene", nocc[:, f].tolist(), "distractors", nvisd[:, f].tolist(), "vram", peak["cur"])
    if not LBL:     # rgb pass done: the masks pass picks this sequence up
        json.dump(dict(seq_id=sp["seq_id"], airlight_rgb=np.round(AIR, 3).tolist(), render_seconds=round(time.time() - t0, 1), trees=len(TREE_ON), grass_clumps=VEG.n if VEG else 0,
                       vegetation_counts=VEG.counts if VEG else {}, vram_peak_mb=peak["mb"]), open(os.path.join(tmp, "rgb_done.json"), "w"), indent=1)
        log("RGB PASS DONE", sp["seq_id"], "sec", round(time.time() - t0, 1), "vram peak", peak["mb"]); continue
    for x in fj: x.close()
    pj.close()
    for i in range(NCAM):
        open(os.path.join(tmp, f"cam{i}", "gt", "gt.txt"), "w").write("\n".join(mot[i]) + ("\n" if mot[i] else ""))
        open(os.path.join(tmp, f"cam{i}", "gt", "gt_distractors.txt"), "w").write("\n".join(motd[i]) + ("\n" if motd[i] else ""))
        open(os.path.join(tmp, f"cam{i}", "seqinfo.ini"), "w").write(f"[Sequence]\nname={sp['seq_id']}_cam{i}\nimDir=rgb\nframeRate={int(FPS)}\nseqLength={FR}\nimWidth={W}\nimHeight={H}\nimExt=.jpg\n")
    wx = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in WP.items()}
    e0 = np.asarray(rig["cams"][0]["eye"], float); ex0 = edge_x(float(e0[1]))
    meta = dict(sp, frames=FR, fps=FPS, width=W, height=H, n_drones=N, n_distractors=ND, n_cameras=NCAM,
                cameras=[{"cam": f"cam{i}", "role": c["role"], "eye_m": np.round(c["eye"], 3).tolist(), "look_at_m": np.round(c["tgt"], 3).tolist(), "hfov_deg": round(c["hfov"], 3), "focal_mm": round(c["focal_mm"], 4),
                          "tripod_height_m": round(float(c["eye"][2]), 3), "in_forest": bool(float(c["eye"][0]) > edge_x(float(c["eye"][1]))),
                          "foliage_clear_m": round(min(foliage_dist(c["eye"]), 99.0), 2),
                          **{k: round(float(c[k]), 3) for k in ("yaw_deg", "pitch_deg", "baseline_m", "orbit_deg") if k in c}} for i, c in enumerate(rig["cams"])],
                camera_placement=rig.get("placement", {}), drone_volume_center_m=np.round(rig["Tdr"], 3).tolist(), drone_volume_radius_m=round(rig["R"], 2), ground_plane_z_m=0.0, textured_ground_half_size_m=GROUND_HALF,
                drones=[{"id": k + 1, "group": int(grp[k]), "model": str(tsel[k]), "model_file": ASSETS[str(tsel[k])][0].split("/")[-1], "license": ASSETS[str(tsel[k])][1], "span_m": round(float(spans[k]), 3), "appearance": short_ap(aps[k])} for k in range(N)],
                distractors=[{"id": it["id"], "class": it["cls"], "class_id": DX.CLASS_ID[it["cls"]], "type": it["type"], "span_m": it["span_m"], **({"flock": it["flock"], "flock_size": it["flock_size"], "flap_hz": it["flap_hz"], "glides": it["glide"], "behaviour": it["behaviour"],
                                   "model": it["model_used"], "model_license": DX.BIRD_LICENSE.get(it["model_used"], "generated")} if it["cls"] == "bird" else {}),
                              **{k: it[k] for k in ("altitude_agl_m", "slant_range_m", "speed_mps", "min_drone_sep_m") if k in it},
                              "colors_rgb": [list(c) for c in it["colors"]]} for it in items],
                id_scheme={"drone": "1..N (masks, masks_all, gt.txt)", "bird": "1001+", "plane": "2001+", "helicopter": "3001+", "class_id": DX.CLASS_ID, "note": "distractors appear only in masks_all, gt_distractors.txt and the 'distractors' lists"},
                events=events, lighting=dict(sky=sp["sky"], hdri=sky.split("/")[-1], sun_elevation_deg=round(float(L["el"]), 2), sun_azimuth_deg=round(L["az"], 2), sun_intensity=round(float(L["inten"]), 1),
                                              sun_color_temp_k=round(float(L["ct"]), 0), dome_intensity=round(float(L["dome"]), 1), dome_rotation_deg=round(L["dome_rot"], 2),
                                              sky_sun_removed=bool(SKY_LOC), sky_irradiance_per_unit=round(float(SKY_E), 3),
                                              exposure=dict(EXPO, forest_cameras=bool(FOREST_EXP))),
                weather=dict(wx, airlight_rgb=np.round(AIR, 1).tolist(), applied_to="rgb only (rgb_clean = same render without overlay); depth, masks and labels are unchanged"),
                scene=dict(name="forest_field_v4", ground=(f"PBR blend of 6 CC0 Poly Haven scans ({GROUND_RES}; tools/ground_mdl.py), z = 0 plane, +-450 m" if GROUND_MAT == "pbr" else "park_ground.jpg (z = 0 plane, +-450 m)"), layout="assets/park/park_layout.json",
                           trees=len(TREE_USE), trees_rendered=len(TREE_ON), tree_models=f"NVIDIA vegetation models for every tree ({len(SPECIES)} species x {TREE_TINTS} leaf tints, per-tree height / crown width / lean; PointInstancer; tools/trees_nc.py)", tree_cull=CULL,
                           grass_clumps=VEG.n if VEG else 0, vegetation_counts=VEG.counts if VEG else {}, undergrowth=VEG.n_under if VEG else 0,
                           grass="unmown meadow: NVIDIA + Poly Haven grasses, wildflowers, noise clumping, bare patches, per-frame wind sway (not labelled)",
                           forest_floor="leaf litter / moss texture + ferns, moss, litter, branches, shrubs, saplings, logs, stumps, rocks; clearance cone towards the drones",
                           edge_mode=rig["edge_mode"], drift_mps=np.round(rig["drift"], 3).tolist(), forest_edge_x_at_cam0_y=round(ex0, 2), cam0_distance_to_forest_edge_m=round(ex0 - float(e0[0]), 2)),
                occlusion=dict(note="per drone and frame: centre_occluded / occluded_by (0 = scene: trunk, leaves, shrub, grass, ground) / occluded_by_scene / under_canopy; per frame: n_in_image, n_occluded_by_scene",
                               drone_frames_under_canopy=int(under.sum()), fraction_under_canopy=round(float(under.mean()), 4) if under.size else 0.0,
                               per_camera={f"cam{i}": dict(drone_frames_in_image=int(ninimg[i].sum()), occluded_by_scene=int(nocc[i].sum()),
                                                           fraction_occluded_by_scene=round(float(nocc[i].sum() / max(1, ninimg[i].sum())), 4)) for i in range(NCAM)}),
                visible_per_camera={f"cam{i}": dict(min=int(nvis[i].min()), median=float(np.median(nvis[i])), max=int(nvis[i].max())) for i in range(NCAM)},
                distractors_visible_per_camera={f"cam{i}": dict(min=int(nvisd[i].min()), median=float(np.median(nvisd[i])), max=int(nvisd[i].max())) for i in range(NCAM)},
                render_seconds=round(time.time() - t0 + (prev["render_seconds"] if PASS == "masks" else 0.0), 1), render_passes=("rgb + masks (separate)" if PASS == "masks" else "single"),
                rt_subframes=RT, render=RENDER_INFO, pinhole="USD camera, no distortion", seed=sp["seed"])
    json.dump(meta, open(os.path.join(tmp, "meta_pending.json"), "w"), indent=1)
    if PASS == "masks": os.remove(os.path.join(tmp, "rgb_done.json"))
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
