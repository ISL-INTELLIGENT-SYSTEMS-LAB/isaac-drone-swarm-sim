"""Counting v2 generator (resumable, sequence-capable): Isaac Squad Desert stage + desert ground cover + a sparse distant tree line,
drones (MODEL_MIX, default 'isaac' = cf2x / quad / arl, scaled from real mesh geometry via common.mesh_bounds) at close / mid / far
range bands, and distractors (birds incl. flocks, helicopters; data_collection_v2/tools/distractors.py models and wing-beat poses).
ONE static ground-tripod camera per sequence (~1.3 m AGL, looking up / out over the scene, horizon in frame), 1280x720.

env:
  OUT        output folder (required for anything but the default)          START, END   sequence index range [START, END)
  FRAMES     frames per sequence (1 = stills)                                FPS          frame rate of a sequence (default 10)
  SEED       base seed                                                       MODEL_MIX    isaac | balanced | 'cf2x:1,quad:1,arl:1'
  NMAX       max drones per sequence (pool size follows)                      RT           rt_subframes per rendered frame
  BANDS      comma list cycled over sequence index (default close,mid,far)    PREVIEW=1    preview presets for sequences 0..2 + GT overlay images
  DRONE_SCENE_ROOT  folder with datasets/stages/heightmap.npz (the drone-scene-sim folder)
Output per sequence  <OUT>/seqs/<seq>/images/<f>.jpg, masks/<f>.png (uint16: drone k -> k+1, bird 1001+, helicopter 3001+),
                     ann/<f>.json (all objects, per frame; ignore=True when the object is < 4 px, GT v2 rule), meta.json (written last = done).
PREVIEW=1 also writes <OUT>/previews/<seq>_<band>_rgb.jpg, <seq>_<band>_gt.jpg (RGB | GT overlay side by side) and preview_summary.json."""
import os, sys, json, time, math, glob, re
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(HERE)); V2 = os.path.join(REPO, "data_collection_v2"); sys.path.insert(0, os.path.join(V2, "tools"))
from isaacsim import SimulationApp
W, H = 1280, 720
app = SimulationApp({"headless": True, "width": W, "height": H})
from common import *
import common as common_mod
import omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Gf, Sdf, Vt
from PIL import Image, ImageDraw, ImageFont
import distractors as DX
import grass as GR

OUT = os.environ.get("OUT", os.path.join(DS, "counting_v2_preview"))
START, END = int(os.environ.get("START", "0")), int(os.environ.get("END", "3"))
FRAMES = int(os.environ.get("FRAMES", "1")); FPS = float(os.environ.get("FPS", "10")); RT = int(os.environ.get("RT", "8"))
SEED = int(os.environ.get("SEED", "20261206")); NMAX = int(os.environ.get("NMAX", "150")); PREVIEW = os.environ.get("PREVIEW", "0") == "1"
BAND_CYCLE = [b.strip() for b in os.environ.get("BANDS", "close,mid,far").split(",")]
BANDS = {"close": (10.0, 40.0), "mid": (40.0, 150.0), "far": (150.0, 500.0)}
MIN_AGL = {"close": 4.0, "mid": 8.0, "far": 18.0}
N_RANGE = {"close": (3, 30), "mid": (5, 120), "far": (10, 150)}
TRIPOD_H = (1.2, 1.4); CLEAR_R = 5.0; IGNORE_PX = 4.0
MIX = parse_mix(os.environ.get("MODEL_MIX", "isaac"))
# skies: the ground camera sees the dome above the horizon, so only HDRIs with a clean, open horizon (desert / mountains / pure sky):
# NVIDIA qwantani (mountains) + Poly Haven CC0 desert HDRIs fetched by data_collection_v2/tools/fetch_desert_models.py (assets/skies)
SKY_DIR = os.path.join(V2, "assets", "skies")
SKIES = [SKIES[1]] + [os.path.join(SKY_DIR, f).replace("\\", "/") for f in ("goegap_4k.hdr", "nowhere_road_4k.hdr", "aarfontein_dirt_road_4k.hdr", "kloofendal_48d_partly_cloudy_puresky_4k.hdr") if os.path.exists(os.path.join(SKY_DIR, f))]
HM_PATH = os.path.join(DS, "stages", "heightmap.npz")          # read-only, from the counting v1 setup
common_mod.DS = os.path.join(OUT, "cache")                               # lite-asset cache (ARL decimation) goes to our own folder
for d in ("seqs", "logs", "stages", "previews", "cache"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
todo = [s for s in range(START, END) if not os.path.exists(os.path.join(OUT, "seqs", f"{s:05d}", "meta.json"))]
log("counting v2 seqs", START, END, "todo", len(todo), "frames", FRAMES, "fps", FPS, "preview", PREVIEW, "mix", MIX)
if not todo: app.close(); sys.exit(0)

stage = open_layer(app, os.path.join(OUT, "stages", f"cv2_{os.getpid()}.usda"), [DESERT])
mpu = UsdGeom.GetStageMetersPerUnit(stage); M = 1.0 / mpu
hm = HeightMap(HM_PATH)
def valid_at(x, y):
    i = ((np.asarray(y) - hm.y0) / hm.res).astype(int); j = ((np.asarray(x) - hm.x0) / hm.res).astype(int)
    ok = (i >= 0) & (i < hm.valid.shape[0]) & (j >= 0) & (j < hm.valid.shape[1])
    out = np.zeros(np.shape(ok), bool); out[ok] = hm.valid[i[ok], j[ok]]; return out
dome = UsdLux.DomeLight.Define(stage, "/Root/DS_Sky"); dome.CreateTextureFileAttr(SKIES[0]); dome.CreateTextureFormatAttr("latlong"); dome.CreateIntensityAttr(800.0)
dome_rot = UsdGeom.Xformable(dome).AddRotateZOp()
sun = [p for p in stage.Traverse() if p.IsA(UsdLux.DistantLight)][0]
sun_xf = UsdGeom.Xformable(sun); sun_int = sun.GetAttribute("intensity"); INT0 = sun_int.Get()
sun_ct = sun.GetAttribute("colorTemperature"); sun.GetAttribute("enableColorTemperature").Set(True)
sun_orient = sun.GetAttribute("xformOp:orient"); parentW = sun_xf.ComputeParentToWorldTransform(Usd.TimeCode.Default())
def set_sun(el, az, inten, ct):
    s = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))])
    Wm = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*s))); L = Wm * parentW.GetInverse(); q = L.ExtractRotationQuat().GetNormalized()
    sun_orient.Set(Gf.Quatd(q) if "quatd" in str(sun_orient.GetTypeName()) else Gf.Quatf(q)); sun_int.Set(float(INT0 * inten)); sun_ct.Set(float(ct))

# ---------------- drones (fixed scaler: Pool probes real geometry with common.mesh_bounds) ----------------
pool = make_pool(stage, app, M, MIX, NMAX, paint=False)
TYPES = np.array(pool.types); by_type = {k: np.nonzero(TYPES == k)[0] for k in set(pool.types)}
def old_bounds(prim, max_ext=None):
    """counting_v1's (pre-fix) size probe: BBoxCache world bound per gprim, i.e. the authored (possibly stale) 'extent' values."""
    c = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); lo = np.array([1e18] * 3); hi = -lo
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim): continue
        r = c.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty(): continue
        a_, b_ = np.array(r.GetMin()), np.array(r.GetMax())
        if max_ext and (b_ - a_).max() > max_ext: continue
        lo = np.minimum(lo, a_); hi = np.maximum(hi, b_)
    return lo, hi
def size_check():
    """per model: stale USD extent span vs measured mesh span (scale 1), scale applied for 0.3 / 0.65 / 1.0 m, measured world span after scaling."""
    rows = []; park = np.array(hm.center.tolist() + [float(np.median(hm.ground[hm.valid])) + 50.0])
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)
    for k in sorted(by_type):
        i = int(by_type[k][0]); prim = stage.GetPrimAtPath(pool.paths[i])
        pool.set([i], [park], [np.array([1.0, 0, 0, 0])], [pool.info[k]["span"] * mpu])  # scale 1
        app.update(); bc.Clear()
        amp = UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(ASSETS[k][0], Usd.Stage.LoadNone))
        lo_, hi_ = old_bounds(prim, max_ext=3.0 / amp); stale = float(max(hi_[0] - lo_[0], hi_[1] - lo_[1]))   # stage units, scale 1 (= what counting_v1's scaler measured)
        raw = pool.info[k]["span"] * amp; stale = stale * amp   # asset metres
        for span in (0.3, 0.65, 1.0):
            pool.set([i], [park], [np.array([1.0, 0, 0, 0])], [span]); app.update()
            lo, hi = mesh_bounds(prim); world = float(max(hi[0] - lo[0], hi[1] - lo[1])) * mpu
            rows.append(dict(model=k, raw_mesh_span_m=round(raw, 4), stale_extent_span_m=round(stale, 4), stale_over_mesh=round(stale / raw, 2),
                             target_span_m=span, scale_applied=round(float(pool.scale_for(i, span)), 3), world_span_m=round(world, 3),
                             old_scaler_world_span_m=round(span * raw / stale, 3)))
        pool.set([], [], [], [])
    log("SIZE CHECK model | raw mesh span m | stale extent span m | target m | scale | measured world span m | old (stale) scaler would give m")
    for r_ in rows: log(f"SIZE CHECK {r_['model']:5s} | {r_['raw_mesh_span_m']:.3f} | {r_['stale_extent_span_m']:.3f} | {r_['target_span_m']:.2f} | {r_['scale_applied']:.3f} | {r_['world_span_m']:.3f} | {r_['old_scaler_world_span_m']:.3f}")
    json.dump(rows, open(os.path.join(OUT, "size_check.json"), "w"), indent=1); return rows
SIZE_ROWS = size_check()

# ---------------- distractors (birds incl. flocks, helicopters) ----------------
DX.BIRD_POOL.update({"small_pipit": int(os.environ.get("POOL_PIPIT", "25")), "small_nightingale": int(os.environ.get("POOL_NIGHTINGALE", "25")),
                     "small_ouzel": int(os.environ.get("POOL_OUZEL", "25")), "crow": int(os.environ.get("POOL_CROW", "30")), "hawk": 3})
DX.POOL.update({"plane": 0, "helicopter": 2})
dxroot = UsdGeom.Xform.Define(stage, "/Root/DX"); UsdGeom.Xformable(dxroot).AddScaleOp().Set(Gf.Vec3f(M, M, M))   # distractor models work in metres
DXPOOL = DX.build_pool(stage); settle(app, 20)
log("distractor pool", {k: len(v) for k, v in DXPOOL.items()})

# ---------------- ground cover ----------------
PH = os.path.join(V2, "assets", "ph_models"); NV_G = os.path.join(V2, "assets", "grass"); NV_T = os.path.join(V2, "assets", "trees")
# key: (source file, variant filter or None, max variants, max count at density 1, (r0, r1) m from camera, scale range, licence)
GC = {
    "grass_medium_01_dry": ("ph", "grass_medium_01", "large", 3, 260, (5, 35), (1.2, 2.6), "CC0 Poly Haven"),
    "grass_medium_02_dry": ("ph", "grass_medium_02", None, 3, 260, (5, 35), (1.2, 2.6), "CC0 Poly Haven"),
    "shrub_03": ("ph", "shrub_03", None, 3, 30, (5, 40), (1.0, 2.0), "CC0 Poly Haven"),
    "wild_rooibos_bush": ("ph", "wild_rooibos_bush", None, 4, 45, (5, 110), (0.9, 2.0), "CC0 Poly Haven (namaqualand)"),
    "dry_branches_medium_01": ("ph", "dry_branches_medium_01", None, 3, 14, (5, 45), (0.8, 1.8), "CC0 Poly Haven"),
    "dead_tree_trunk": ("ph", "dead_tree_trunk", None, 1, 5, (6, 70), (0.8, 1.6), "CC0 Poly Haven"),
    "tree_stump_01": ("ph", "tree_stump_01", None, 1, 5, (6, 70), (0.6, 1.2), "CC0 Poly Haven"),
    "shrub_02": ("ph", "shrub_02", None, 2, 14, (8, 130), (0.5, 0.9), "CC0 Poly Haven"),
    "pine_sapling_small": ("ph", "pine_sapling_small", None, 2, 5, (8, 90), (0.8, 1.5), "CC0 Poly Haven"),
    "fir_sapling": ("ph", "fir_sapling", None, 2, 4, (8, 90), (0.8, 1.5), "CC0 Poly Haven"),
    "searsia_burchellii": ("ph", "searsia_burchellii", None, 3, 14, (14, 260), (0.6, 1.2), "CC0 Poly Haven (namaqualand)"),
    "quiver_tree_01": ("ph", "quiver_tree_01", None, 1, 7, (14, 320), (1.0, 2.4), "CC0 Poly Haven (namaqualand)"),
    "quiver_tree_02": ("ph", "quiver_tree_02", None, 1, 7, (12, 320), (1.4, 3.2), "CC0 Poly Haven (namaqualand)"),
    "namaqualand_boulder_02": ("ph", "namaqualand_boulder_02", None, 1, 8, (8, 180), (0.5, 1.6), "CC0 Poly Haven (namaqualand)"),
    "rock_small_01": ("nv", os.path.join(NV_G, "rock_small_01.usda"), None, 1, 30, (5, 150), (1.5, 6.0), "NVIDIA asset"),
    "rock_small_04": ("nv", os.path.join(NV_G, "rock_small_04.usda"), None, 1, 30, (5, 150), (1.5, 6.0), "NVIDIA asset"),
    "rock_small_07": ("nv", os.path.join(NV_G, "rock_small_07.usda"), None, 1, 30, (5, 150), (2.0, 8.0), "NVIDIA asset"),
}
TREELINE = {"Douglas_Fir": (5.0, 10.0), "Red_Ash": (6.0, 11.0), "Scarlet_Oak": (6.0, 11.0), "Yellow_Pine": (7.0, 12.0)}   # target heights m
class GroundCover:
    def __init__(self):
        self.inst = UsdGeom.PointInstancer.Define(stage, "/Root/GC"); base = "/Root/GC/Prototypes"
        rb = object.__new__(GR.Vegetation); rb.stage, rb.pdir, rb._looks, rb._srcst = stage, PH, {}, {}   # reuse grass.py's Poly Haven -> OmniPBR rebind
        self.protos = []; self.by_key = {}; self.missing = []
        def src_kids(f):
            st = Usd.Stage.Open(f); dp = st.GetDefaultPrim() or st.GetPseudoRoot().GetChildren()[0]; bc = UsdGeom.BBoxCache(0, ["default", "render"]); kids = {}
            for c in dp.GetChildren():
                r = bc.ComputeWorldBound(c).ComputeAlignedRange()
                if not r.IsEmpty(): kids[c.GetName()] = (np.array(r.GetMin()), np.array(r.GetMax()))
            r = bc.ComputeWorldBound(dp).ComputeAlignedRange(); return kids, (np.array(r.GetMin()), np.array(r.GetMax())), UsdGeom.GetStageMetersPerUnit(st)
        def add_proto(key, f, lo, hi, amp, keep=None, kids=(), rebind=None):
            name = re.sub(r"[^A-Za-z0-9_]", "_", key) + f"_{len(self.protos)}"; path = f"{base}/{name}"
            px = UsdGeom.Xform.Define(stage, path); UsdGeom.Xformable(px).AddScaleOp().Set(Gf.Vec3f(amp * M, amp * M, amp * M))
            o = UsdGeom.Xform.Define(stage, path + "/o"); UsdGeom.Xformable(o).AddTranslateOp().Set(Gf.Vec3d(-float(lo[0] + hi[0]) / 2, -float(lo[1] + hi[1]) / 2, -float(lo[2])))
            m = stage.DefinePrim(path + "/o/m", "Xform"); m.GetReferences().AddReference(f.replace("\\", "/"))
            for k in kids:
                if k != keep: stage.OverridePrim(path + "/o/m/" + k).SetActive(False)
            if rebind: rb._rebind(path + "/o/m", *rebind)
            self.by_key.setdefault(key, []).append(len(self.protos)); self.protos.append(dict(key=key, path=path, h_m=float(hi[2] - lo[2]) * amp, w_m=float(max(hi[0] - lo[0], hi[1] - lo[1])) * amp))
        for key, (src, f, filt, nv, *_r) in GC.items():
            if src == "nv":
                if not os.path.exists(f): self.missing.append(key); continue
                kids, (lo, hi), amp = src_kids(f); add_proto(key, f, lo, hi, amp); continue
            nm = f; dry = key.endswith("_dry"); fs = os.path.join(PH, nm, f"{nm}_1k.usdc"); fr = os.path.join(PH, nm, f"{nm}_dry.usda") if dry else fs
            if not (os.path.exists(fs) and os.path.exists(fr)): self.missing.append(key); continue
            kids, _, amp = src_kids(fs)
            sel = [k for k in sorted(kids) if (filt is None or k[len(nm) + 1:].startswith(filt)) and "LOD" not in k.replace("LOD0", "")][:nv]
            for v in sel: lo, hi = kids[v]; add_proto(key, fr, lo, hi, amp, keep=v, kids=list(kids), rebind=(nm, dry, v) if GR.PH_MATERIAL == "omnipbr" else None)
        for sp, _ in TREELINE.items():
            f = os.path.join(NV_T, sp + ".usd")
            if not os.path.exists(f): self.missing.append(sp); continue
            kids, (lo, hi), amp = src_kids(f); add_proto("tree:" + sp, f, lo, hi, amp)
        self.inst.CreatePrototypesRel().SetTargets([Sdf.Path(p["path"]) for p in self.protos])
        for a in ("ProtoIndices", "Positions", "Orientations", "Scales"): getattr(self.inst, f"Create{a}Attr")([])
        log("ground cover prototypes", len(self.protos), {k: len(v) for k, v in self.by_key.items()}, "missing", self.missing)
    def ok_xy(self, x, y):
        return valid_at(x, y) & (np.abs(hm(x, y, "h") - hm(x, y, "ground")) < 0.3)
    def layout(self, rng, eye, yaw, hfov, density, treeline):
        """scatter in the camera's view sector (+10 deg each side), none within CLEAR_R of the tripod. Returns placed-item summary."""
        idx, pos, ori, sca = [], [], [], []; placed = {}; half = math.radians(hfov) / 2 + math.radians(10)
        def put(key, x, y, s, yawr=None):
            pi = self.by_key[key][int(rng.integers(len(self.by_key[key])))]; z = float(hm(x, y, "ground")) - 0.02 * self.protos[pi]["h_m"] * s
            a = rng.uniform(0, 2 * math.pi) if yawr is None else yawr; tilt = rng.normal(0, 0.03, 2)
            q = Gf.Quath(float(math.cos(a / 2)), Gf.Vec3h(float(tilt[0]), float(tilt[1]), float(math.sin(a / 2)))).GetNormalized()
            idx.append(pi); pos.append(Gf.Vec3f(float(x * M), float(y * M), float(z * M))); ori.append(q); sca.append(Gf.Vec3f(float(s), float(s), float(s)))
            placed[key] = placed.get(key, 0) + 1
        for key, (src, f, filt, nv, nmax, (r0, r1), (s0, s1), lic) in GC.items():
            if key not in self.by_key: continue
            n = int(round(nmax * density * rng.uniform(0.6, 1.4)))
            if n == 0: continue
            r = np.sqrt(rng.uniform(max(r0, CLEAR_R) ** 2, r1 ** 2, n * 3)); a = yaw + rng.uniform(-half, half, n * 3)
            x, y = eye[0] + r * np.cos(a), eye[1] + r * np.sin(a); ok = self.ok_xy(x, y)
            for xx, yy in list(zip(x[ok], y[ok]))[:n]: put(key, xx, yy, float(np.exp(rng.uniform(math.log(s0), math.log(s1)))))
        tl = None
        if treeline:   # sparse distant tree line: a band across the view, 150-450 m out, trees in loose clumps with gaps
            D = float(rng.uniform(150, 450)); nT = int(rng.integers(6, 26)); keys = [k for k in self.by_key if k.startswith("tree:")] + ["quiver_tree_01", "searsia_burchellii"]
            keys = [k for k in keys if k in self.by_key]; along = rng.uniform(-1, 1, nT) * D * math.tan(half) * 1.1
            clump = rng.uniform(-1, 1, max(1, nT // 4)) * D * math.tan(half); along = np.where(rng.random(nT) < 0.6, clump[rng.integers(len(clump), size=nT)] + rng.normal(0, 12, nT), along)
            fwd = np.array([math.cos(yaw), math.sin(yaw)]); rt = np.array([-fwd[1], fwd[0]]); n_ok = 0
            for s_ in along:
                p = eye[:2] + fwd * (D + rng.normal(0, 15)) + rt * s_
                if not self.ok_xy(p[0], p[1]): continue
                k = keys[int(rng.integers(len(keys)))]
                if k.startswith("tree:"):
                    pi0 = self.by_key[k][0]; s = float(rng.uniform(*TREELINE[k[5:]])) / self.protos[pi0]["h_m"]
                else: s = float(rng.uniform(1.5, 2.5)) if k.startswith("quiver") else float(rng.uniform(1.0, 1.4))
                put(k, p[0], p[1], s); n_ok += 1
            tl = dict(distance_m=round(D, 1), n_trees=n_ok)
        self.inst.GetProtoIndicesAttr().Set(idx); self.inst.GetPositionsAttr().Set(pos); self.inst.GetOrientationsAttr().Set(ori); self.inst.GetScalesAttr().Set(sca)
        return dict(density=round(float(density), 3), counts=placed, n_total=len(idx), tree_line=tl)
GCV = GroundCover()

# ---------------- camera ----------------
cam = UsdGeom.Camera.Define(stage, "/Root/DSCam"); cam.CreateFocalLengthAttr(18.0); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955 * H / W)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 * M, 6000.0 * M)); cam_op = UsdGeom.Xformable(cam).AddTransformOp()
rp = rep.create.render_product(str(cam.GetPath()), (W, H)); A = {}
for nm, ip in [("rgb", None), ("instance_id_segmentation_fast", {"colorize": False}), ("camera_params", None)]:
    a = rep.AnnotatorRegistry.get_annotator(nm, init_params=ip) if ip else rep.AnnotatorRegistry.get_annotator(nm); a.attach(rp); A[nm] = a
for _ in range(30): app.update()
rep.orchestrator.step(rt_subframes=4)
log("ready vram", peak["cur"])

def basis(eye, tgt):
    f = np.asarray(tgt, float) - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f); return f, r, u
def pix_ray(cam_, u, v):
    f, r, up = cam_["basis"]; fx = cam_["fx"]; d = f + (u - W / 2) / fx * r - (v - H / 2) / fx * up; return d / np.linalg.norm(d)
def to_pix(cam_, P):
    f, r, up = cam_["basis"]; D = np.atleast_2d(P) - cam_["eye"]; z = D @ f
    return np.c_[W / 2 + cam_["fx"] * (D @ r) / np.maximum(z, 1e-6), H / 2 - cam_["fx"] * (D @ up) / np.maximum(z, 1e-6)], z
STEPS = np.r_[np.arange(2.0, 60.0, 1.0), np.arange(60.0, 400.0, 4.0), np.arange(400.0, 2500.0, 10.0)]
def march(eye, dirs):
    """per ray: first range where the ray is at/below the terrain ('h') inside the valid area (np.inf if none) and range where it leaves the valid area."""
    P = eye[None, None, :] + dirs[:, None, :] * STEPS[None, :, None]; vd = valid_at(P[..., 0], P[..., 1])
    hh = hm(P[..., 0], P[..., 1], "h"); hit = vd & (P[..., 2] <= hh)
    first_hit = np.where(hit.any(1), STEPS[np.argmax(hit, 1)], np.inf); leave = np.where((~vd).any(1), STEPS[np.argmax(~vd, 1)], np.inf)
    return first_hit, leave
def pick_camera(rng, band):
    """tripod in the terrain interior with a clear, flat 5 m patch; yaw chosen so the terrain reaches far enough along the view that the
    image below the horizon is terrain (not the HDR dome's ground); pitch puts the terrain horizon 20-40 % up from the bottom."""
    need = {"close": 150.0, "mid": 300.0, "far": 550.0}[band]; best = None
    focal = float(np.exp(rng.uniform(math.log(14), math.log(30)))); fx = focal / 20.955 * W; hfov = math.degrees(2 * math.atan(W / 2 / fx)); vfov = math.degrees(2 * math.atan(H / 2 / fx))
    for att in range(400):
        xy = hm.sample_xy(rng); g0 = float(hm(xy[0], xy[1], "ground"))
        ang = np.linspace(0, 2 * math.pi, 16, endpoint=False); rr = np.r_[1.0, 3.0, CLEAR_R]
        cx = xy[0] + np.outer(rr, np.cos(ang)).ravel(); cy = xy[1] + np.outer(rr, np.sin(ang)).ravel()
        if not valid_at(cx, cy).all() or np.abs(hm(cx, cy, "h") - g0).max() > 0.6: continue
        yaw = float(rng.uniform(0, 2 * math.pi)); eye = np.array([xy[0], xy[1], g0 + float(rng.uniform(*TRIPOD_H))])
        az = yaw + np.radians(np.linspace(-hfov / 2, hfov / 2, 9)); flat = np.c_[np.cos(az), np.sin(az), np.zeros(9)]
        _, leave = march(eye, flat)
        if leave[4] < need or leave.min() < 0.4 * need: continue
        # terrain horizon: highest elevation angle of terrain points along each azimuth (within the valid area)
        R_ = STEPS[STEPS < need + 200]; hz = []
        for a in az:
            px, py = eye[0] + R_ * math.cos(a), eye[1] + R_ * math.sin(a); vv = valid_at(px, py)
            hz.append(float(np.degrees(np.arctan2(hm(px, py, "h")[vv] - eye[2], R_[vv])).max()) if vv.any() else 0.0)
        hz = np.array(hz)
        if hz.max() > 8.0: continue                    # a dune / prop in front would fill the frame
        frac = float(rng.uniform(0.2, 0.4)); pitch = float(np.median(hz)) + vfov * (0.5 - frac)
        tgt = eye + 100.0 * np.array([math.cos(yaw) * math.cos(math.radians(pitch)), math.sin(yaw) * math.cos(math.radians(pitch)), math.sin(math.radians(pitch))])
        cam_ = dict(eye=eye, tgt=tgt, yaw=yaw, pitch=pitch, focal=focal, fx=fx, hfov=hfov, vfov=vfov, basis=basis(eye, tgt), horizon_el=hz.tolist(), horizon_frac=frac)
        uu, vv_ = np.meshgrid(np.linspace(0, W, 13), np.linspace(0, H, 7)); dirs = np.array([pix_ray(cam_, u, v) for u, v in zip(uu.ravel(), vv_.ravel())])
        hit, leave = march(eye, dirs); down = dirs[:, 2] < 0.0
        bad = float((down & ~(hit < leave)).sum()) / len(dirs); cam_["hdr_bad_frac"] = bad; cam_["attempt"] = att
        if best is None or bad < best["hdr_bad_frac"]: best = cam_
        if bad <= 0.02: break
    return best

# ---------------- drones ----------------
def formation(rng, N, spacing, span_max):
    kind = rng.choice(["blob", "lattice", "clusters", "ring_line"], p=[0.4, 0.2, 0.2, 0.2])
    flat = rng.uniform(0.15, 1.0); mind = max(0.9 * span_max, 0.55 * spacing)
    if kind == "lattice":
        n = int(math.ceil(N ** (1 / 3))) + 1; nz = max(1, int(round(n * flat)))
        g = np.stack(np.meshgrid(np.arange(n), np.arange(n), np.arange(nz)), -1).reshape(-1, 3).astype(float)
        g = g[rng.permutation(len(g))[:N]] if len(g) >= N else g
        while len(g) < N: g = np.concatenate([g, g[: N - len(g)] + [0, 0, nz]])
        return kind, (g - g.mean(0)) * spacing + rng.normal(0, 0.12 * spacing, (N, 3))
    if kind == "ring_line":
        sub = rng.choice(["ring", "line", "vee"]); L = spacing * N
        if sub == "ring":
            r = L / (2 * math.pi) / max(1, int(math.ceil(N / 60))); t = rng.uniform(0, 2 * math.pi, N)
            P = np.stack([r * np.cos(t), r * np.sin(t), rng.normal(0, 0.3 * spacing, N)], 1) * rng.uniform(0.9, 1.1, (N, 1))
        else:
            rows = max(1, int(math.ceil(N / 80))); t = (np.arange(N) // rows) * spacing; t -= t.mean(); off = (np.arange(N) % rows) * spacing
            P = np.stack([t, off + (np.abs(t) * 0.6 if sub == "vee" else 0), rng.normal(0, 0.2 * spacing, N)], 1)
        a = rng.uniform(0, 2 * math.pi); Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        return kind + ":" + sub, P @ Rz.T
    k = 1 if kind == "blob" else int(rng.integers(2, 6))
    cents = [np.zeros(3)] if k == 1 else [rng.normal(0, 1, 3) * np.array([1, 1, 0.3]) * spacing * N ** (1 / 3) * 1.5 for _ in range(k)]
    R = spacing * (N / k) ** (1 / 3) * 0.62 + spacing; pts = np.zeros((N, 3)); n = 0; tries = 0; ax = np.array([R, R, R * flat])
    while n < N and tries < N * 60:
        tries += 1; c = cents[n % k]; p = c + rng.uniform(-1, 1, 3) * ax
        if np.sum(((p - c) / ax) ** 2) > 1: continue
        if n and np.min(np.sum((pts[:n] - p) ** 2, axis=1)) < mind * mind: continue
        pts[n] = p; n += 1
    while n < N: pts[n] = cents[0] + rng.uniform(-1, 1, 3) * R * 2; n += 1
    return kind, pts

def horizon_row(cam_, u):
    """image row of the terrain horizon at column u (interpolated from the azimuth samples)."""
    az = np.linspace(-cam_["hfov"] / 2, cam_["hfov"] / 2, 9); a = (u - W / 2) / (W / 2) * cam_["hfov"] / 2; el = float(np.interp(a, az, cam_["horizon_el"]))
    d = np.array([math.cos(cam_["yaw"] + math.radians(a)) * math.cos(math.radians(el)), math.sin(cam_["yaw"] + math.radians(a)) * math.cos(math.radians(el)), math.sin(math.radians(el))])
    return float(to_pix(cam_, cam_["eye"] + 500 * d)[0][0, 1])

def plan_drones(rng, cam_, band, F, t, nforce=None):
    d0, d1 = BANDS[band]; n0, n1 = N_RANGE[band]
    N = int(nforce or np.clip(np.floor(np.exp(rng.uniform(math.log(n0), math.log(n1 + 1)))), n0, n1))
    N = min(N, sum(len(v) for v in by_type.values()))
    tsel = fit_types(rng.choice(list(MIX), N, p=list(MIX.values())), by_type)
    idx = []
    for k in by_type: n = int((tsel == k).sum()); idx += list(rng.choice(by_type[k], n, replace=False))
    idx = np.array(idx, int); rng.shuffle(idx); types = [pool.types[i] for i in idx]
    base_span = rng.uniform(0.3, 1.0); spans = np.clip(base_span * rng.uniform(0.85, 1.15, N), 0.3, 1.0) if rng.random() < 0.7 else rng.uniform(0.3, 1.0, N)
    d = float(np.exp(rng.uniform(math.log(d0), math.log(d1))))
    width = 2 * d * math.tan(math.radians(cam_["hfov"]) / 2)
    spacing = rng.uniform(1.3, 7.0) * max(0.6, base_span)
    kind, P = formation(rng, N, spacing, spans.max()); P = P - P.mean(0)
    ext = 0.5 * float(np.linalg.norm(np.ptp(P, 0)[:2])) + 0.5; lim = 0.3 * width
    if ext > lim: P *= min(1.0, max(lim / ext, (0.9 * spans.max()) / max(spacing * 0.55, 1e-3)))   # keep the swarm mostly in view at close range
    for att in range(80):
        u = rng.uniform(0.2 * W, 0.8 * W); vmax = min(horizon_row(cam_, u) - 0.06 * H, 0.85 * H); v = rng.uniform(0.12 * H, max(0.13 * H, vmax))
        c = cam_["eye"] + pix_ray(cam_, u, v) * d
        Pw = P + c; gz = hm(Pw[:, 0], Pw[:, 1], "h")
        if (Pw[:, 2] - gz).min() >= MIN_AGL[band] and np.linalg.norm(Pw - cam_["eye"], axis=1).min() >= 3.0: break
    else:
        Pw[:, 2] = np.maximum(Pw[:, 2], hm(Pw[:, 0], Pw[:, 1], "h") + MIN_AGL[band])
    # motion for sequences: hover (60 %) or slow cruise across the view, plus per-drone hover jitter (persistent ids = k + 1)
    hover = rng.random() < 0.6; spd = float(rng.uniform(0.0, 0.4) if hover else rng.uniform(1.0, 6.0)); hd = rng.uniform(0, 2 * math.pi)
    Vs = np.array([math.cos(hd), math.sin(hd), rng.normal(0, 0.1)]) * spd; tm = t[len(t) // 2] if len(t) else 0.0
    amp = rng.uniform(0.03, 0.25, (N, 3)) * [1, 1, 0.6]; w = rng.uniform(0.3, 1.2, (N, 3)); ph = rng.uniform(0, 2 * math.pi, (N, 3))
    Pos = Pw[None] + (t - tm)[:, None, None] * Vs[None, None] + amp[None] * np.sin(w[None] * t[:, None, None] + ph[None])
    yaw0 = rng.uniform(0, 360); coh = rng.random() < 0.6
    ypr = [(rng.uniform(-10, 10), rng.uniform(-10, 10), (yaw0 + rng.normal(0, 15)) if coh else rng.uniform(0, 360)) for _ in range(N)]
    return dict(N=N, idx=idx, types=types, spans=spans, Pos=Pos, ypr=ypr, kind=kind, center_dist_m=round(d, 1), spacing_m=round(float(spacing), 2), hover=hover, speed_mps=round(spd, 2))

# ---------------- distractor plan (desert terrain, camera-ray anchored) ----------------
def plan_distractors(rng, cam_, F, t, drones_pos, cfg):
    """cfg: list of ('flock', type, n, (dmin, dmax)) / ('heli', (dmin, dmax)). Birds keep >= DX.BIRD_SEP_M from every drone in every frame."""
    items = []; left = {k: v for k, v in DX.BIRD_POOL.items()}; DR = drones_pos.reshape(-1, 3) if drones_pos is not None else None; flock_id = 0; tm = t[len(t) // 2] if len(t) else 0.0
    def in_sky_point(D, alt_rng, tries=80):
        for _ in range(tries):
            u = rng.uniform(0.1 * W, 0.9 * W); v = rng.uniform(0.08 * H, max(0.1 * H, horizon_row(cam_, u) - 0.04 * H))
            p = cam_["eye"] + pix_ray(cam_, u, v) * D; agl = p[2] - float(hm(p[0], p[1], "h")) if valid_at(p[0], p[1]) else p[2] - float(np.median(hm.ground[hm.valid]))
            if alt_rng[0] <= agl <= alt_rng[1]: return p
        return None
    for c in cfg:
        if c[0] == "flock":
            _, bt, n, (dmin, dmax) = c; B = DX.BIRDS[bt]
            opts = [m for m in B["models"] if left.get(m, 0) > 0]
            if not opts: continue
            if bt == "small_bird" and n > max(left[m] for m in opts): opts_n = sorted(opts, key=lambda m: -left[m])   # big flocks mix the three small-bird models
            else: opts_n = [str(rng.choice(opts))]
            n = min(n, sum(left[m] for m in opts_n)); spd = float(rng.uniform(*B["speed"])); span_lo, span_hi = B["models"][opts_n[0]]
            sp = float(np.mean([span_lo, span_hi])) * (rng.uniform(2, 5) if bt == "small_bird" else rng.uniform(3, 8))
            placed = None
            for att in range(40):
                base = in_sky_point(float(rng.uniform(dmin, dmax)), (max(3.0, B["alt"][0]), B["alt"][1] * (2.0 if n > 10 else 1.0)))
                if base is None: continue
                r = base[:2] - cam_["eye"][:2]; hd = math.atan2(r[1], r[0]) + math.pi / 2 * rng.choice([-1, 1]) + math.radians(rng.uniform(-50, 50))
                V = np.array([math.cos(hd), math.sin(hd), 0.0]) * spd
                offs = [np.zeros(3)] + [rng.normal(0, sp * n ** (1 / 3) * 0.6, 3) * [1, 1, 0.4] for _ in range(n - 1)]
                Ps = [base[None] + o[None] + (t - tm)[:, None] * V[None] + rng.normal(0, 0.2 * sp, 3)[None] * np.sin(rng.uniform(0.3, 1.0) * t + rng.uniform(0, 6.28))[:, None] for o in offs]
                if DR is not None and min(float(np.linalg.norm(DR[None] - P[:, None, :], axis=2).min()) for P in Ps) < DX.BIRD_SEP_M: continue
                placed = Ps; break
            if placed is None: log("distractor flock not placed", c); continue
            flock_id += 1; mk = 0
            for P in placed:
                while left[opts_n[mk % len(opts_n)]] <= 0: mk += 1
                model = opts_n[mk % len(opts_n)]; left[model] -= 1; mk += 1; lo_, hi_ = B["models"][model]
                Vv = np.gradient(P, 1 / FPS, axis=0) if F > 1 else np.tile(V, (F, 1)); Acc = np.gradient(Vv, 1 / FPS, axis=0) if F > 1 else np.zeros((F, 3))
                hz = float(rng.uniform(*B["hz"])); env = DX.flap_envelope(bt, F, FPS, rng); phase = (rng.uniform(0, 1) + hz * t) % 1.0
                items.append(dict(cls="bird", type=bt, model=model, flock=flock_id, flock_size=len(placed), span_m=round(float(rng.uniform(lo_, hi_)), 3), pos=P,
                                  quat=DX.attitude(Vv, Acc, 0.8, 45 if bt == "hawk" else 35), anim={"phase": phase, "env": env}, flap_hz=round(hz, 2),
                                  min_drone_sep_m=None if DR is None else round(float(np.linalg.norm(DR[None] - P[:, None, :], axis=2).min()), 1)))
        elif c[0] == "heli":
            _, (dmin, dmax) = c; p = None
            for _ in range(40):
                p = in_sky_point(float(rng.uniform(dmin, dmax)), DX.HELI_ALT if dmin >= 600 else (40.0, 300.0))
                if p is not None: break
            if p is None: log("helicopter not placed"); continue
            spd = float(rng.uniform(0, 5) if rng.random() < 0.15 else rng.uniform(*DX.HELI_SPEED)); r = p[:2] - cam_["eye"][:2]
            hd = math.atan2(r[1], r[0]) + math.pi / 2 * rng.choice([-1, 1]) + math.radians(rng.uniform(-40, 40)); V = np.array([math.cos(hd), math.sin(hd), 0.0]) * spd
            P = p[None] + (t - tm)[:, None] * V[None]; Vv = np.tile(V if spd > 0.3 else np.array([math.cos(hd), math.sin(hd), 0]) * 0.31, (F, 1))
            q = DX.attitude(Vv, np.zeros((F, 3)), 0.8, 20); nd = math.radians(min(8.0, 0.15 * spd)); qn = np.array([math.cos(nd / 2), 0, math.sin(nd / 2), 0])
            q = np.array([DX.qmul(a, qn) for a in q]); step = float(rng.uniform(23, 77)) * rng.choice([-1, 1]); ph0 = rng.uniform(0, 360)
            items.append(dict(cls="helicopter", type="light_helicopter", span_m=10.6, colors=DX.HELI_COLS[int(rng.integers(len(DX.HELI_COLS)))], pos=P, quat=q,
                              anim={"rotor": (ph0 + step * np.arange(F)) % 360, "trotor": (ph0 * 1.7 + 2.3 * step * np.arange(F)) % 360}, speed_mps=round(spd, 1)))
    return items

def default_dx_cfg(rng, band):
    lvl = rng.choice(["none", "few", "many"], p=[0.2, 0.45, 0.35]); cfg = []
    if lvl == "none": return lvl, cfg
    for _ in range(int(rng.integers(1, 3)) if lvl == "few" else int(rng.integers(2, 5))):
        r_ = rng.random()
        if r_ < 0.15: cfg.append(("flock", "hawk", 1, (60.0, 450.0)))
        elif r_ < 0.55: cfg.append(("flock", "crow", int(rng.integers(1, 6)), (20.0, 220.0)))
        else: cfg.append(("flock", "small_bird", int(rng.choice([1, int(rng.integers(3, 9)), int(rng.integers(10, 60))], p=[0.25, 0.45, 0.3])), (20.0, 110.0)))
    if rng.random() < (0.35 if lvl == "few" else 0.6): cfg.append(("heli", (300.0, 2500.0)))
    return lvl, cfg
PREVIEW_CFG = {   # one preview per band; the mid one carries a flock of tens of small birds
    "close": dict(density=0.6, treeline=True, nforce=None, sky=1, dx=[("flock", "crow", 3, (25.0, 120.0)), ("flock", "hawk", 1, (60.0, 200.0)), ("heli", (300.0, 700.0))]),
    "mid": dict(density=0.95, treeline=True, nforce=None, sky=4, dx=[("flock", "small_bird", 45, (25.0, 80.0)), ("flock", "crow", 2, (40.0, 150.0)), ("heli", (400.0, 900.0))]),
    "far": dict(density=0.35, treeline=True, nforce=None, sky=2, dx=[("flock", "crow", 4, (30.0, 150.0)), ("flock", "small_bird", 6, (20.0, 60.0)), ("heli", (600.0, 1500.0))]),
}

# ---------------- rendering + labels ----------------
def project(Pw, V, Pj):
    X = np.concatenate([np.atleast_2d(Pw) * M, np.ones((len(np.atleast_2d(Pw)), 1))], 1) @ V; depth = -X[:, 2] * mpu
    Y = X @ Pj; ndc = Y[:, :2] / Y[:, 3:4]; return np.stack([(ndc[:, 0] + 1) / 2 * W, (1 - ndc[:, 1]) / 2 * H], 1), depth
COL = {"drone": (40, 255, 60), "bird": (255, 150, 0), "helicopter": (255, 40, 220)}
def overlay(img, objs, title):
    base = Image.fromarray(img); ov = Image.fromarray((img * 0.75).astype(np.uint8)); d = ImageDraw.Draw(ov)
    try: font = ImageFont.truetype("arial.ttf", 18); small = ImageFont.truetype("arial.ttf", 13)
    except Exception: font = small = ImageFont.load_default()
    for o in objs:
        col = COL[o["class"]]; b = o.get("bbox_tight")
        if b is not None:
            x0, y0, x1, y1 = b; d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=col, width=1)
            if max(x1 - x0, y1 - y0) < 12: cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=col, width=1)
        elif o.get("in_frustum"):   # sub-pixel / fully occluded: dashed marker at the projected centre
            cx, cy = o["center_px"]; d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=tuple(int(c * 0.6) for c in col), width=1)
        if o["class"] == "drone" and b is not None and max(b[2] - b[0], b[3] - b[1]) >= 6: d.text((b[2] + 3, b[1] - 2), o["type"][0].upper(), fill=col, font=small)
    for j, line in enumerate(title): d.text((10, 8 + 22 * j), line, fill=(255, 255, 255), font=font)
    lg = [("drone (C=cf2x Q=quad A=arl)", COL["drone"]), ("bird", COL["bird"]), ("helicopter", COL["helicopter"]), ("circle = small (<12 px) box", (200, 200, 200))]
    for j, (s, c) in enumerate(lg): d.text((W - 300, 8 + 20 * j), s, fill=c, font=small)
    out = Image.new("RGB", (2 * W, H)); out.paste(base, (0, 0)); out.paste(ov, (W, 0)); return out

summary = []; cur_tex = -1
for s in todo:
    t0 = time.time(); band = BAND_CYCLE[s % len(BAND_CYCLE)]; rng = np.random.default_rng([SEED, s]); F = FRAMES; t = np.arange(F) / FPS
    pv = PREVIEW_CFG.get(band) if (PREVIEW and s < 3) else None
    cam_ = pick_camera(rng, band)
    if cam_ is None: log("NO CAMERA for seq", s); continue
    density = pv["density"] if pv else float(rng.uniform(0, 1)); treeline = pv["treeline"] if pv else bool(rng.random() < 0.7)
    gc = GCV.layout(rng, cam_["eye"], cam_["yaw"], cam_["hfov"], density, treeline)
    D = plan_drones(rng, cam_, band, F, t, pv["nforce"] if pv else None)
    lvl, cfg = ("preview", pv["dx"]) if pv else default_dx_cfg(rng, band)
    items = plan_distractors(rng, cam_, F, t, D["Pos"], cfg)
    DX.release(DXPOOL); dmodels = []; cnt = {"bird": 0, "helicopter": 0}; dx2id = {}
    for it in items:
        Mdl = DX.take(DXPOOL, it); cnt[it["cls"]] += 1; it["id"] = DX.ID_BASE[it["cls"]] + cnt[it["cls"]]; it["model_used"] = Mdl.model; dx2id[Mdl.path.split("/")[-1]] = it["id"]; dmodels.append(Mdl)
    sun_ = dict(el=float(rng.uniform(15, 75)), az=float(rng.uniform(0, 360)), inten=float(rng.uniform(0.6, 1.5)), ct=float(rng.uniform(4500, 7000)))
    sky = dict(tex=int(rng.integers(len(SKIES))), inten=float(rng.uniform(500, 1200)), rot=float(rng.uniform(0, 360)))
    if pv and "sky" in pv: sky["tex"] = min(pv["sky"], len(SKIES) - 1)
    set_sun(**sun_)
    if sky["tex"] != cur_tex: dome.GetTextureFileAttr().Set(SKIES[sky["tex"]]); cur_tex = sky["tex"]
    dome.GetIntensityAttr().Set(sky["inten"]); dome_rot.Set(sky["rot"])
    cam.GetFocalLengthAttr().Set(cam_["focal"]); cam_op.Set(look_at_matrix(cam_["eye"], cam_["tgt"], M))
    quats = [quat_from_euler_deg(*e) for e in D["ypr"]]
    pool.set(D["idx"], D["Pos"][0], quats, D["spans"]); DX.apply_frame(dmodels, items, 0); settle(app, 30)
    sd_ = os.path.join(OUT, "seqs", f"{s:05d}"); [os.makedirs(os.path.join(sd_, x), exist_ok=True) for x in ("images", "masks", "ann")]
    pool2k = {int(p): k for k, p in enumerate(D["idx"])}; N = D["N"]; frame_stats = []
    for f in range(F):
        if f: pool.set(D["idx"], D["Pos"][f], quats, D["spans"]); DX.apply_frame(dmodels, items, f)
        app.update(); rep.orchestrator.step(rt_subframes=RT)
        img = np.asarray(A["rgb"].get_data())[..., :3].astype(np.uint8)
        sdat = A["instance_id_segmentation_fast"].get_data(); seg = np.asarray(sdat["data"]).astype(np.int64); i2l = sdat["info"]["idToLabels"]
        lut = np.zeros(int(seg.max()) + 1 if seg.size else 1, np.int32)
        for key, pth in i2l.items():
            pth = str(pth); kk = int(key)
            if kk >= len(lut): continue
            if pth.startswith("/Root/DS/d_"):
                k = pool2k.get(int(pth[11:15]))
                if k is not None: lut[kk] = k + 1
            elif pth.startswith("/Root/DX/"):
                nm = pth.split("/")[3]
                if nm in dx2id: lut[kk] = dx2id[nm]
        mask = lut[seg].astype(np.uint16)
        cp = A["camera_params"].get_data(); V = np.asarray(cp["cameraViewTransform"], float).reshape(4, 4); Pj = np.asarray(cp["cameraProjection"], float).reshape(4, 4)
        fx = cam_["fx"]; ids, cnts = np.unique(mask[mask > 0], return_counts=True); mpx = dict(zip(ids.tolist(), cnts.tolist())); boxes = {}
        if len(ids):
            ys, xs = np.nonzero(mask); mv = mask[ys, xs]
            for i_ in ids.tolist():
                sel = mv == i_; boxes[i_] = [int(xs[sel].min()), int(ys[sel].min()), int(xs[sel].max()), int(ys[sel].max())]
        objs = []; ctr, dep = project(D["Pos"][f], V, Pj)
        for k in range(N):
            oid = k + 1; b = boxes.get(oid); inf_ = bool(dep[k] > 0 and 0 <= ctr[k, 0] < W and 0 <= ctr[k, 1] < H); spx = float(fx * D["spans"][k] / max(dep[k], 1e-3))
            objs.append(dict(id=oid, cls_id=DX.CLASS_ID["drone"], **{"class": "drone"}, type=D["types"][k], pool_id=int(D["idx"][k]), span_m=round(float(D["spans"][k]), 3),
                             pos_m=[round(float(x), 3) for x in D["Pos"][f][k]], depth_m=round(float(dep[k]), 2), center_px=[round(float(ctr[k, 0]), 1), round(float(ctr[k, 1]), 1)],
                             in_frustum=inf_, span_px=round(spx, 2), mask_px=int(mpx.get(oid, 0)), bbox_tight=b,
                             ignore=bool(b is None or max(b[2] - b[0] + 1, b[3] - b[1] + 1) < IGNORE_PX)))
        for it in items:
            c_, dp_ = project(it["pos"][f][None], V, Pj); oid = it["id"]; b = boxes.get(oid); inf_ = bool(dp_[0] > 0 and 0 <= c_[0, 0] < W and 0 <= c_[0, 1] < H)
            o = dict(id=oid, cls_id=DX.CLASS_ID[it["cls"]], **{"class": it["cls"]}, type=it["type"], span_m=it["span_m"], pos_m=[round(float(x), 3) for x in it["pos"][f]],
                     depth_m=round(float(dp_[0]), 2), center_px=[round(float(c_[0, 0]), 1), round(float(c_[0, 1]), 1)], in_frustum=inf_,
                     span_px=round(float(fx * it["span_m"] / max(dp_[0], 1e-3)), 2), mask_px=int(mpx.get(oid, 0)), bbox_tight=b,
                     ignore=bool(b is None or max(b[2] - b[0] + 1, b[3] - b[1] + 1) < IGNORE_PX))
            if it["cls"] == "bird": o.update(model=it["model_used"], flock=it["flock"], flock_size=it["flock_size"], flap_hz=it["flap_hz"], min_drone_sep_m=it["min_drone_sep_m"])
            objs.append(o)
        rec = dict(seq=s, frame=f, t_s=round(f / FPS, 3), image=f"images/{f:04d}.jpg", mask=f"masks/{f:04d}.png", width=W, height=H, objects=objs,
                   n_drones=N, n_drones_visible=int(sum(o["class"] == "drone" and o["mask_px"] > 0 for o in objs)),
                   n_drones_counted=int(sum(o["class"] == "drone" and not o["ignore"] for o in objs)),
                   cameraViewTransform=V.ravel().tolist(), cameraProjection=Pj.ravel().tolist())
        Image.fromarray(img).save(os.path.join(sd_, "images", f"{f:04d}.jpg"), quality=93)
        Image.fromarray(mask).save(os.path.join(sd_, "masks", f"{f:04d}.png"), compress_level=6)
        with open(os.path.join(sd_, "ann", f"{f:04d}.json"), "w") as fh: json.dump(rec, fh, separators=(",", ":"))
        if f == 0: first = (img, objs, rec)
    # per-sequence stats (frame 0)
    img, objs, rec = first; dr = [o for o in objs if o["class"] == "drone"]
    mix = {k: sum(o["type"] == k for o in dr) for k in sorted(by_type)}
    med_proj = {k: round(float(np.median([o["span_px"] for o in dr if o["type"] == k])), 2) for k in mix if mix[k]}
    med_box = {k: round(float(np.median([max(o["bbox_tight"][2] - o["bbox_tight"][0] + 1, o["bbox_tight"][3] - o["bbox_tight"][1] + 1) for o in dr if o["type"] == k and o["bbox_tight"]] or [0])), 1) for k in mix if mix[k]}
    nb = [o for o in objs if o["class"] == "bird"]; nh = [o for o in objs if o["class"] == "helicopter"]
    st = dict(seq=s, band=band, center_dist_m=D["center_dist_m"], depth_range_m=[round(min(o["depth_m"] for o in dr), 1), round(max(o["depth_m"] for o in dr), 1)],
              n_drones=len(dr), n_drones_visible=rec["n_drones_visible"], n_drones_ge4px=rec["n_drones_counted"], model_mix=mix,
              median_span_px_projected=med_proj, median_span_px_mask_bbox=med_box,
              birds=len(nb), birds_visible=sum(o["mask_px"] > 0 for o in nb), bird_flocks=sorted({(o["flock"], o["flock_size"], o["type"]) for o in nb}),
              min_bird_drone_sep_m=min([o["min_drone_sep_m"] for o in nb if o.get("min_drone_sep_m") is not None] or [None]) if nb else None,
              helicopters=len(nh), helicopters_visible=sum(o["mask_px"] > 0 for o in nh), heli_depth_m=[o["depth_m"] for o in nh], heli_span_px=[o["span_px"] for o in nh],
              focal_mm=round(cam_["focal"], 2), hfov_deg=round(cam_["hfov"], 1), tripod_agl_m=round(float(cam_["eye"][2] - hm(cam_["eye"][0], cam_["eye"][1], "ground")), 2),
              pitch_deg=round(cam_["pitch"], 2), hdr_bad_frac=round(cam_["hdr_bad_frac"], 3), ground_cover=gc, formation=D["kind"], distractor_level=lvl)
    meta = dict(st, frames=F, fps=FPS, seed=[SEED, s], camera=dict(eye_m=[round(float(x), 3) for x in cam_["eye"]], target_m=[round(float(x), 3) for x in cam_["tgt"]], focal_mm=cam_["focal"],
                h_aperture_mm=20.955, fx=fx, cx=W / 2, cy=H / 2, static=True, metersPerSceneUnit=mpu), sun=sun_, sky=dict(sky, file=SKIES[sky["tex"]].split("/")[-1]),
                drones=[dict(id=k + 1, type=D["types"][k], span_m=round(float(D["spans"][k]), 3)) for k in range(N)], swarm=dict(hover=D["hover"], speed_mps=D["speed_mps"], spacing_m=D["spacing_m"]),
                distractors=[dict(id=it["id"], **{"class": it["cls"]}, type=it["type"], model=it.get("model_used"), span_m=it["span_m"], flock=it.get("flock"), flock_size=it.get("flock_size"),
                                  license=DX.BIRD_LICENSE.get(it.get("model_used"), "generated") if it["cls"] == "bird" else "generated") for it in items],
                id_scheme={"drone": "1..N", "bird": "1001+", "helicopter": "3001+", "class_id": {"drone": 1, "bird": 2, "helicopter": 4}}, ignore_rule=f"max bbox side < {IGNORE_PX} px or no mask pixels")
    st["bird_flocks"] = [list(x) for x in st["bird_flocks"]]; meta["bird_flocks"] = st["bird_flocks"]
    if PREVIEW:
        title = [f"counting v2 preview | seq {s} | band {band} {BANDS[band][0]:.0f}-{BANDS[band][1]:.0f} m (swarm centre {D['center_dist_m']} m) | focal {cam_['focal']:.1f} mm, tripod {st['tripod_agl_m']} m",
                 f"drones {len(dr)} (visible {rec['n_drones_visible']}, >=4px {rec['n_drones_counted']}) mix {mix} | median span px {med_proj}",
                 f"birds {len(nb)} (visible {st['birds_visible']}) flocks {[f[1] for f in st['bird_flocks']]} | helicopters {len(nh)} (visible {st['helicopters_visible']}) | ground cover {gc['n_total']} items"]
        Image.fromarray(img).save(os.path.join(OUT, "previews", f"{s:02d}_{band}_rgb.jpg"), quality=93)
        overlay(img, objs, title).save(os.path.join(OUT, "previews", f"{s:02d}_{band}_gt.jpg"), quality=92)
    with open(os.path.join(sd_, "meta.json.tmp"), "w") as fh: json.dump(meta, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    os.replace(os.path.join(sd_, "meta.json.tmp"), os.path.join(sd_, "meta.json"))
    summary.append(st); log("SEQ", json.dumps(st, default=str), f"{time.time() - t0:.1f}s vram {peak['cur']} peak {peak['mb']}")
if PREVIEW:
    json.dump(dict(size_check=SIZE_ROWS, previews=summary), open(os.path.join(OUT, "previews", "preview_summary.json"), "w"), indent=1, default=str)
log("done", len(summary), "sequences, peak VRAM", peak["mb"])
app.close()
