"""Distractor models (birds, small civil planes, helicopters) and their motion.
Birds: textured meshes with real wing-beat poses baked by tools/bake_birds.py into birds/*.npz (small birds: GeoBirdModel, CC BY 4.0;
crow: tevy.dev hooded crow, CC0; hawk: procedural), see birds/NOTICE.md. Each frame blends two wing-beat poses and the glide pose.
If birds/ is missing the old primitive bird (spheres and hinged boxes) is used. Planes and helicopters are built from USD primitives here.
Local model frame: +X forward, +Y left, +Z up, metres. Bird models have a 1 m wingspan and are scaled to the bird's real span."""
import math, os
import numpy as np
from pxr import UsdGeom, UsdShade, Sdf, Gf, Vt
BIRD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "birds")

CLASS_ID = {"drone": 1, "bird": 2, "plane": 3, "helicopter": 4}          # class column in MOT files
ID_BASE = {"bird": 1000, "plane": 2000, "helicopter": 3000}               # instance id = base + k (k = 1, 2, ...); drones use 1..999
# Birds. type -> models (baked pose files, birds/<model>.npz) with their real wingspan (m), flap Hz, speed m/s, altitude AGL (m),
# max slant range from camera 0 (m, beyond that they are a pixel or less), colours for the primitive fallback only.
BIRDS = {
    "small_bird": dict(models={"small_pipit": (0.22, 0.27), "small_nightingale": (0.23, 0.26), "small_ouzel": (0.38, 0.42)},  # meadow pipit, nightingale, ring ouzel
                       hz=(11, 15), speed=(8, 12), alt=(5, 30), dmax=110, cols=[((0.35, 0.27, 0.2), (0.3, 0.24, 0.18))]),
    "crow": dict(models={"crow": (0.85, 1.0)}, hz=(3, 4.5), speed=(10, 15), alt=(6, 45), dmax=220, cols=[((0.05, 0.05, 0.06), (0.04, 0.04, 0.05))]),   # 0.45-0.5 m long
    "hawk": dict(models={"hawk": (1.1, 1.3)}, hz=(2.5, 3.5), speed=(6, 10), alt=(40, 150), dmax=450, cols=[((0.42, 0.3, 0.2), (0.36, 0.26, 0.17))]),  # buteo, soaring
}
BIRD_POOL = {"small_pipit": 8, "small_nightingale": 8, "small_ouzel": 8, "crow": 8, "hawk": 3}
POOL = {"bird": sum(BIRD_POOL.values()), "plane": 2, "helicopter": 2}
BIRD_LICENSE = {"small_pipit": "CC-BY-4.0 (GeoBirdModel, see birds/NOTICE.md)", "small_nightingale": "CC-BY-4.0 (GeoBirdModel, see birds/NOTICE.md)",
                "small_ouzel": "CC-BY-4.0 (GeoBirdModel, see birds/NOTICE.md)", "crow": "CC0-1.0 (tevy.dev hooded-crow)", "hawk": "generated (tools/bake_birds.py)", "primitive": "generated"}
BIRD_SEP_M = 15.0              # min 3D distance from any drone, every frame
CROWN_CLEAR_M = 1.5            # birds stay this far above any tree crown they fly over
PLANE_COLS = [((0.93, 0.93, 0.93), (0.75, 0.1, 0.1)), ((0.95, 0.95, 0.95), (0.1, 0.2, 0.6)), ((0.92, 0.9, 0.85), (0.15, 0.45, 0.2))]
HELI_COLS = [((0.8, 0.1, 0.1), (0.9, 0.9, 0.9)), ((0.95, 0.75, 0.1), (0.15, 0.15, 0.15)), ((0.92, 0.92, 0.92), (0.1, 0.3, 0.7)), ((0.2, 0.35, 0.75), (0.9, 0.9, 0.9))]

# altitudes above the (flat) ground, metres; slant range caps from camera 0; speeds m/s
BIRD_ALT = (5.0, 150.0)       # birds: flocks and tree-line birds 5-50 m (BIRDS alt), soaring hawks 40-150 m
HELI_ALT, HELI_RANGE, HELI_SPEED = (150.0, 300.0), 2500.0, (30.0, 60.0)     # light helicopter (about 110-215 km/h cruise)
PLANE_ALT, PLANE_RANGE, PLANE_SPEED = (300.0, 1500.0), 8000.0, (50.0, 75.0)  # small plane (about 100-145 kt)

def _mat(stage, path, col, rough=0.6, metal=0.0):
    m = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    c = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f); c.Set(Gf.Vec3f(*col))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); return m, c

def _part(stage, path, kind, mat, t=(0, 0, 0), s=(1, 1, 1), axis="Z"):
    if kind == "sphere": g = UsdGeom.Sphere.Define(stage, path); g.CreateRadiusAttr(1.0); g.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
    elif kind == "cube": g = UsdGeom.Cube.Define(stage, path); g.CreateSizeAttr(1.0); g.CreateExtentAttr([(-.5, -.5, -.5), (.5, .5, .5)])
    else:
        g = UsdGeom.Cylinder.Define(stage, path); g.CreateRadiusAttr(1.0); g.CreateHeightAttr(1.0); g.CreateAxisAttr(axis)
    x = UsdGeom.Xformable(g); x.AddTranslateOp().Set(Gf.Vec3d(*t)); x.AddScaleOp().Set(Gf.Vec3f(*s))
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat); return g

class Model:
    def __init__(self, stage, path, cls):
        self.path, self.cls = path, cls; self.x = UsdGeom.Xform.Define(stage, path); xf = UsdGeom.Xformable(self.x)
        self.t = xf.AddTranslateOp(); self.o = xf.AddOrientOp(); self.s = xf.AddScaleOp(); self.anim = {}; self.cols = []
        self.img = UsdGeom.Imageable(self.x.GetPrim()); self.model = cls; self.mesh = None; self.used = False
    def show(self, on): self.img.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if on else UsdGeom.Tokens.invisible)
    def set(self, p, q, s=1.0):
        self.t.Set(Gf.Vec3d(*[float(v) for v in p])); self.o.Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3]))); self.s.Set(Gf.Vec3f(float(s), float(s), float(s)))

_BAKED = {}
def baked(name):
    """pose file of a bird model (None if not there): P (K,V,3), N (K,V,3), F, UV, glide pose."""
    if name not in _BAKED:
        f = os.path.join(BIRD_DIR, name + ".npz")
        if not os.path.exists(f): _BAKED[name] = None
        else:
            d = np.load(f); N_ = d["N"].astype(np.float32) / 127.0
            _BAKED[name] = dict(P=d["P"].astype(np.float32), N=N_, F=d["F"], UV=d["UV"].astype(np.float32), glide=int(d["glide"]), tex=os.path.join(BIRD_DIR, name + "_albedo.png").replace(os.sep, "/"))
    return _BAKED[name]

def build_bird_mesh(stage, path, name):
    """textured bird mesh with baked wing-beat poses (points / normals rewritten per frame by apply_frame)."""
    B = baked(name); M = Model(stage, path, "bird"); M.model = name; M.pose = B
    m = UsdShade.Material.Define(stage, path + "/Looks/feathers"); sh = UsdShade.Shader.Define(stage, path + "/Looks/feathers/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    st = UsdShade.Shader.Define(stage, path + "/Looks/feathers/st"); st.CreateIdAttr("UsdPrimvarReader_float2"); st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tx = UsdShade.Shader.Define(stage, path + "/Looks/feathers/albedo"); tx.CreateIdAttr("UsdUVTexture"); tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(B["tex"])
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB"); tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat"); tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.62 if name == "crow" else 0.75); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    g = UsdGeom.Mesh.Define(stage, path + "/mesh"); F_ = B["F"]
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F_), 3, np.int32))); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F_.reshape(-1).astype(np.int32)))
    g.CreateSubdivisionSchemeAttr("none"); g.CreateDoubleSidedAttr(True); g.CreateExtentAttr([(-0.7, -0.7, -0.7), (0.7, 0.7, 0.7)])
    M.pts = g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(B["P"][B["glide"]])); M.nrm = g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(B["N"][B["glide"]])); g.SetNormalsInterpolation("vertex")
    uv = UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set(Vt.Vec2fArray.FromNumpy(np.c_[B["UV"][:, 0], 1.0 - B["UV"][:, 1]].astype(np.float32)))    # glTF v down -> USD v up
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m); M.mesh = g
    M.show(False); return M

def build_bird(stage, path):
    """primitive fallback bird (used only when birds/*.npz is missing)."""
    M = Model(stage, path, "bird"); M.model = "primitive"; mb, cb = _mat(stage, path + "/Looks/body", (0.3, 0.3, 0.3), 0.8); mw, cw = _mat(stage, path + "/Looks/wing", (0.3, 0.3, 0.3), 0.8); M.cols = [cb, cw]
    _part(stage, path + "/body", "sphere", mb, (0, 0, 0), (0.17, 0.055, 0.055)); _part(stage, path + "/head", "sphere", mb, (0.165, 0, 0.02), (0.045, 0.04, 0.04))
    _part(stage, path + "/tail", "cube", mw, (-0.2, 0, 0.005), (0.12, 0.08, 0.008))
    for side, s in (("L", 1), ("R", -1)):
        sh = UsdGeom.Xform.Define(stage, f"{path}/sh_{side}"); x = UsdGeom.Xformable(sh); x.AddTranslateOp().Set(Gf.Vec3d(0.02, s * 0.03, 0.012)); r1 = x.AddRotateXOp()
        _part(stage, f"{path}/sh_{side}/inner", "cube", mw, (0, s * 0.12, 0), (0.13, 0.24, 0.01))
        el = UsdGeom.Xform.Define(stage, f"{path}/sh_{side}/el"); xe = UsdGeom.Xformable(el); xe.AddTranslateOp().Set(Gf.Vec3d(0, s * 0.24, 0)); r2 = xe.AddRotateXOp()
        _part(stage, f"{path}/sh_{side}/el/outer", "cube", mw, (-0.015, s * 0.125, 0), (0.09, 0.25, 0.008))
        M.anim[f"sh_{side}"] = (r1, s); M.anim[f"el_{side}"] = (r2, s)
    M.show(False); return M

def build_plane(stage, path):
    M = Model(stage, path, "plane"); mb, cb = _mat(stage, path + "/Looks/body", (0.9, 0.9, 0.9), 0.35); ma, ca = _mat(stage, path + "/Looks/accent", (0.7, 0.1, 0.1), 0.4)
    mg, _ = _mat(stage, path + "/Looks/glass", (0.05, 0.07, 0.1), 0.1); mp, _ = _mat(stage, path + "/Looks/prop", (0.08, 0.08, 0.08), 0.5); M.cols = [cb, ca]
    _part(stage, path + "/fuselage", "cyl", mb, (0, 0, 0), (7.0, 0.62, 0.68), "X"); _part(stage, path + "/nose", "sphere", mb, (3.5, 0, -0.05), (0.9, 0.6, 0.62))
    _part(stage, path + "/tailcone", "cyl", mb, (-4.4, 0, 0.18), (2.0, 0.3, 0.42), "X"); _part(stage, path + "/cabin", "sphere", mg, (1.2, 0, 0.45), (1.3, 0.55, 0.42))
    _part(stage, path + "/wing", "cube", mb, (0.6, 0, 0.72), (1.45, 10.8, 0.14)); _part(stage, path + "/wing_tipL", "cube", ma, (0.6, 5.2, 0.72), (1.46, 0.4, 0.15))
    _part(stage, path + "/wing_tipR", "cube", ma, (0.6, -5.2, 0.72), (1.46, 0.4, 0.15)); _part(stage, path + "/stripe", "cube", ma, (-0.5, 0, -0.05), (6.0, 1.3, 0.18))
    _part(stage, path + "/hstab", "cube", mb, (-5.1, 0, 0.25), (0.9, 3.4, 0.08)); _part(stage, path + "/fin", "cube", ma, (-5.0, 0, 1.0), (1.2, 0.09, 1.5))
    for s in (1, -1): _part(stage, f"{path}/wheel{'L' if s > 0 else 'R'}", "sphere", mp, (0.3, s * 1.2, -1.0), (0.28, 0.12, 0.28))
    _part(stage, path + "/wheelN", "sphere", mp, (2.8, 0, -1.0), (0.24, 0.1, 0.24))
    pr = UsdGeom.Xform.Define(stage, path + "/prop"); x = UsdGeom.Xformable(pr); x.AddTranslateOp().Set(Gf.Vec3d(4.45, 0, -0.05)); r = x.AddRotateXOp()
    _part(stage, path + "/prop/blade", "cube", mp, (0, 0, 0), (0.06, 1.9, 0.16)); M.anim["prop"] = (r, 1)
    M.show(False); return M

def build_heli(stage, path):
    M = Model(stage, path, "helicopter"); mb, cb = _mat(stage, path + "/Looks/body", (0.8, 0.1, 0.1), 0.35); ma, ca = _mat(stage, path + "/Looks/accent", (0.9, 0.9, 0.9), 0.4)
    mg, _ = _mat(stage, path + "/Looks/glass", (0.05, 0.07, 0.1), 0.1); mr, _ = _mat(stage, path + "/Looks/rotor", (0.1, 0.1, 0.1), 0.5); M.cols = [cb, ca]
    _part(stage, path + "/cabin", "sphere", mb, (0, 0, 0), (2.1, 1.05, 1.15)); _part(stage, path + "/glass", "sphere", mg, (1.1, 0, 0.15), (1.15, 0.9, 0.85))
    _part(stage, path + "/boom", "cyl", mb, (-4.2, 0, 0.35), (5.2, 0.24, 0.3), "X"); _part(stage, path + "/stripe", "cube", ma, (-3.4, 0, 0.35), (1.0, 0.52, 0.62))
    _part(stage, path + "/fin", "cube", ma, (-6.7, 0, 0.95), (0.7, 0.08, 1.3)); _part(stage, path + "/hstab", "cube", ma, (-5.9, 0, 0.4), (0.5, 1.6, 0.06))
    _part(stage, path + "/mast", "cyl", mr, (0, 0, 1.3), (0.15, 0.15, 0.5)); _part(stage, path + "/engine", "cube", mb, (-0.6, 0, 1.0), (1.8, 0.9, 0.45))
    for s in (1, -1):
        _part(stage, f"{path}/skid{'L' if s > 0 else 'R'}", "cyl", mr, (0.1, s * 0.95, -1.4), (3.4, 0.06, 0.06), "X")
        for xx in (0.9, -0.7): _part(stage, f"{path}/strut{'L' if s > 0 else 'R'}{int(xx * 10) + 10}", "cube", mr, (xx, s * 0.85, -1.1), (0.08, 0.08, 0.6))
    ro = UsdGeom.Xform.Define(stage, path + "/rotor"); x = UsdGeom.Xformable(ro); x.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.58)); r = x.AddRotateZOp()
    _part(stage, path + "/rotor/b1", "cube", mr, (0, 0, 0), (10.6, 0.32, 0.05)); _part(stage, path + "/rotor/b2", "cube", mr, (0, 0, 0), (0.32, 10.6, 0.05)); M.anim["rotor"] = (r, 1)
    tr = UsdGeom.Xform.Define(stage, path + "/trotor"); x = UsdGeom.Xformable(tr); x.AddTranslateOp().Set(Gf.Vec3d(-6.75, 0.14, 1.0)); r2 = x.AddRotateYOp()
    _part(stage, path + "/trotor/b", "cube", mr, (0, 0, 0), (1.5, 0.03, 0.14)); M.anim["trotor"] = (r2, 1)
    M.show(False); return M

def build_pool(stage):
    birds = []
    for name, n in BIRD_POOL.items():
        for _ in range(n):
            p = f"/Root/DX/bird_{len(birds):03d}"; birds.append(build_bird_mesh(stage, p, name) if baked(name) else build_bird(stage, p))
    pool = {"bird": birds,
            "plane": [build_plane(stage, f"/Root/DX/plane_{k:03d}") for k in range(POOL["plane"])],
            "helicopter": [build_heli(stage, f"/Root/DX/helicopter_{k:03d}") for k in range(POOL["helicopter"])]}
    return pool

def release(pool):
    """hide every distractor model and mark it free (start of a sequence)."""
    for cl in pool:
        for M in pool[cl]: M.show(False); M.used = False

def take(pool, it):
    """a free model for plan item it (the bird model it asks for, else any free one of its class); shows it and sets its colours."""
    free = [M for M in pool[it["cls"]] if not M.used]
    want = [M for M in free if M.model == it.get("model")]
    M = (want or free)[0]; M.used = True
    if M.mesh is None and M.cols and it.get("colors"):
        M.cols[0].Set(Gf.Vec3f(*it["colors"][0])); M.cols[1].Set(Gf.Vec3f(*it["colors"][1]))
    M.show(True); return M

# ---------------- motion ----------------
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def rot_to_quat(R):
    t = np.trace(R)
    if t > 0: s = math.sqrt(t + 1) * 2; return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0: s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1: s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
def attitude(V, Acc, bank_gain=0.6, max_bank=35, fixed_yaw=None):
    """per-frame quaternion (w,x,y,z): heading along the horizontal velocity, pitch from climb, bank from lateral acceleration."""
    out = []; yaw_prev = 0.0
    for v, a in zip(V, Acc):
        h = math.hypot(v[0], v[1]); yaw = math.atan2(v[1], v[0]) if h > 0.3 else yaw_prev
        if fixed_yaw is not None and h <= 0.3: yaw = fixed_yaw
        yaw_prev = yaw; pitch = math.atan2(v[2], max(h, 1e-3)) if h > 0.3 else 0.0
        lat = -a[0] * math.sin(yaw) + a[1] * math.cos(yaw); roll = math.radians(np.clip(math.degrees(math.atan2(lat, 9.81)) * bank_gain * 1.6, -max_bank, max_bank))
        cy, sy, cp, spi, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(-pitch), math.sin(-pitch), math.cos(roll), math.sin(roll)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Ry = np.array([[cp, 0, spi], [0, 1, 0], [-spi, 0, cp]]); Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        out.append(rot_to_quat(Rz @ Ry @ Rx))
    return np.array(out)

def ray_point(cam, u, v, D):
    """world point at range D along the pixel ray (u, v) of a camera dict from fma_geom.camera."""
    K, R, C = cam["K"], cam["R"], cam["C"]; d = R.T @ np.linalg.solve(K, np.array([u, v, 1.0])); return C + unit(d) * D

def crown_top(trees_xyh, xy):
    """height of the highest tree crown over each xy (0 = open sky); crowns taken as discs of radius 0.3 h + 1 m."""
    if trees_xyh is None or len(trees_xyh) == 0: return np.zeros(len(xy))
    T_ = np.asarray(trees_xyh, float); d = np.hypot(xy[:, None, 0] - T_[None, :, 0], xy[:, None, 1] - T_[None, :, 1])
    return np.where(d < 0.3 * T_[None, :, 2] + 1.0, T_[None, :, 2], 0.0).max(1)

def flap_envelope(kind, F, fps, rng):
    """1 = flapping, 0 = wings held in the glide pose. small birds: bounding flight (flap bursts, short pauses);
    crows: steady flapping with rare short glides; hawks: soaring (gliding) with an occasional short flap burst."""
    t = np.arange(F) / fps; env = np.ones(F)
    if kind == "small_bird":
        on, off = rng.uniform(0.4, 0.9), rng.uniform(0.15, 0.35); ph = rng.uniform(0, on + off); env = (((t + ph) % (on + off)) < on).astype(float)
    elif kind == "crow":
        if rng.random() < 0.35: g0 = rng.uniform(0, t[-1]); env[(t > g0) & (t < g0 + rng.uniform(0.8, 2.0))] = 0.0
    else:
        env[:] = 0.0
        if rng.random() < 0.4: g0 = rng.uniform(0, t[-1]); env[(t > g0) & (t < g0 + rng.uniform(1.0, 2.5))] = 1.0
    return np.convolve(np.r_[env[:1], env, env[-1:]], [0.25, 0.5, 0.25], mode="valid")

def birds_plan(items, level, view, cam0, W, H, F, fps, rng, trees_xyh, tmax_ground, drones, t, T, pick_uv, R_T):
    """Bird groups, each one of: 'field_flock' (small birds or crows crossing the field, 5-50 m), 'treeline' (birds flying along
    the tree tops, 1.5-8 m over the crowns), 'soaring' (a hawk circling slowly, 40-150 m). Every path keeps BIRD_SEP_M from every
    drone in every frame and stays above the tree crowns; a group that cannot be placed after 30 tries is dropped."""
    C = np.asarray(cam0["C"], float); DR = None if drones is None else np.asarray(drones, float)
    left = dict(BIRD_POOL); flock_id = 0
    ng = int(rng.integers(1, 3)) if level == "few" else int(rng.integers(2, 5)); n_hawk_max = 1 if level == "few" else 2
    TT = np.asarray(trees_xyh, float) if trees_xyh is not None and len(trees_xyh) else np.zeros((0, 3))
    def in_view(P, margin=0.05):
        q = cam0["R"] @ (P - C); return q[2] > 1.0 and (lambda uv: margin * W < uv[0] < (1 - margin) * W and margin * H < uv[1] < (1 - margin) * H)((cam0["K"] @ (q / q[2]))[:2])
    def anchor(alt, dmin, dmax):
        """a point at altitude alt (AGL) on a ray of camera 0, slant range in [dmin, dmax] (None if this pixel cannot)."""
        u, v = pick_uv(0.08); d = R_T(u, v)
        if abs(d[2]) < 1e-4: return None
        D = (alt - C[2]) / d[2]
        if view == "down": D = min(D, 0.8 * tmax_ground)
        return C + d * D if dmin <= D <= dmax else None
    def path_ok(P):
        if P[:, 2].min() < BIRD_ALT[0] - 0.5 or P[:, 2].max() > BIRD_ALT[1]: return False
        top = crown_top(TT, P[::3, :2])
        if np.any((top > 0) & (P[::3, 2] < top + CROWN_CLEAR_M - 0.3)): return False
        if DR is not None and np.linalg.norm(DR - P[:, None, :], axis=2).min() < BIRD_SEP_M: return False
        return True
    def sep(P): return float(np.linalg.norm(DR - P[:, None, :], axis=2).min()) if DR is not None else None
    def heading_across(P):   # roughly across the camera's view (birds crossing the field of view), +- 50 deg
        r = P[:2] - C[:2]; base = math.atan2(r[1], r[0]) + math.pi / 2 * rng.choice([-1, 1]); return base + math.radians(rng.uniform(-50, 50))
    for g in range(ng):
        r_ = rng.random()
        if r_ < 0.2 and n_hawk_max > 0 and left["hawk"] > 0 and view != "down": beh, bt = "soaring", "hawk"
        elif r_ < 0.55: beh, bt = "treeline", ("small_bird" if rng.random() < 0.6 else "crow")
        else: beh, bt = "field_flock", ("small_bird" if rng.random() < 0.65 else "crow")
        B = BIRDS[bt]; opts = [m for m in B["models"] if left[m] > 0]
        if not opts: continue
        model = str(rng.choice(opts)); span_rng = B["models"][model]
        if beh == "soaring": n = 1
        elif bt == "crow": n = int(rng.integers(1, 5))
        else: n = 1 if rng.random() < 0.25 else int(rng.integers(3, 9 if level == "many" else 6))
        n = min(n, left[model]); spd = float(rng.uniform(*B["speed"])); tm = float(rng.uniform(0.2, 0.8) * T); span0 = float(rng.uniform(*span_rng))
        placed = None
        for attempt in range(30):
            if beh == "soaring":
                Pm = anchor(float(rng.uniform(*B["alt"])), 30.0, B["dmax"])
                if Pm is None: continue
                rc = float(rng.uniform(25, 60)); w = spd / rc * rng.choice([-1, 1]); ph = rng.uniform(0, 2 * math.pi); climb = float(rng.uniform(0.2, 0.9))
                base = Pm + np.c_[rc * (np.cos(w * (t - tm) + ph) - math.cos(ph)), rc * (np.sin(w * (t - tm) + ph) - math.sin(ph)), climb * (t - tm)]
                base[:, 2] = np.clip(base[:, 2], B["alt"][0], B["alt"][1]); hd = None
            elif beh == "treeline":
                cand = [i for i in rng.choice(len(TT), size=min(len(TT), 600), replace=False) if 20.0 < np.linalg.norm(TT[i, :2] - C[:2]) < B["dmax"] and in_view(np.r_[TT[i, :2], TT[i, 2] + 4.0], 0.1)] if len(TT) else []
                if not cand: beh = "field_flock"; continue     # camera 0 sees no tree tops (looks across the open field): a field flock instead
                i0 = int(cand[int(rng.integers(len(cand)))]); Pm = np.r_[TT[i0, :2], 0.0]; hd = heading_across(Pm)
                dv = np.array([math.cos(hd), math.sin(hd)]); xy = Pm[:2][None] + dv[None] * spd * (t - tm)[:, None]
                xy += np.c_[-dv[1], dv[0]] * (rng.normal(0, 2.0) * np.sin(2 * math.pi * (t - tm) / rng.uniform(3, 7)))[:, None]   # gentle weave
                top = crown_top(TT, xy); over = float(rng.uniform(1.5, 8.0))     # follow the canopy, smoothed
                z = np.convolve(np.r_[[top[0]] * 7, top, [top[-1]] * 7], np.ones(15) / 15, mode="valid")
                z = np.maximum(z, top) + over; z = np.clip(np.maximum(z, B["alt"][0]), None, 50.0)
                base = np.c_[xy, z]
            else:
                Pm = anchor(float(rng.uniform(*B["alt"])), 12.0, B["dmax"])
                if Pm is None: continue
                hd = heading_across(Pm); turn = math.radians(rng.normal(0, 6)); h = hd + turn * (t - tm)
                xy = np.cumsum(np.c_[np.cos(h), np.sin(h)] * spd / fps, 0); xy -= xy[int(np.clip(round(tm * fps), 0, F - 1))]
                z = Pm[2] + rng.normal(0, 0.25) * (t - tm) + (0.4 if bt == "small_bird" else 0.15) * np.sin(2 * math.pi * rng.uniform(0.3, 0.8) * t)
                base = np.c_[Pm[:2][None] + xy, z]
            # flock members: loose cluster (2-5 spans for small birds, 3-8 for crows), V-ish line for crows sometimes
            vel = np.gradient(base, 1 / fps, axis=0); fw = vel[F // 2] * [1, 1, 0]; fw = fw / (np.linalg.norm(fw) + 1e-9); lt = np.array([-fw[1], fw[0], 0])
            sp = span0 * (rng.uniform(2, 5) if bt == "small_bird" else rng.uniform(3, 8)); offs = [np.zeros(3)]
            while len(offs) < n:
                q = rng.normal(0, sp * n ** (1 / 3) * 0.6, 3) * [1, 1, 0.4]
                if all(np.linalg.norm(q - o) > 0.8 * sp for o in offs): offs.append(q)
            Ps = []
            for k in range(n):
                jit = rng.normal(0, 0.25 * sp, 3) * [1, 1, 0.5]; w2 = rng.uniform(0.3, 1.0); ph2 = rng.uniform(0, 6.28)
                Ps.append(base + offs[k][None] + jit[None] * np.sin(w2 * t + ph2)[:, None])
            if all(path_ok(P) for P in Ps): placed = Ps; break
        if placed is None: continue
        flock_id += 1; left[model] -= n
        if bt == "hawk": n_hawk_max -= 1
        for P in placed:
            V = np.gradient(P, 1 / fps, axis=0); Acc = np.gradient(V, 1 / fps, axis=0); hz = float(rng.uniform(*B["hz"]))
            env = flap_envelope(bt, F, fps, rng); phase = (rng.uniform(0, 1) + hz * t) % 1.0
            items.append(dict(cls="bird", type=bt, model=model, behaviour=beh, flock=flock_id, flock_size=n, span_m=round(span0 * float(rng.uniform(0.95, 1.05)), 3), scale=None,
                              colors=[] if baked(model) else B["cols"][0], pos=P, quat=attitude(V, Acc, 0.8, 45 if bt == "hawk" else 35),
                              anim={"phase": phase, "env": env}, flap_hz=round(hz, 2), glide=bool(env.min() < 0.5),
                              altitude_agl_m=round(float(P[:, 2].mean()), 1), speed_mps=round(float(np.linalg.norm(V, axis=1).mean()), 1),
                              min_drone_sep_m=None if DR is None else round(sep(P), 1)))

def plan(level, view, cam0, W, H, F, fps, rng, trees_xyh, tmax_ground, drones=None):
    """Distractor plan for one sequence. Returns list of dicts (one per distractor) with per-frame pos (F,3), quat (F,4), anim (dict of (F,) arrays), scale, colours.
    drones: (F,N,3) drone positions; birds keep BIRD_SEP_M from every drone in every frame (a bird group that cannot is re-placed or dropped)."""
    t = np.arange(F) / fps; T = F / fps; items = []
    if level == "none": return items
    def pick_uv(margin=0.1): return rng.uniform(margin * W, (1 - margin) * W), rng.uniform(margin * H, (1 - margin) * H)
    def aerial_point(alt_rng, dmax, margin=0.12):
        """a point at a realistic altitude (flat ground: z = AGL) that cam0 sees at mid-flight: pick a pixel, go along its ray to the
        altitude; keep it if the slant range is <= dmax, else try a higher pixel row (at most 60 tries; then the top row anyway)."""
        C = np.asarray(cam0["C"], float)
        for k in range(60):
            u, v = pick_uv(margin)
            if k >= 30: v = margin * H                                      # top row: the steepest ray of the image
            d = R_T(u, v); alt = float(rng.uniform(*alt_rng))
            if d[2] > 1e-3 and (alt - C[2]) / d[2] <= dmax: D = (alt - C[2]) / d[2]; return C + d * D, alt, float(D)
        D = (alt - C[2]) / max(d[2], 1e-3); return C + d * D, alt, float(D)  # camera looks level / down: far away (tiny or out of view)
    def R_T(u, v): return unit(cam0["R"].T @ np.linalg.solve(cam0["K"], np.array([u, v, 1.0])))
    def aerial_path(Pm, spd, tm, turn_dps, vz):
        """constant speed, heading turning at turn_dps (0 = straight; gentle bank), small climb / descent vz m/s; passes Pm at tm."""
        h0 = rng.uniform(0, 2 * math.pi); w = math.radians(turn_dps); tt = t - tm; h = h0 + w * tt
        if abs(w) < 1e-6: xy = np.c_[np.cos(h0) * spd * tt, np.sin(h0) * spd * tt]
        else: xy = np.c_[spd / w * (np.sin(h) - math.sin(h0)), -spd / w * (np.cos(h) - math.cos(h0))]
        return Pm + np.c_[xy, vz * tt], h0
    birds_plan(items, level, view, cam0, W, H, F, fps, rng, trees_xyh, tmax_ground, drones, t, T, pick_uv, R_T)
    # small planes / helicopters (not in down views: the camera looks at the ground)
    if view != "down":
        n_pl = int(rng.random() < (0.5 if level == "few" else 0.85)); n_he = int(rng.random() < (0.45 if level == "few" else 0.8))
        if level == "few" and n_pl + n_he == 0 and rng.random() < 0.5: n_pl = 1
        for k in range(n_pl):     # small plane: 300-1500 m AGL, 50-75 m/s, straight or a gentle bank (<= 3 deg/s, standard rate)
            Pm, alt, D = aerial_point(PLANE_ALT, PLANE_RANGE)
            spd = float(rng.uniform(*PLANE_SPEED)); tm = float(rng.uniform(0.2, 0.8) * T)
            P, hd = aerial_path(Pm, spd, tm, float(np.clip(rng.normal(0, 1.0), -3, 3)) if rng.random() < 0.5 else 0.0, rng.normal(0, 0.6))
            V = np.gradient(P, 1 / fps, axis=0); Acc = np.gradient(V, 1 / fps, axis=0); cols = PLANE_COLS[int(rng.integers(len(PLANE_COLS)))]
            step = float(rng.uniform(27, 80)) * rng.choice([-1, 1]); ph = rng.uniform(0, 360)
            items.append(dict(cls="plane", type="small_plane", span_m=10.8, scale=1.0, colors=cols, pos=P, quat=attitude(V, Acc, 1.0, 30), anim={"prop": (ph + step * np.arange(F)) % 360},
                              altitude_agl_m=round(alt, 1), slant_range_m=round(D, 1), speed_mps=round(spd, 1)))
        for k in range(n_he):     # light helicopter: 150-300 m AGL, cruising 30-60 m/s (15 %: slow / hovering 0-5 m/s), straight or gentle turn
            Pm, alt, D = aerial_point(HELI_ALT, HELI_RANGE)
            spd = float(rng.uniform(0, 5) if rng.random() < 0.15 else rng.uniform(*HELI_SPEED)); tm = float(rng.uniform(0.2, 0.8) * T)
            P, hd = aerial_path(Pm, spd, tm, float(np.clip(rng.normal(0, 1.2), -3, 3)) if rng.random() < 0.5 else 0.0, rng.normal(0, 0.4))
            P = P + rng.normal(0, 0.3, 3)[None] * np.sin(0.8 * t + rng.uniform(0, 6))[:, None]
            V = np.gradient(P, 1 / fps, axis=0); Acc = np.gradient(V, 1 / fps, axis=0); q = attitude(V, Acc, 0.8, 20, fixed_yaw=float(hd) if spd < 5 else None)
            # helicopters fly nose-down a few degrees
            nd = math.radians(min(8.0, 0.15 * spd)); qn = np.array([math.cos(nd / 2), 0, math.sin(nd / 2), 0])
            q = np.array([qmul(a, qn) for a in q]); cols = HELI_COLS[int(rng.integers(len(HELI_COLS)))]
            step = float(rng.uniform(23, 77)) * rng.choice([-1, 1]); ph = rng.uniform(0, 360)
            items.append(dict(cls="helicopter", type="light_helicopter", span_m=10.6, scale=1.0, colors=cols, pos=P, quat=q,
                              anim={"rotor": (ph + step * np.arange(F)) % 360, "trotor": (ph * 1.7 + 2.3 * step * np.arange(F)) % 360},
                              altitude_agl_m=round(alt, 1), slant_range_m=round(D, 1), speed_mps=round(spd, 1)))
    return items

def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

def apply_frame(models, items, f):
    for M, it in zip(models, items):
        M.set(it["pos"][f], it["quat"][f], it["span_m"] if it["cls"] == "bird" else 1.0)
        if it["cls"] == "bird":
            ph, env = float(it["anim"]["phase"][f]), float(it["anim"]["env"][f])
            if M.mesh is not None:      # blend the two neighbouring wing-beat poses, then towards the glide pose
                B = M.pose; K = len(B["P"]); x = ph * K; k0 = int(x) % K; k1 = (k0 + 1) % K; a = x - int(x); gk = B["glide"]
                P = env * ((1 - a) * B["P"][k0] + a * B["P"][k1]) + (1 - env) * B["P"][gk]
                N = env * ((1 - a) * B["N"][k0] + a * B["N"][k1]) + (1 - env) * B["N"][gk]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
                M.pts.Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32))); M.nrm.Set(Vt.Vec3fArray.FromNumpy(N.astype(np.float32)))
            else:
                ang = 40.0 * env * math.sin(2 * math.pi * ph) + 8.0
                for side in ("L", "R"):
                    op, s = M.anim[f"sh_{side}"]; op.Set(float(s * ang)); op2, s2 = M.anim[f"el_{side}"]; op2.Set(float(s2 * (0.5 * ang - 4.0)))
        else:
            for k, arr in it["anim"].items(): M.anim[k][0].Set(float(arr[f]))
