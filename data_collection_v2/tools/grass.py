"""Meadow grass, wildflowers, forest-floor undergrowth and edge shrubs for the forest-field scene. Scene only: not labelled,
but they occlude like any scene object (occluded_by = 0).

Assets (all real models, no primitives):
  NVIDIA Omniverse vegetation (assets/grass/, cm units): Grass_Short_A/B/C, Fountain_Grass_Short, Prairie_Dropseed, Switchgrass, Lupin,
      Privet, Rhododendron, Japanese_Painted_Fern, leaf-litter clusters (fallcluster1, oakfall1, maplefall1), rock_small_01/04/07.
  Poly Haven CC0 models (assets/ph_models/, metres): grass_medium_01 / _02 (+ dry-tint variants), dandelion_01, shrub_sorrel_01,
      weed_plant_02, nettle_plant, fern_02, moss_01, dead_tree_trunk (logs), tree_stump_01, dry_branches_medium_01, shrub_02, shrub_03,
      fir_sapling, pine_sapling_small. Each Poly Haven file holds several variants side by side; every variant is its own prototype.

Meadow (short wild meadow, ankle to shin, no lawn, no shrubs or tall grass out in the field): placed per sequence only where a
camera can see the ground (union of the camera frusta) in distance bands (0-12 m every 0.13 m, 12-40 m every 0.22 m, 40-120 m every
0.45 m, 120-260 m every 0.9 m; beyond: the PBR ground). Dense and continuous: NVIDIA short-grass patches mixed with Poly Haven grass
clumps near their native size (0.1-0.45 m, log-normal height jitter so the top is uneven), green and dry-tint variants following the
dryness map (dandelion_01 / weed_plant_02 / shrub_sorrel_01 render black leaves in RTX, so they are not used); only rare small weedy-dirt spots (assets/park/meadow_maps.npz). Along the dirt path the
grass thins and shortens over 1.2 m onto a weedy-dirt shoulder (no hard cut). Slightly taller right at the tree line.
Into the forest the field grass fades out between 5 and 15 m behind the edge; deeper in only sparse grass in canopy gaps.
Wind: every meadow clump is tilted about its base each frame (travelling gust wave + flutter).
Materials: the Poly Haven files ship Blender-exported materials (UsdPreviewSurface + MaterialX, 16-bit alpha PNGs; some only MaterialX).
Under path tracing these came out as RTX's red error material (red blades in the meadow, red leaves on the forest floor). With
PH_MATERIAL=omnipbr (default) every Poly Haven prototype is rebound to an OmniPBR material made from the same diffuse map, with the alpha
map packed into an 8-bit RGBA copy (assets/ph_models/<id>/textures/omnipbr/, made once) as a 0.5 cutout. PH_MATERIAL=native: as shipped.
MEADOW_DRY (0.6): share of the dryness map that turns into dry-tint clumps (was 0.85; lower = greener meadow).
Forest floor (within 70 m of a camera): ferns, moss, leaf litter, dry branches, small shrubs, saplings, logs, stumps, rocks,
on top of the leaf-litter / moss ground texture; plus the edge shrubs of park_layout.json (Privet / Switchgrass).
Clearance: no undergrowth item inside the central cone (half-angle 0.5 x half the horizontal FOV) between a camera and the drone volume,
none within 0.8 m of a camera, none on a drone flight path (so foreground clutter stays at the image edges); no plants on the dirt path
or inside trunks."""
import os, re, math, json, numpy as np
try:
    from pxr import Usd, UsdGeom, UsdShade, Gf, Vt, Sdf
except ImportError: Usd = UsdGeom = UsdShade = Gf = Vt = Sdf = None
PH_MATERIAL = os.environ.get("PH_MATERIAL", "omnipbr"); MEADOW_DRY = float(os.environ.get("MEADOW_DRY", "0.6"))

# distance bands (from the nearest camera that sees the point): (r0, r1, grid spacing m, name). GRASS_PROFILE=max (default, Vector
# machines): denser and out to 450 m (the far tree line); GRASS_PROFILE=preview: lighter, to 260 m (12 GB GPU check images).
BANDS_MAX = [(0.0, 15.0, 0.10, "near"), (15.0, 50.0, 0.17, "mid"), (50.0, 150.0, 0.34, "far"), (150.0, 450.0, 0.70, "vfar")]
BANDS_PREVIEW = [(0.0, 12.0, 0.13, "near"), (12.0, 40.0, 0.22, "mid"), (40.0, 120.0, 0.45, "far"), (120.0, 260.0, 0.9, "vfar")]
BANDS = BANDS_PREVIEW if os.environ.get("GRASS_PROFILE", "max") == "preview" else BANDS_MAX
FOREST_R, FOREST_S = 70.0, 1.0
# short wild meadow (ankle to shin): name -> (weights near / mid / far / vfar, height range m, xy-scale mode)
#   "nvz": NVIDIA short-grass patch, z stretched to the height; "u": Poly Haven clump scaled about its native size (0.15-0.3 m wide)
# no shrubs, no tall grasses in the open field (those are only in the thin band at the tree line and in the forest)
MEADOW = {   # NVIDIA short-grass patches (kept small near the camera so their edges do not read as slabs) + Poly Haven clumps
    "nv:Grass_Short_B": ((0.16, 0.20, 0.34, 0.45), (0.16, 0.36), "nvz"),
    "nv:Grass_Short_C": ((0.16, 0.12, 0.0, 0.0), (0.14, 0.30), "nvz"),
    "nv:Grass_Short_A": ((0.0, 0.0, 0.26, 0.45), (0.16, 0.34), "nvz"),
    "ph:grass_medium_01:tall": ((0.18, 0.16, 0.12, 0.0), (0.22, 0.46), "u"),
    "ph:grass_medium_01:mid": ((0.16, 0.14, 0.08, 0.0), (0.15, 0.32), "u"),
    "ph:grass_medium_01:small": ((0.08, 0.05, 0.0, 0.0), (0.10, 0.22), "u"),
    "ph:grass_medium_02": ((0.18, 0.22, 0.20, 0.10), (0.18, 0.42), "u"),
}
NVZ_XY = {"nv:Grass_Short_B": (0.5, 0.9)}   # xy scale range near the camera (default 0.9-1.6; x1.6 beyond 40 m)
DRYABLE = {"grass_medium_01", "grass_medium_02", "nettle_plant"}
# forest floor: name -> (probability per 1 m cell, height range m, min depth into the forest m, max depth)
FLOOR = {
    "ph:fern_02": (0.22, (0.35, 0.8), 2, 1e9), "nv:Japanese_Painted_Fern": (0.08, (0.3, 0.6), 3, 1e9),
    "ph:moss_01": (0.12, (0.08, 0.2), 6, 1e9), "nv:fallcluster1": (0.05, None, 1, 1e9), "nv:oakfall1": (0.04, None, 1, 1e9), "nv:maplefall1": (0.03, None, 1, 1e9),
    "ph:dry_branches_medium_01": (0.04, None, 2, 1e9), "ph:shrub_02": (0.012, (0.8, 1.6), 3, 1e9), "ph:shrub_03": (0.02, (0.3, 0.6), 2, 1e9),
    "nv:Rhododendron": (0.008, (1.0, 1.8), 6, 1e9), "nv:Privet": (0.006, (0.8, 1.6), 3, 60),
    "ph:fir_sapling": (0.008, (0.8, 2.2), 4, 1e9), "ph:pine_sapling_small": (0.007, (0.8, 2.0), 4, 1e9),
    "ph:dead_tree_trunk": (0.004, None, 6, 1e9), "ph:tree_stump_01": (0.003, None, 4, 1e9),
    "nv:rock_small_01": (0.002, None, 3, 1e9), "nv:rock_small_04": (0.002, None, 3, 1e9), "nv:rock_small_07": (0.002, None, 3, 1e9),
    "ph:nettle_plant:tall": (0.02, (0.4, 0.9), 2, 20),
}
SCALE_RANGE = {"ph:dead_tree_trunk": (1.2, 2.2), "ph:tree_stump_01": (0.8, 1.4), "ph:dry_branches_medium_01": (1.0, 2.0),
               "nv:fallcluster1": (2.0, 4.0), "nv:oakfall1": (2.0, 4.0), "nv:maplefall1": (2.0, 4.0), "nv:rock_small_01": (1.0, 3.0), "nv:rock_small_04": (1.0, 3.0), "nv:rock_small_07": (1.0, 3.0)}

def _np(a, T, dt=np.float32):
    a = np.ascontiguousarray(a, dt); return T.FromNumpy(a) if hasattr(T, "FromNumpy") else T([tuple(map(float, x)) for x in a])
def _quath(w, x, y, z):
    q = np.stack([w, x, y, z], 1)
    try: return Vt.QuathArray.FromNumpy(np.ascontiguousarray(q, np.float16))
    except Exception: return Vt.QuathArray([Gf.Quath(float(a), float(b), float(c), float(d)) for a, b, c, d in q])

class Raster:
    """boolean raster (0.25 m) of keep-out discs: the dirt paths (+15 cm) and the tree trunks."""
    def __init__(self, half=450.0, res=0.25):
        self.half, self.res = half, res; self.n = int(2 * half / res); self.m = np.zeros((self.n, self.n), bool); self.pts = []; self._pd = None
    def disc(self, x, y, r):
        k = int(math.ceil(r / self.res)); j, i = int((x + self.half) / self.res), int((y + self.half) / self.res)
        if not (k <= i < self.n - k and k <= j < self.n - k): return
        oy, ox = np.mgrid[-k:k + 1, -k:k + 1]; self.m[i - k:i + k + 1, j - k:j + k + 1] |= np.hypot(ox, oy) * self.res <= r
    def path(self, p):
        P = np.asarray(p["points"], float); r = p["width_m"] / 2                                # no grass on the path; the shoulder beyond it is thinned grass
        self.pts.append(P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 0]])
        for a, b in zip(P[:-1], P[1:]):
            for x, y in np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.2) + 1)): self.disc(x, y, r)
    def path_d(self, X, Y):
        """distance (m) to the nearest path centre line (0.25 m raster, computed once)."""
        if not self.pts: return np.full(len(X), 1e3)
        if self._pd is None:                                    # stamp exact distances within 3 m of the centre line (no cv2 needed)
            self._pd = np.full((self.n, self.n), 3.0, np.float32); k = int(3.0 / self.res); oy, ox = np.mgrid[-k:k + 1, -k:k + 1]
            for P in self.pts:
                for a, b in zip(P[:-1], P[1:]):
                    for x, y in np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.1) + 1)):
                        j, i = int((x + self.half) / self.res), int((y + self.half) / self.res)
                        if not (k <= i < self.n - k and k <= j < self.n - k): continue
                        cx, cy = (j + ox + 0.5) * self.res - self.half, (i + oy + 0.5) * self.res - self.half
                        w = self._pd[i - k:i + k + 1, j - k:j + k + 1]; np.minimum(w, np.hypot(cx - x, cy - y), out=w)
        j = np.clip(((X + self.half) / self.res).astype(int), 0, self.n - 1); i = np.clip(((Y + self.half) / self.res).astype(int), 0, self.n - 1); return self._pd[i, j]
    def __call__(self, X, Y):
        j = np.clip(((X + self.half) / self.res).astype(int), 0, self.n - 1); i = np.clip(((Y + self.half) / self.res).astype(int), 0, self.n - 1); return self.m[i, j]

class Maps:
    """meadow density / dryness / bare maps (0.5 m/px, row 0 = +y); flat defaults if the file is missing."""
    def __init__(self, path):
        self.ok = os.path.exists(path)
        if self.ok:
            z = np.load(path); self.d, self.dry, self.bare = (z[k].astype(np.float32) for k in ("density", "dry", "bare")); self.n = self.d.shape[0]
    def at(self, X, Y):
        if not self.ok: return np.full(len(X), 0.7), np.full(len(X), 0.4), np.zeros(len(X))
        j = np.clip(((X + 450) / 900 * self.n).astype(int), 0, self.n - 1); i = np.clip(((450 - Y) / 900 * self.n).astype(int), 0, self.n - 1)
        return self.d[i, j], self.dry[i, j], self.bare[i, j]

class Vegetation:
    def __init__(self, stage, root_dir, layout, edge_x, field_end, trees_xyh, under_crown=None, seed=3, wind_az_deg=35.0, max_clumps=None):
        self.stage, self.field_end, self.under_crown = stage, field_end, under_crown
        self.gdir = os.path.join(root_dir, "assets", "grass"); self.pdir = os.path.join(root_dir, "assets", "ph_models")
        self.ey = np.asarray(layout["forest_edge"]["y"], float); self.ex = np.asarray(layout["forest_edge"]["x"], float)
        self.maps = Maps(os.path.join(root_dir, "assets", "park", "meadow_maps.npz"))
        self.keep_out = Raster()
        for p in layout.get("paths", []): self.keep_out.path(p)
        self.path_core = min([p["width_m"] / 2 for p in layout.get("paths", [])] or [0.0])
        for tx_, ty_, th_ in np.asarray(trees_xyh, float): self.keep_out.disc(tx_, ty_, 0.25 + 0.02 * th_)
        self.rng = np.random.default_rng(seed); self.n = 0; self.counts = {}; self.max = int(max_clumps or os.environ.get("GRASS_MAX", "1500000"))
        w = math.radians(wind_az_deg); self.wd = np.array([math.cos(w), math.sin(w)]); self._src = {}; self.missing = []
        # prototypes
        self.G = UsdGeom.PointInstancer.Define(stage, "/Root/Grass"); self.U = UsdGeom.PointInstancer.Define(stage, "/Root/Undergrowth")
        self.gp, self.up = [], []          # (key, variant name, dry, native height, half width)
        self._looks, self._srcst = {}, {}  # OmniPBR replacements for the Poly Haven materials
        self.gkeys = {k: self._protos(k, "/Root/Grass/Prototypes", self.gp, dry=True) for k in MEADOW}
        self.ukeys = {k: self._protos(k, "/Root/Undergrowth/Prototypes", self.up) for k in list(FLOOR) + ["nv:Switchgrass#edge", "nv:Privet#edge"]}
        for inst, pl in ((self.G, self.gp), (self.U, self.up)):
            inst.CreatePrototypesRel().SetTargets([Sdf.Path(p[5]) for p in pl])
            for a in ("ProtoIndices", "Positions", "Orientations", "Scales"): getattr(inst, f"Create{a}Attr")([])
        self.layout_ug = layout.get("undergrowth", []); self.n_under = 0
        if self.missing: print("[grass] missing assets (skipped):", sorted(set(self.missing)))

    def _source(self, f):
        if f not in self._src:
            st = Usd.Stage.Open(f); dp = st.GetDefaultPrim() or st.GetPseudoRoot().GetChildren()[0]; bc = UsdGeom.BBoxCache(0, ["default", "render"])
            kids = {}
            for c in dp.GetChildren():
                r = bc.ComputeWorldBound(c).ComputeAlignedRange()
                if not r.IsEmpty() and c.GetTypeName() in ("Xform", "Mesh", ""): kids[c.GetName()] = (np.array(r.GetMin()), np.array(r.GetMax()))
            r = bc.ComputeWorldBound(dp).ComputeAlignedRange(); self._src[f] = (dp.GetName(), kids, (np.array(r.GetMin()), np.array(r.GetMax())))
        return self._src[f]

    def _protos(self, key, base, plist, dry=False):
        """key 'nv:<name>' (whole file) or 'ph:<id>[:<variant filter>]' (one prototype per variant). Returns prototype indices."""
        src, name = key.split("#")[0].split(":", 1)[0], key.split("#")[0].split(":", 1)[1]; filt = None
        if ":" in name: name, filt = name.split(":", 1)
        out = []
        if src == "nv":
            f = os.path.join(self.gdir, name + ".usd")
            if not os.path.exists(f): self.missing.append(name); return out
            _, _, (lo, hi) = self._source(f); path = f"{base}/{name}{'_e' if '#' in key else ''}"
            pr = self.stage.DefinePrim(path, "Xform"); pr.GetReferences().AddReference(f.replace("\\", "/"))
            out.append(len(plist)); plist.append((key, name, False, float(hi[2] - max(lo[2], 0)), float(max(hi[0] - lo[0], hi[1] - lo[1]) / 2), path))
            return out
        variants = [(name, False)] + ([(name, True)] if dry and name in DRYABLE else [])
        for nm, is_dry in variants:
            f = os.path.join(self.pdir, nm, f"{nm}_dry.usda" if is_dry else f"{nm}_1k.usdc")
            if not os.path.exists(f): self.missing.append(os.path.basename(f)); continue
            dpn, kids, _ = self._source(os.path.join(self.pdir, nm, f"{nm}_1k.usdc"))
            sel = [k for k in kids if (filt is None or k[len(nm) + 1:].startswith(filt)) and "LOD" not in k.replace("LOD0", "")]
            for v in sorted(sel)[:int(os.environ.get("PH_VARIANTS", "4"))]:      # a few variants per model (each prototype compiles its own material copy)
                lo, hi = kids[v]; path = f"{base}/{v}{'_dry' if is_dry else ''}"
                pr = self.stage.DefinePrim(path, "Xform"); off = UsdGeom.Xform.Define(self.stage, path + "/o")     # offset: variant centre -> origin, base -> z 0
                off.AddTranslateOp().Set(Gf.Vec3d(-float(lo[0] + hi[0]) / 2, -float(lo[1] + hi[1]) / 2, -float(lo[2])))
                inner = self.stage.DefinePrim(path + "/o/m", "Xform"); inner.GetReferences().AddReference(f.replace("\\", "/"))
                for k in kids:
                    if k != v: self.stage.OverridePrim(path + "/o/m/" + k).SetActive(False)
                if PH_MATERIAL == "omnipbr": self._rebind(path + "/o/m", nm, is_dry, v)
                out.append(len(plist)); plist.append((key, v, is_dry, float(hi[2] - lo[2]), float(max(hi[0] - lo[0], hi[1] - lo[1]) / 2), path))
        return out

    # ---- Poly Haven materials -> OmniPBR (see the module notes)
    def _rebind(self, root, nm, is_dry, variant):
        """override every material binding inside one Poly Haven variant (referenced at <root>) with an OmniPBR copy."""
        f = os.path.join(self.pdir, nm, f"{nm}_1k.usdc")
        if f not in self._srcst: self._srcst[f] = Usd.Stage.Open(f)
        st = self._srcst[f]; dp = st.GetDefaultPrim() or st.GetPseudoRoot().GetChildren()[0]; top = dp.GetChild(variant)
        if not top: return
        for prim in Usd.PrimRange(top):
            tg = prim.GetRelationship("material:binding").GetTargets() if prim.GetRelationship("material:binding") else []
            if not tg: continue
            look = self._look(st, st.GetPrimAtPath(tg[0]), nm, is_dry, os.path.dirname(f))
            if look is None: continue
            ov = self.stage.OverridePrim(root + "/" + str(prim.GetPath().MakeRelativePath(dp.GetPath())))
            UsdShade.MaterialBindingAPI.Apply(ov).Bind(look)

    @staticmethod
    def _file_of(st, attr, base):
        """texture file feeding a shader input (via its connection), absolute path or None."""
        if not attr: return None
        for c in attr.GetConnections():
            fa = st.GetPrimAtPath(c.GetPrimPath()).GetAttribute("inputs:file"); v = fa.Get() if fa else None
            if v and v.path: return v.resolvedPath or os.path.normpath(os.path.join(base, v.path))
        return None

    def _look(self, st, mprim, nm, is_dry, base):
        if not mprim: return None
        key = f"{nm}_{mprim.GetName()}{'_dry' if is_dry else ''}"
        if key in self._looks: return self._looks[key]
        diff = alpha = None
        for c in (mprim.GetAttribute("outputs:surface").GetConnections() if mprim.GetAttribute("outputs:surface") else []):
            sh = st.GetPrimAtPath(c.GetPrimPath()); diff = self._file_of(st, sh.GetAttribute("inputs:diffuseColor"), base); alpha = self._file_of(st, sh.GetAttribute("inputs:opacity"), base)
        if diff is None or alpha is None:           # MaterialX-only material: pick the maps by name
            fs = [a.Get() for q in Usd.PrimRange(mprim) for a in q.GetAttributes() if a.GetTypeName() == Sdf.ValueTypeNames.Asset and a.Get() and a.Get().path]
            fs = [v.resolvedPath or os.path.normpath(os.path.join(base, v.path)) for v in fs]
            diff = diff or next((x for x in fs if "_diff_" in os.path.basename(x) and "_dry_" not in os.path.basename(x)), None)
            alpha = alpha or next((x for x in fs if "_alpha_" in os.path.basename(x)), None)
        if diff is None: self._looks[key] = None; return None
        if "_mask_" in os.path.basename(diff) and os.path.exists(diff.replace("_mask_", "_diff_")): diff = diff.replace("_mask_", "_diff_")   # fir twigs: export wired the mask
        if is_dry:
            for ext in (".jpg", ".png"):
                cand = re.sub(r"_diff_(\w+)\.\w+$", r"_dry_diff_\1" + ext, diff)
                if cand != diff and os.path.exists(cand): diff = cand; break
        rgba = self._rgba(diff, alpha) if alpha and os.path.exists(alpha) else None
        if not self.stage.GetPrimAtPath("/Root/PHLooks"): self.stage.DefinePrim("/Root/PHLooks", "Scope")
        path = "/Root/PHLooks/" + re.sub(r"[^A-Za-z0-9_]", "_", key)
        mat = UsdShade.Material.Define(self.stage, path); sh = UsdShade.Shader.Define(self.stage, path + "/Shader")
        sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl"); sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        def inp(n, t, v, cs=None):
            a = sh.CreateInput(n, t); a.Set(v)
            if cs: a.GetAttr().SetColorSpace(cs)
        T = Sdf.ValueTypeNames
        inp("diffuse_texture", T.Asset, Sdf.AssetPath(diff.replace("\\", "/")), "sRGB"); inp("reflection_roughness_constant", T.Float, 0.7)
        inp("reflection_roughness_texture_influence", T.Float, 0.0); inp("specular_level", T.Float, 0.25); inp("metallic_constant", T.Float, 0.0)
        if rgba:
            inp("enable_opacity", T.Bool, True); inp("enable_opacity_texture", T.Bool, True); inp("opacity_texture", T.Asset, Sdf.AssetPath(rgba.replace("\\", "/")), "raw")
            inp("opacity_mode", T.Int, 0); inp("opacity_threshold", T.Float, 0.5)            # mono_alpha, hard cutout
        out = sh.CreateOutput("out", T.Token)
        for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")): o.ConnectToSource(out)
        self._looks[key] = mat; return mat

    @staticmethod
    def _rgba(diff, alpha):
        """diffuse RGB + alpha map (8 or 16 bit) -> 8-bit RGBA PNG next to the textures (made once)."""
        out = os.path.join(os.path.dirname(diff), "omnipbr", os.path.splitext(os.path.basename(diff))[0] + "_rgba.png")
        if os.path.exists(out) and os.path.getmtime(out) >= max(os.path.getmtime(diff), os.path.getmtime(alpha)): return out
        from PIL import Image
        d = Image.open(diff).convert("RGB"); am = Image.open(alpha); a = np.asarray(am)
        if a.ndim == 3: a = a[..., -1] if am.mode in ("RGBA", "LA") else a[..., 0]
        a = a.astype(np.float64) / (65535.0 if am.mode.startswith("I") or a.dtype == np.uint16 else 255.0)
        d.putalpha(Image.fromarray(np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8), "L").resize(d.size))
        os.makedirs(os.path.dirname(out), exist_ok=True); tmp = out + ".tmp.png"; d.save(tmp); os.replace(tmp, out); return out

    def _visible(self, P, cams, W, H, near_keep=4.0):
        out = []
        for c in cams:
            e = np.asarray(c["eye"], float); f = np.asarray(c["tgt"], float) - e; f /= np.linalg.norm(f)
            up0 = np.array([0, 0, 1.0]) if abs(f[2]) < 0.995 else np.array([0, 1.0, 0]); r = np.cross(f, up0); r /= np.linalg.norm(r); u = np.cross(r, f)
            D = np.c_[P[:, 0] - e[0], P[:, 1] - e[1], 0.35 - np.full(len(P), e[2])]; z = D @ f
            tx = math.tan(math.radians(c["hfov"]) / 2) * 1.08; ty = tx * H / W
            out.append(((z > 0.05) & (np.abs(D @ r) < tx * z + 0.6) & (np.abs(D @ u) < ty * z + 0.6)) | (np.hypot(D[:, 0], D[:, 1]) < near_keep))
        return out

    def _grid(self, E, r1, s):
        lo = np.min(E, 0) - r1; hi = np.max(E, 0) + r1
        gx = np.arange(math.floor(lo[0] / s), math.ceil(hi[0] / s)) * s; gy = np.arange(math.floor(lo[1] / s), math.ceil(hi[1] / s)) * s
        if len(gx) * len(gy) > 8e6: return np.zeros(0), np.zeros(0)
        X, Y = np.meshgrid(gx, gy); X = X.ravel() + self.rng.uniform(-0.48, 0.48, X.size) * s; Y = Y.ravel() + self.rng.uniform(-0.48, 0.48, Y.size) * s
        k = (np.abs(X) < 448) & (np.abs(Y) < 448); return X[k], Y[k]

    def _pick(self, pidx, n):
        return np.asarray(pidx)[self.rng.integers(0, len(pidx), n)] if len(pidx) else np.full(n, -1)

    def place(self, cams, W, H, seed=None, drones=None):
        """cams: dicts with eye, tgt, hfov and optionally aim (drone volume centre). drones: (F, N, 3) positions or None."""
        if seed is not None: self.rng = np.random.default_rng([int(seed), 77])
        E = [np.asarray(c["eye"], float)[:2] for c in cams]; self.counts = {}
        # ---- meadow
        P_, I_, S_ = [], [], []
        for bi, (r0, r1, s, nm) in enumerate(BANDS):
            X, Y = self._grid(E, r1, s)
            if not len(X): continue
            ex = np.interp(Y, self.ey, self.ex); dep = X - ex; k = (dep < 1e9) & (X > self.field_end + 3.0); X, Y, ex, dep = X[k], Y[k], ex[k], dep[k]
            vis = self._visible(np.c_[X, Y], cams, W, H); dmin = np.full(len(X), np.inf)
            for e, v in zip(E, vis): dmin = np.where(v, np.minimum(dmin, np.hypot(X - e[0], Y - e[1])), dmin)
            dens, dry, bare = self.maps.at(X, Y)
            pf = np.where(dep < 5, 1.0, np.where(dep < 15, (15 - dep) / 10, 0.0))      # field grass fades out 5-15 m into the forest
            if self.under_crown is not None:
                deep = dep >= 15
                if deep.any(): gap = ~self.under_crown(X[deep], Y[deep]); pf[deep] = np.where(gap, 0.25, 0.0)   # sparse grass in canopy gaps
            pd = self.keep_out.path_d(X, Y); pr_ = np.clip((pd - self.path_core) / 1.2, 0.08, 1.0)          # path shoulder: grass thins and shortens over 1.2 m
            pf = pf * np.where(dep < 0, (0.82 + 0.18 * np.clip(dens, 0, 1)) * (1 - bare), np.clip(dens, 0.3, 1) * 0.8) * pr_   # dense continuous meadow
            m = (dmin >= r0) & (dmin < r1) & (self.rng.random(len(X)) < pf) & ~self.keep_out(X, Y)
            X, Y, ex, dep, dens, dry, pr_ = X[m], Y[m], ex[m], dep[m], dens[m], dry[m], pr_[m]; n = len(X)
            if not n: self.counts[f"{int(r0)}-{int(r1)}m"] = 0; continue
            edge = np.clip(1.0 - np.abs(dep) / 6.0, 0, 1) * (dep < 2)                  # a little taller right at the tree line
            keys = list(MEADOW); w = np.array([MEADOW[k][0][bi] for k in keys]); w = w / w.sum(); ki = self.rng.choice(len(keys), n, p=w)
            I = np.full(n, -1); S = np.zeros((n, 3))
            for j, key in enumerate(keys):
                sel = np.nonzero(ki == j)[0]
                if not len(sel): continue
                pidx = self.gkeys.get(key, [])
                if not pidx: continue
                drys = [p for p in pidx if self.gp[p][2]]; wets = [p for p in pidx if not self.gp[p][2]]
                use_dry = (self.rng.random(len(sel)) < MEADOW_DRY * dry[sel]) & (len(drys) > 0)
                I[sel] = np.where(use_dry, self._pick(drys, len(sel)) if drys else -1, self._pick(wets or pidx, len(sel)))
                lo_h, hi_h = MEADOW[key][1]; u = np.clip(0.55 * dens[sel] + 0.45 * self.rng.random(len(sel)), 0, 1)
                h = (lo_h + (hi_h - lo_h) * u) * (1 + 0.25 * edge[sel]) * (0.35 + 0.65 * pr_[sel]) * np.exp(self.rng.normal(0, 0.12, len(sel)))   # uneven heights
                nh = np.array([self.gp[p][3] for p in I[sel]])
                if MEADOW[key][2] == "nvz":
                    xa, xb = NVZ_XY.get(key, (0.9, 1.6)) if bi < 2 else (0.9, 1.6)
                    sxy = self.rng.uniform(xa, xb, len(sel)) * (1.0 if bi < 2 else 1.6) / 100.0; S[sel] = np.c_[sxy, sxy, h / nh]
                else:
                    sc = h / nh * self.rng.uniform(1.0, 1.45, len(sel)); S[sel] = np.c_[sc, sc, h / nh]          # a bit wider: fuller clumps
            ok = I >= 0; self.counts[f"{int(r0)}-{int(r1)}m"] = int(ok.sum())
            P_.append(np.c_[X, Y, np.zeros(n)][ok]); I_.append(I[ok]); S_.append(S[ok])
        P = np.vstack(P_) if P_ else np.zeros((0, 3)); I = np.concatenate(I_) if I_ else np.zeros(0, int); S = np.vstack(S_) if S_ else np.zeros((0, 3))
        if len(P) > self.max: k = np.sort(self.rng.choice(len(P), self.max, replace=False)); P, I, S = P[k], I[k], S[k]
        self.P, self.I, self.S, self.n = P, I, S, len(P); self.yaw = self.rng.uniform(0, 2 * math.pi, self.n); self.ph = self.rng.uniform(0, 0.8, self.n)
        self.hgt = S[:, 2] * np.array([self.gp[i][3] for i in I]) if len(I) else np.zeros(0)
        self.G.GetProtoIndicesAttr().Set(_np(I, Vt.IntArray, np.int32)); self.G.GetPositionsAttr().Set(_np(P, Vt.Vec3fArray)); self.G.GetScalesAttr().Set(_np(S, Vt.Vec3fArray))
        self.set_time(0.0)
        # ---- forest floor + edge shrubs (static)
        X, Y = self._grid(E, FOREST_R, FOREST_S); ex = np.interp(Y, self.ey, self.ex); dep = X - ex
        vis = self._visible(np.c_[X, Y], cams, W, H, near_keep=6.0); near = np.zeros(len(X), bool)
        for e, v in zip(E, vis): near |= v & (np.hypot(X - e[0], Y - e[1]) < FOREST_R)
        k = near & (dep > 0) & ~self.keep_out(X, Y); X, Y, dep = X[k], Y[k], dep[k]
        UP, UI, US, UY, UH = [], [], [], [], []; keys = list(FLOOR); pr = np.array([FLOOR[q][0] for q in keys])
        u = self.rng.random(len(X)) * max(1.0, pr.sum()); cum = np.cumsum(pr); ki = np.searchsorted(cum, u)
        for j, key in enumerate(keys):
            sel = np.nonzero((ki == j) & (dep >= FLOOR[key][2]) & (dep < FLOOR[key][3]))[0]; pidx = self.ukeys.get(key, [])
            if not len(sel) or not pidx: continue
            ii = self._pick(pidx, len(sel)); nh = np.array([self.up[p][3] for p in ii])
            if FLOOR[key][1] is not None: h = self.rng.uniform(*FLOOR[key][1], len(sel)); sc = h / nh
            else: a, b = SCALE_RANGE.get(key, (0.9, 1.3)); sc = self.rng.uniform(a, b, len(sel)) * (0.01 if key.startswith("nv:") else 1.0); h = sc * nh
            UP.append(np.c_[X[sel], Y[sel], np.zeros(len(sel))]); UI.append(ii); US.append(sc); UH.append(h)
        for ug in self.layout_ug:     # edge shrubs from the layout (all of them; cheap)
            key = f"nv:{ug['kind']}#edge"; pidx = self.ukeys.get(key, [])
            if not pidx: continue
            p = pidx[0]; UP.append(np.array([[ug["x"], ug["y"], 0.0]])); UI.append(np.array([p])); US.append(np.array([ug["height_m"] / self.up[p][3]])); UH.append(np.array([ug["height_m"]]))
        if UP:
            UP = np.vstack(UP); UI = np.concatenate(UI); US = np.concatenate(US); UH = np.concatenate(UH)
            keep = self._clear(UP, UH, np.array([self.up[i][4] for i in UI]) * US, cams, drones)
            UP, UI, US, UH = UP[keep], UI[keep], US[keep], UH[keep]
        else: UP, UI, US, UH = np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), np.zeros(0)
        self.n_under = len(UP); yw = self.rng.uniform(0, 2 * math.pi, self.n_under)
        self.counts["undergrowth"] = int(self.n_under); self.counts["undergrowth_kinds"] = {}
        for i in UI: nm_ = self.up[i][0].split("#")[0]; self.counts["undergrowth_kinds"][nm_] = self.counts["undergrowth_kinds"].get(nm_, 0) + 1
        self.U.GetProtoIndicesAttr().Set(_np(UI, Vt.IntArray, np.int32)); self.U.GetPositionsAttr().Set(_np(UP, Vt.Vec3fArray))
        self.U.GetScalesAttr().Set(_np(np.repeat(US[:, None], 3, 1), Vt.Vec3fArray)); self.U.GetOrientationsAttr().Set(_quath(np.cos(yw / 2), 0 * yw, 0 * yw, np.sin(yw / 2)))
        return self.n

    def _clear(self, P, h, rad, cams, drones):
        """drop undergrowth inside the central camera -> drone-volume cone, next to a camera, or on a drone flight path."""
        keep = np.ones(len(P), bool)
        for c in cams:
            e = np.asarray(c["eye"], float); a = np.asarray(c.get("aim", c["tgt"]), float); v = a - e; L = np.linalg.norm(v); v /= L
            half = math.radians(0.5 * c["hfov"] / 2)
            for fz in (0.4, 0.9):
                Wp = np.c_[P[:, 0] - e[0], P[:, 1] - e[1], fz * h - e[2]]; along = Wp @ v; dist = np.linalg.norm(Wp, axis=1) + 1e-6
                ang = np.arccos(np.clip(along / dist, -1, 1)); lat = np.sqrt(np.maximum(dist ** 2 - along ** 2, 0))
                keep &= ~((along > 0) & (along < L) & ((ang < half) | (lat < rad * 0.5) & (ang < 2 * half)))
            keep &= np.hypot(P[:, 0] - e[0], P[:, 1] - e[1]) > 0.8 + rad * 0.5
        if drones is not None and len(drones):
            D = np.asarray(drones, float)[::3].reshape(-1, 3); D = D[D[:, 2] < 6.0]
            if len(D):
                for j0 in range(0, len(P), 2000):
                    Pj = P[j0:j0 + 2000]; d = np.hypot(Pj[:, None, 0] - D[None, :, 0], Pj[:, None, 1] - D[None, :, 1])
                    hit = (d < 0.6 + rad[j0:j0 + 2000, None]) & (D[None, :, 2] < h[j0:j0 + 2000, None] + 0.6); keep[j0:j0 + 2000] &= ~hit.any(1)
        return keep

    def set_time(self, t):
        if not self.n: self.G.GetOrientationsAttr().Set(Vt.QuathArray()); return
        u = self.P[:, :2] @ self.wd
        gust = 0.5 + 0.5 * np.sin(2 * math.pi * (u / 7.0 - 0.55 * t) + self.ph)                       # gust wave travelling downwind (~3.9 m/s)
        flutter = np.sin(2 * math.pi * 1.7 * t + 9.0 * self.ph + u)
        th = np.radians((2.5 + 9.0 * gust + 1.5 * flutter) * np.clip(0.6 + 0.8 * self.hgt, 0.6, 1.4)); ax, ay = -self.wd[1], self.wd[0]
        c1, s1 = np.cos(th / 2), np.sin(th / 2); c2, s2 = np.cos(self.yaw / 2), np.sin(self.yaw / 2)
        self.G.GetOrientationsAttr().Set(_quath(c1 * c2, c2 * ax * s1 + ay * s1 * s2, c2 * ay * s1 - ax * s1 * s2, c1 * s2))
