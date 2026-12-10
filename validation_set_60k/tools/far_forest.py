"""Distant forest and low hills around the park, so trees (not bare ground) meet the sky at the horizon.
The production scene (gen_fma_v2.py) has a 900 x 900 m textured park and, outside it, a flat untextured plane at z = -3 m out to 20 km.
From the raised cameras (high_far, 45 m) that plane showed as a flat, pale band of bare ground between the tree line and a hard,
perfectly straight edge against the sky. This module adds, without changing gen_fma_v2.py:
  1. a band of real trees just outside the park (~85 m, ~4,150 trees: a 350 m band of ~18,000 crashed Isaac Sim on the 12 GB test GPU) (the park's own tree models, sampled from its forest: same species, sizes, tints),
  2. a forest-canopy surface beyond it out to 20 km: canopy height with crown-scale roughness, rising into low irregular hills
     (up to ~140 m at 8-20 km) so the far silhouette is an uneven wooded ridge line, textured with a procedural canopy albedo
     (tree crowns and gaps, generated at run time, nothing stored in git),
  3. depth-based haze in the post (post_fx.py) then fades the distant forest into the sky colour, as in a real photo.
Config: "far_forest" in config/valset.json. Geometry (heights, texture) is plain numpy and testable offline (python far_forest.py)."""
import math, os
import numpy as np

DEF = dict(enabled=True, park_half_m=450.0, outer_m=20000.0, band_trees_m=[3.0, 85.0], band_dense_m=85.0, band_density=[1 / 78.0, 1 / 78.0],
           canopy_ramp_m=[55.0, 90.0], canopy_h_m=15.0, rough_m=5.0, hill_m=140.0, hill_ramp_m=[1500.0, 8000.0], fine_until_m=3500.0, fine_step_m=12.0,
           tex_tile_m=160.0, tex_px=1024, albedo_scale=0.8, seed=771)


def params(cfg):
    p = dict(DEF); p.update(cfg.get("far_forest", {}) or {}); return p


def axis(half, outer, fine_until=3500.0, fine_step=12.0, grow=1.05, cap=400.0):
    """grid coordinates: +-half exactly, fine spacing (crown-group relief) to half + fine_until, then growing spacing to +-outer
    (nothing inside the park is meshed)."""
    v = [half]; s = fine_step
    while v[-1] < outer:
        v.append(min(outer, v[-1] + s))
        if v[-1] > half + fine_until: s = min(cap, s * grow)
    v = np.array(v); return np.concatenate([-v[::-1], v])


def _waves(rng, n, lam_lo, lam_hi):
    lam = np.exp(rng.uniform(math.log(lam_lo), math.log(lam_hi), n)); th = rng.uniform(0, 2 * math.pi, n)
    k = (2 * math.pi / lam)[:, None] * np.c_[np.cos(th), np.sin(th)]; ph = rng.uniform(0, 2 * math.pi, n); a = (lam / lam_hi) ** 0.8
    return k, ph, a / a.sum()


def heights(X, Y, p):
    """surface height (m) at X, Y outside the park: forest floor (0) under the tree band, then canopy + roughness + hills."""
    rng = np.random.default_rng(int(p["seed"])); d = np.maximum(np.abs(X), np.abs(Y)) - float(p["park_half_m"])
    kr, pr, ar = _waves(rng, 40, 14.0, 110.0); kh, ph, ah = _waves(rng, 18, 1500.0, 9000.0)
    P = np.stack([X, Y], -1)
    rough = sum(a * np.sin(P @ k + f) for k, f, a in zip(kr, pr, ar))                       # crown-group scale, ~ +-1
    rough = np.sign(rough) * np.abs(1.6 * rough) ** 0.7                                     # peaky crown groups, darker hollows
    hill = sum(a * np.abs(np.sin(P @ k + f)) for k, f, a in zip(kh, ph, ah))                # ridgy, 0..~1
    hill = (hill - 0.35) / 0.65
    r0, r1 = p["canopy_ramp_m"]; t = np.clip((d - r0) / (r1 - r0), 0, 1); t = t * t * (3 - 2 * t)
    h0, h1 = p["hill_ramp_m"]; u = np.clip((d - h0) / (h1 - h0), 0, 1); u = u * u * (3 - 2 * u)
    z = t * (float(p["canopy_h_m"]) + float(p["rough_m"]) * rough) + u * float(p["hill_m"]) * np.clip(hill, -0.2, 1.2)
    return np.where(d < r0, 0.0, z)


def mesh(p):
    """points (N,3), face counts, face indices, normals (N,3), st (N,2) of the canopy surface (park interior left open)."""
    a = axis(float(p["park_half_m"]), float(p["outer_m"]), float(p["fine_until_m"]), float(p["fine_step_m"])); X, Y = np.meshgrid(a, a); Z = heights(X, Y, p)
    dzdy, dzdx = np.gradient(Z, a, a); Nn = np.stack([-dzdx, -dzdy, np.ones_like(Z)], -1); Nn /= np.linalg.norm(Nn, axis=-1, keepdims=True)
    n = len(a); I, J = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    h = float(p["park_half_m"]) - 1e-6
    inside = (a[J] >= -h - 1) & (a[J + 1] <= h + 1) & (a[I] >= -h - 1) & (a[I + 1] <= h + 1)
    I, J = I[~inside], J[~inside]; v = I * n + J
    idx = np.stack([v, v + 1, v + n + 1, v + n], -1).reshape(-1)
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3); st = (pts[:, :2] / float(p["tex_tile_m"])).astype(np.float32)
    return pts.astype(np.float32), np.full(len(v), 4, np.int32), idx.astype(np.int32), Nn.reshape(-1, 3).astype(np.float32), st


def canopy_texture(p):
    """seamless tile (uint8 RGB) of a forest canopy seen from far: crowns of mixed greens, dark gaps (albedo ~0.03-0.15)."""
    from scipy.spatial import cKDTree
    S = int(p["tex_px"]); rng = np.random.default_rng(int(p["seed"]) + 1); m_px = S / float(p["tex_tile_m"])
    nC = int((float(p["tex_tile_m"]) ** 2) / 28.0); C = rng.uniform(0, S, (nC, 2)); R = rng.uniform(2.2, 4.8, nC) * m_px
    pal = np.array([[0.050, 0.075, 0.030], [0.062, 0.090, 0.036], [0.040, 0.060, 0.032], [0.075, 0.095, 0.040], [0.034, 0.050, 0.030], [0.085, 0.090, 0.045]])
    col = pal[rng.integers(0, len(pal), nC)] * rng.uniform(0.8, 1.2, (nC, 1)) * float(p.get("albedo_scale", 1.0))
    yy, xx = np.mgrid[0:S, 0:S]; Q = np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]
    tr = cKDTree(C, boxsize=S); dd, ii = tr.query(Q, k=2)
    r = dd[:, 0] / R[ii[:, 0]]; shade = np.clip(1.0 - 0.55 * r ** 2, 0.25, 1.0)
    edge = np.clip((dd[:, 1] - dd[:, 0]) / (0.25 * m_px), 0, 1)          # dark seams between neighbouring crowns
    gap = r > 1.15
    a = col[ii[:, 0]] * (shade * (0.55 + 0.45 * edge))[:, None]
    a[gap] = np.array([0.020, 0.025, 0.016])
    a = a.reshape(S, S, 3); srgb = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def band_trees(trees, p, edge_x=None):
    """tree dicts for the band just outside the park: positions uniform in the band at the park forest's density,
    each a copy of a random park forest tree (species, tint, size), new yaw."""
    rng = np.random.default_rng(int(p["seed"]) + 2); H = float(p["park_half_m"]); b0, b1 = p["band_trees_m"]
    src = [t for t in trees if (edge_x is None or t["x"] > edge_x(t["y"]) + 20.0)]
    bd = float(p.get("band_dense_m", b1)); d0, d1 = p.get("band_density", [1 / 78.0, 1 / 78.0])
    n = int(((2 * (H + bd)) ** 2 - (2 * (H + b0)) ** 2) * d0 + max(0.0, (2 * (H + b1)) ** 2 - (2 * (H + bd)) ** 2) * d1)
    out = []; tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1; x, y = rng.uniform(-(H + b1), H + b1, 2); dd = max(abs(x), abs(y)) - H
        if dd < b0: continue
        if dd > bd and rng.random() > d1 / d0: continue
        t = dict(src[int(rng.integers(len(src)))]); t.update(x=float(x), y=float(y), yaw_deg=float(rng.uniform(0, 360)), lean_deg=0.0); out.append(t)
    return out


def build(stage, cache_dir, p, trees, protos, instancer, idx_of, scale_of, edge_x=None, log=print):
    """author /Root/FarForest (tree band + canopy surface). Returns a small info dict for render_info.json."""
    from pxr import UsdGeom, UsdShade, Sdf, Gf, Vt
    from PIL import Image
    os.makedirs(cache_dir, exist_ok=True); tex = os.path.join(cache_dir, "far_canopy_%d.png" % int(p["seed"]))
    if not os.path.exists(tex): Image.fromarray(canopy_texture(p)).save(tex)
    UsdGeom.Xform.Define(stage, "/Root/FarForest")
    bt = band_trees(trees, p, edge_x); instancer("/Root/FarForest/Trees", bt, protos, idx_of, scale_of)
    pts, fvc, fvi, nrm, st = mesh(p)
    m = UsdGeom.Mesh.Define(stage, "/Root/FarForest/Canopy")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts)); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(fvc)); m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(fvi))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm)); m.SetNormalsInterpolation("vertex"); m.CreateSubdivisionSchemeAttr("none")
    lo, hi = pts.min(0), pts.max(0); m.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex); pv.Set(Vt.Vec2fArray.FromNumpy(st))
    path = "/Root/FarForest/Looks/Canopy"; mat = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    rd = UsdShade.Shader.Define(stage, path + "/st"); rd.CreateIdAttr("UsdPrimvarReader_float2"); rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(stage, path + "/Tex"); tx.CreateIdAttr("UsdUVTexture"); tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex.replace("\\", "/"))
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    for w_ in ("wrapS", "wrapT"): tx.CreateInput(w_, Sdf.ValueTypeNames.Token).Set("repeat")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    info = dict(band_trees=len(bt), canopy_vertices=int(len(pts)), canopy_faces=int(len(fvc)), z_max_m=round(float(hi[2]), 1), texture=os.path.basename(tex),
                params={k: p[k] for k in ("park_half_m", "outer_m", "band_trees_m", "canopy_h_m", "hill_m", "hill_ramp_m")})
    log("VALSET far_forest", info); return info


if __name__ == "__main__":       # offline: mesh / texture stats and a quick look image
    import sys, json
    p = dict(DEF); pts, fvc, fvi, nrm, st = mesh(p); print("vertices", len(pts), "faces", len(fvc), "z", pts[:, 2].min(), pts[:, 2].max())
    t = canopy_texture(p); print("texture", t.shape, t.reshape(-1, 3).mean(0))
    if len(sys.argv) > 1:
        from PIL import Image; Image.fromarray(t).save(sys.argv[1])
