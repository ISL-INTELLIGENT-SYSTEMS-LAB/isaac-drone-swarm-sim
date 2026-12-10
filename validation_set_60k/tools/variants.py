"""Instanceable drone model / colour variants (run inside Isaac Sim, pxr available).

Each variant is a small local USD layer <cache>/valset_variants/<model>_<tint>.usda that references the production model
(common.asset_url: cf2x, quad, ARL lite) and, for a tint, binds one UsdPreviewSurface material to the whole model with
bindingStrength = strongerThanDescendants (instances nested inside the model are switched off in the layer so the binding
reaches every mesh). Physics joints of the robot assets are deactivated in every variant (the drones are posed kinematically;
otherwise PhysX logs 'CreateJoint - no bodies' for each joint of each drone). Every drone references one variant with instanceable = True, so 60k drones share 9 prototypes and
still get their own instance-segmentation id (the drone prim path)."""
import os
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf


def _variant_layer(src_url, out_path, tint):
    src = Usd.Stage.Open(src_url); dp = src.GetDefaultPrim()
    if os.path.exists(out_path): os.remove(out_path)
    lay = Sdf.Layer.CreateNew(out_path); ws = Usd.Stage.Open(lay)
    for k in ("metersPerUnit", "upAxis"):
        if src.HasMetadata(k): ws.SetMetadata(k, src.GetMetadata(k))
    root = ws.DefinePrim(dp.GetPath(), dp.GetTypeName() or "Xform"); root.GetReferences().AddReference(src_url); ws.SetDefaultPrim(root)
    prims = list(Usd.PrimRange(dp, Usd.TraverseInstanceProxies()))
    joints = [str(p.GetPath()) for p in prims if "Joint" in str(p.GetTypeName())]
    for pth in joints: ws.OverridePrim(pth).SetActive(False)
    if tint is None:
        lay.Save(); return dict(meshes=sum(p.IsA(UsdGeom.Gprim) for p in prims), physics_joints_deactivated=len(joints))
    nested = sorted({str(p.GetPath()) for p in prims if p.IsInstance()}, key=len)
    for pth in nested: ws.OverridePrim(pth).SetInstanceable(False)
    mp = str(dp.GetPath()) + "/VS_Tint"; mat = UsdShade.Material.Define(ws, mp); sh = UsdShade.Shader.Define(ws, mp + "/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(x) for x in tint["rgb"]]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(tint["roughness"])); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(tint["metallic"]))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(root).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    lay.Save()
    # check: every mesh of the variant resolves to the tint material
    chk = Usd.Stage.Open(out_path); n = ok = 0
    for p in Usd.PrimRange(chk.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Gprim):
            n += 1; m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            ok += int(bool(m) and str(m.GetPath()).endswith("/VS_Tint"))
    return dict(meshes=n, meshes_bound_to_tint=ok, nested_instances_opened=len(nested), physics_joints_deactivated=len(joints))


def build(cache_dir, models, tints, asset_url, log=print):
    """-> {(model, tint): url}, report. models: ["cf2x", "quad", "arl"]; tints: {"orig": None, name: {rgb, roughness, metallic}}."""
    os.makedirs(os.path.join(cache_dir, "valset_variants"), exist_ok=True); out, rep = {}, {}
    for m in models:
        src = asset_url(m)
        for tn, tint in tints.items():
            p = os.path.join(cache_dir, "valset_variants", f"{m}_{tn}.usda").replace("\\", "/")
            r = _variant_layer(src, p, tint); out[(m, tn)] = p; rep[f"{m}_{tn}"] = dict(url=p, **r)
            log("variant", m, tn, r)
    return out, rep
