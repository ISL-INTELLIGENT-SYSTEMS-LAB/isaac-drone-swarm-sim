"""Downloads the Poly Haven (CC0) plant / ground-cover models used by the meadow and the forest floor (USD, 1k textures) into assets/ph_models/<id>/,
and writes a dry-tint variant for the grass models that ship a dry diffuse map (<id>_dry.usda: same mesh, diffuse -> *_dry_diff_1k.jpg).
Plain Python (urllib) for the download; pxr (Isaac Sim Python) only for the dry variants."""
import os, sys, json, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, "assets", "ph_models")
MODELS = ["grass_medium_01", "grass_medium_02", "dandelion_01", "shrub_sorrel_01", "weed_plant_02", "nettle_plant",
          "fern_02", "moss_01", "dead_tree_trunk", "tree_stump_01", "dry_branches_medium_01", "shrub_02", "shrub_03", "fir_sapling", "pine_sapling_small"]
RES = os.environ.get("PH_RES", "1k")
def get(url, dst):
    if os.path.exists(dst): return
    os.makedirs(os.path.dirname(dst), exist_ok=True); req = urllib.request.Request(url, headers={"User-Agent": "fma-dataset-fetch"})
    with urllib.request.urlopen(req) as r, open(dst + ".part", "wb") as f: f.write(r.read())
    os.replace(dst + ".part", dst)
fail = []
for m in MODELS:
    try:
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{m}", headers={"User-Agent": "fma-dataset-fetch"}); fl = json.load(urllib.request.urlopen(req))
        u = fl["usd"][RES]["usd"]; get(u["url"], os.path.join(D, m, os.path.basename(u["url"])))
        for rel, inc in u.get("include", {}).items(): get(inc["url"], os.path.join(D, m, *rel.split("/")))
        dry = fl.get("dry_diff", {}).get(RES, {}).get("jpg")
        if dry: get(dry["url"], os.path.join(D, m, "textures", os.path.basename(dry["url"])))
        print("ok", m)
    except Exception as e: fail.append(m); print("FAIL", m, e)
try:
    from pxr import Usd, UsdShade, Sdf
    for m in MODELS:
        src = os.path.join(D, m, f"{m}_{RES}.usdc"); dry = os.path.join(D, m, "textures", f"{m}_dry_diff_{RES}.jpg")
        if not (os.path.exists(src) and os.path.exists(dry)): continue
        st = Usd.Stage.CreateNew(os.path.join(D, m, f"{m}_dry.usda")); root = st.OverridePrim("/root")
        st.GetRootLayer().subLayerPaths.append(f"./{m}_{RES}.usdc"); n = 0
        for p in st.Traverse():
            a = p.GetAttribute("inputs:file")
            if a and a.Get() and "_diff_" in str(a.Get().path): a.Set(Sdf.AssetPath(f"./textures/{m}_dry_diff_{RES}.jpg")); n += 1
        dp = st.GetPrimAtPath("/"); st.SetDefaultPrim(next(iter(st.GetPseudoRoot().GetChildren()))); st.GetRootLayer().Save(); print("dry variant", m, n, "textures")
except ImportError: print("no pxr: dry variants skipped")
sys.exit(1 if fail else 0)
