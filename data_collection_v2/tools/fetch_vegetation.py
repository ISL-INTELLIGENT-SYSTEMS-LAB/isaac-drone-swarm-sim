"""Downloads the NVIDIA Omniverse vegetation assets used by the forest-field scene, following every USD / MDL dependency.
  Trees/<species>.usd + materials  -> assets/trees/   (13 species used by tools/trees_nc.py, plus Douglas_Fir / Eastern_Hemlock for older layouts)
  Shrub/, Plant_Tropical/, Debris/, Rocks/ (+ materials) -> assets/grass/   (meadow grasses, Lupin, shrubs, fern, leaf litter, rocks)
Run with the Isaac Sim Python (needs pxr). Files that already exist are kept. Licence: NVIDIA Omniverse / Isaac Sim asset terms.
Privet.usd refers to ../Trees/materials/bark3.mdl: on Linux (case-sensitive) a link assets/Trees -> trees is created."""
import os, re, sys, urllib.request
from pxr import UsdUtils
B = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A = os.path.join(ROOT, "assets")
MAP = {"Trees": "trees"}          # everything else (Shrub, Plant_Tropical, Debris, Rocks) -> assets/grass
TREES = ["Yellow_Pine", "Red_Cedar", "Black_Oak", "Red_Oak", "Shumard_Oak", "Scarlet_Oak", "Red_Maple", "Sugar_Maple", "American_Beech",
         "Sycamore", "White_Ash", "Red_Ash", "Fraxinus", "Douglas_Fir", "Eastern_Hemlock"]
SHRUBS = ["Shrub/" + n for n in ("Grass_Short_A", "Grass_Short_B", "Grass_Short_C", "Privet", "Switchgrass", "Fountain_Grass_Short", "Prairie_Dropseed", "Lupin", "Rhododendron")] + \
         ["Plant_Tropical/Japanese_Painted_Fern", "Debris/fallcluster1", "Debris/oakfall1", "Debris/maplefall1"] + [f"Rocks/rock_small_{i:02d}" for i in (1, 4, 7)]
done, fail = set(), []
def local(rel): top, rest = rel.split("/", 1); return os.path.join(A, MAP.get(top, "grass"), *rest.split("/"))
def get(rel):
    if rel in done: return
    done.add(rel); dst = local(rel)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try: urllib.request.urlretrieve(B + rel, dst + ".part"); os.replace(dst + ".part", dst)
        except Exception as e: fail.append(rel); print("FAIL", rel, e); return
    d = os.path.dirname(rel)
    if rel.endswith((".usd", ".usda", ".usdc")):
        sub, layers, paths = UsdUtils.ExtractExternalReferences(dst)
        for p in list(sub) + list(layers) + list(paths):
            if "://" in p or p.startswith("omniverse:") or os.path.basename(p) in ("OmniPBR.mdl", "OmniSurface.mdl", "OmniGlass.mdl"): continue   # built into Kit
            get(os.path.normpath(os.path.join(d, p[2:] if p.startswith("./") else p)).replace("\\", "/"))
    elif rel.endswith(".mdl"):
        for p in re.findall(r'"([^"]+\.(?:png|jpg|exr|tga|mdl))"', open(dst, errors="ignore").read()):
            if os.path.basename(p) in ("OmniPBR.mdl", "OmniSurface.mdl", "OmniGlass.mdl"): continue
            get(os.path.normpath(os.path.join(d, p[2:] if p.startswith("./") else p)).replace("\\", "/"))
for t in TREES: get(f"Trees/{t}.usd")
for s in SHRUBS: get(s + (".usda" if s.startswith("Rocks/") else ".usd"))
if os.name != "nt" and not os.path.exists(os.path.join(A, "Trees")): os.symlink("trees", os.path.join(A, "Trees"))
print(len(done), "files,", len(fail), "failed")
sys.exit(1 if fail else 0)
