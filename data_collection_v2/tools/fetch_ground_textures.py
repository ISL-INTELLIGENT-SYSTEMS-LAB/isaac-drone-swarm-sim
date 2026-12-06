"""Download the CC0 Poly Haven ground scans used by the ground material (tools/ground_mdl.py) into assets/ground/.
Each layer: albedo (diff), OpenGL normal (nor), roughness (rough) and height (disp) as JPG.
Usage: python tools/fetch_ground_textures.py [2k|4k]   (2k default; 4k for the best close-up detail on a large GPU)
Licence: all Poly Haven assets are CC0 (https://polyhaven.com/license); assets/ground/SOURCES.json lists every file and its URL."""
import os, sys, json, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "assets", "ground"); os.makedirs(OUT, exist_ok=True)
RES = sys.argv[1] if len(sys.argv) > 1 else "2k"
LAYERS = ["sparse_grass", "withered_grass", "brown_mud_leaves_01", "forest_ground_04", "forest_leaves_02", "forest_leaves_04"]   # meadow soil, dry thatch, weedy dirt (path shoulder, bare spots), worn path, leaf litter, needles + dry leaves
KINDS = {"diff": "Diffuse", "nor": "nor_gl", "rough": "Rough", "disp": "Displacement"}
UA = {"User-Agent": "fma-dataset-fetch"}
def get(url): return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
src = {}
for a in LAYERS:
    files = json.loads(get(f"https://api.polyhaven.com/files/{a}"))
    for k, key in KINDS.items():
        url = files[key][RES]["jpg"]["url"]; dst = os.path.join(OUT, f"{a}_{k}_{RES}.jpg")
        if not os.path.exists(dst):
            data = get(url); open(dst + ".part", "wb").write(data); os.replace(dst + ".part", dst)
        src[os.path.basename(dst)] = dict(asset=a, url=url, license="CC0 1.0 (Poly Haven)")
        print("ok", os.path.basename(dst), flush=True)
json.dump(src, open(os.path.join(OUT, f"SOURCES_{RES}.json"), "w"), indent=1)
