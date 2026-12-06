"""Downloads Poly Haven (CC0) desert models for counting v2 ground cover (USD, 1k textures) into assets/ph_models/<id>/.
Namaqualand collection (Karoo desert, South Africa): quiver trees (aloe 'trees'), dry shrubs, a boulder; plus desert / clean-horizon sky
HDRIs into assets/skies/. Licence: CC0 1.0 (polyhaven.com/license).
Plain Python (urllib). Usage: python tools/fetch_desert_models.py"""
import os, sys, json, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, "assets", "ph_models")
MODELS = ["quiver_tree_01", "quiver_tree_02", "searsia_burchellii", "wild_rooibos_bush", "namaqualand_boulder_02"]
RES = os.environ.get("PH_RES", "1k")
def get(url, dst):
    if os.path.exists(dst): return
    os.makedirs(os.path.dirname(dst), exist_ok=True); req = urllib.request.Request(url, headers={"User-Agent": "counting-v2-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f: f.write(r.read())
    os.replace(dst + ".part", dst)
fail = []; notes = []
for m in MODELS:
    try:
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{m}", headers={"User-Agent": "counting-v2-fetch"}); fl = json.load(urllib.request.urlopen(req, timeout=60))
        u = fl["usd"][RES]["usd"]; get(u["url"], os.path.join(D, m, os.path.basename(u["url"])))
        for rel, inc in u.get("include", {}).items(): get(inc["url"], os.path.join(D, m, *rel.split("/")))
        print("ok", m, flush=True); notes.append(f"- {m}: https://polyhaven.com/a/{m} (CC0 1.0, Poly Haven)")
    except Exception as e: fail.append(m); print("FAIL", m, e, flush=True)
# desert / clean-horizon sky HDRIs for the ground-tripod camera (the default NVIDIA 'noon_grass' sky shows a tree belt above the horizon)
HDRIS = ["goegap", "nowhere_road", "aarfontein_dirt_road", "kloofendal_48d_partly_cloudy_puresky"]; SK = os.path.join(ROOT, "assets", "skies"); HRES = os.environ.get("PH_HDRI_RES", "4k")
for h in HDRIS:
    try:
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{h}", headers={"User-Agent": "counting-v2-fetch"}); fl = json.load(urllib.request.urlopen(req, timeout=60))
        u = fl["hdri"][HRES]["hdr"]["url"]; get(u, os.path.join(SK, os.path.basename(u))); print("ok hdri", h, flush=True)
        notes.append(f"- sky {os.path.basename(u)} (assets/skies): https://polyhaven.com/a/{h} (CC0 1.0, Poly Haven)")
    except Exception as e: fail.append(h); print("FAIL", h, e, flush=True)
with open(os.path.join(D, "DESERT_SOURCES.md"), "w") as f:
    f.write("# Desert ground-cover models (counting v2)\nDownloaded by tools/fetch_desert_models.py from Poly Haven, licence CC0 1.0 (https://polyhaven.com/license).\n" + "\n".join(notes) + "\n")
sys.exit(1 if fail else 0)
