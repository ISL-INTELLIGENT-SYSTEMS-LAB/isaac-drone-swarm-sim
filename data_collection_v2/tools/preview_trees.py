"""Check stills for the tree layout (tools/trees_nc.py): wide establishing views of the field and the forest edge, and the
in-trees tripod cameras of real sequences, under a clear and a cloudy sky (no fog overlay). Not a dataset product.
Run inside gen_fma_v2.py (FMA_SHOWCASE=1, SHOW_SCRIPT=preview_trees.py). Writes SHOW_OUT/*.jpg, contact_sheet.jpg, captions.json."""
from PIL import ImageDraw, ImageFont
SHOW = os.environ.get("SHOW_OUT", os.path.join(ROOT, "showcase")); os.makedirs(SHOW, exist_ok=True)
CAP = []; RTS = int(os.environ.get("SHOW_RT", "8")); A0 = ANN[0]; cam0 = cams[0]; op0 = cam_ops[0]
try: FONT = ImageFont.truetype("arial.ttf", 16)
except Exception:
    try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception: FONT = ImageFont.load_default()

def set_sky(cat, el, az, hdri_i=0, rot=0.0):
    L = dict(clear=(1600, 6000, 450), cloudy=(650, 6500, 600), overcast=(120, 7000, 650), dusk=(900, 3100, 230))[cat]
    lst = SKIES[cat]
    if isinstance(hdri_i, str):
        hi = next((i for i, p in enumerate(lst) if hdri_i in p), 0)
    else: hi = int(hdri_i) % len(lst)
    set_sun(el, az, L[0] * LIGHT_SCALE, L[1]); dome.GetTextureFileAttr().Set(S3 + lst[hi]); dome.GetIntensityAttr().Set(float(L[2] * LIGHT_SCALE)); dome_rot.Set(float(rot)); return lst[hi]
def look(eye, tgt, hfov):
    c = [dict(eye=np.asarray(eye, float), tgt=np.asarray(tgt, float), hfov=hfov)]; set_trees(c)
    if VEG is not None: VEG.place(c, W, H, seed=3)
    f = 20.955 / 2 / math.tan(math.radians(hfov) / 2); cam0.GetFocalLengthAttr().Set(float(f)); op0.Set(look_at_matrix(np.asarray(eye, float), np.asarray(tgt, float), M))
def render(warm=6):
    settle(app, 3)
    for _ in range(warm): app.update(); rep.orchestrator.step(rt_subframes=4)
    app.update(); rep.orchestrator.step(rt_subframes=RTS)
    return np.asarray(A0["rgb"].get_data())[..., :3].astype(np.uint8)
def hide_dx():
    for cl in DXPOOL:
        for M_ in DXPOOL[cl]: M_.show(False)
def place_seq(sp, fr):
    rng = np.random.default_rng(sp["seed"]); N = n_drones(sp, rng)
    rig = design_rig(sp, rng); Pos, grp, ev = design_motion(sp, rig, N, rng); Vel, yaw, pitch = orientations(Pos)
    tsel = rng.choice(list(MIX), size=N, p=list(MIX.values()))
    from common import fit_types
    tsel = fit_types(tsel, by_type); used = {k: 0 for k in by_type}; idx = []
    for k in tsel: idx.append(int(by_type[k][used[k] % len(by_type[k])])); used[k] += 1
    spans = rng.uniform(0.3, 1.0, N); aps = [sample_appearance(rng, CMODE, CSTR, CWEAR) for _ in range(N)]
    pool.set_appearance(idx, aps); qs = [quat_from_euler_deg(0, float(pitch[fr, n]), float(yaw[fr, n])) for n in range(N)]; pool.set(idx, Pos[fr], qs, spans)
    LAST[:] = [idx, Pos[fr], qs, spans]; return rig
LAST = []
def hide_drones():
    if LAST: idx, P, qs, sp_ = LAST; P = np.array(P, float); P[:, 2] = -500.0; pool.set(idx, P, qs, sp_)
def label(img, cap, tag=None):
    im = Image.fromarray(img); d = ImageDraw.Draw(im); d.rectangle([0, 0, im.size[0], 28], fill=(0, 0, 0)); d.text((8, 6), cap, fill=(255, 255, 255), font=FONT)
    if tag: d.rectangle([0, im.size[1] - 30, 190, im.size[1]], fill=(160, 0, 0)); d.text((8, im.size[1] - 25), tag, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)
def angles(eye, tgt):
    d = np.asarray(tgt, float) - np.asarray(eye, float); return math.degrees(math.atan2(d[1], d[0])), math.degrees(math.asin(d[2] / np.linalg.norm(d)))
def shot(name, eye, tgt, hfov, cap, tag=None):
    look(eye, tgt, hfov); img = render(); hd, pt = angles(eye, tgt)
    cap = f"{cap}  heading {hd:.0f}  pitch {pt:.0f}  hfov {hfov:.0f}  sky {SKY_NOW}"
    vis = label(img, cap, tag); Image.fromarray(vis).save(os.path.join(SHOW, name), quality=92); CAP.append((name, cap)); log("saved", name, cap); return vis

e0 = edge_x(0.0); cells = []
WEATHERS = [("clear", 48.0, 200.0, "sunflowers", 40.0), ("cloudy", 40.0, 160.0, 0, 30.0)]
hide_dx()
for wi, (weather, el, az, hi, rot) in enumerate(WEATHERS):
    set_sky(weather, el, az, hi, rot); SKY_NOW = weather; set_exposure(False); hide_drones()
    # establishing views from the field (tripod height) and one raised overview (PREVIEW ONLY, no dataset camera is raised)
    cells.append(shot(f"est_edge_{weather}.jpg", [e0 - 140, 10, 1.6], [e0 + 20, 0, 9], 80, "field, looking at the forest edge"))
    if wi == 0:
        cells.append(shot(f"est_edge_diag_{weather}.jpg", [e0 - 70, -170, 1.6], [e0 + 10, 40, 10], 75, "field, along the edge"))
        cells.append(shot(f"est_farline_{weather}.jpg", [e0 - 60, 0, 1.5], [e0 - 600, -20, 22], 70, "field, towards the far tree line (horizon_split side)"))
        cells.append(shot(f"est_side_fieldtrees_{weather}.jpg", [e0 - 120, -60, 1.6], [-200, -330, 6], 80, "field, towards a side line with field trees"))
        cells.append(shot(f"overview_{weather}.jpg", [e0 - 90, -80, 32], [e0 + 70, 30, 0], 80, "raised overview of the edge", "PREVIEW ONLY"))
        # inside the forest, looking along / slightly up so the darkened floor is in frame
        set_exposure(True); cells.append(shot(f"inside_forest_{weather}.jpg", [e0 + 22, -20, 1.6], [e0 + 70, 25, 8], 75, "inside the forest, looking through the trees"))
        set_exposure(False); set_sky(weather, el, az, hi, rot); SKY_NOW = weather
    # in-trees tripod cameras of real sequences (drones at their frame-20 positions)
    seqs = (["canopy_sparse_00", "canopy_medium_00", "canopy_medium_01"] if wi == 0 else ["canopy_dense_00", "canopy_sparse_01"])
    set_exposure(True)
    for sid in seqs:
        sp = next(s for s in SPECS if s["seq_id"] == sid); hide_dx(); rig = place_seq(sp, 20)
        for ci in ((0, 3) if wi == 0 else (0, 2)):
            c = rig["cams"][ci]; fd = foliage_dist(c["eye"])
            so = sky_open(c["eye"], np.asarray(c["tgt"]) - np.asarray(c["eye"]), c["hfov"]); set_exposure(True, so if sp.get("edge_mode") != "through_trees" else 0.0)
            cells.append(shot(f"trees_{sid}_cam{ci}_{weather}.jpg", c["eye"], c["tgt"], c["hfov"], f"{sid} cam{ci} in the trees ({sp.get('edge_mode')}), foliage {fd:.1f} m"))
try:
    import cv2
    th = [cv2.resize(x, (480, 270)) for x in cells]
    while len(th) % 4: th.append(np.zeros_like(th[0]))
    sheet = np.vstack([np.hstack(th[i:i + 4]) for i in range(0, len(th), 4)])
    cv2.imwrite(os.path.join(SHOW, "contact_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90]); log("saved contact_sheet.jpg")
except Exception as e: log("contact sheet failed", e)
json.dump({"captions": [{"file": n, "caption": c} for n, c in CAP], "quality": QUALITY, "peak_vram": peak,
           "note": "Tree layout check stills (tools/trees_nc.py). Clear and cloudy sky, no fog overlay. Same generator and QUALITY as this run."},
          open(os.path.join(SHOW, "captions.json"), "w"), indent=1, default=str)
log("tree preview done", SHOW, "peak", peak)
