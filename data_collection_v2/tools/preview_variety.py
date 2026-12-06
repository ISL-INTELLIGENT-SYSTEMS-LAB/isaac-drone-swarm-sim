"""Check stills only (not a dataset camera product): one field rig and one in-trees rig, each at two headings/pitches, under two weathers.
Run inside gen_fma_v2.py (FMA_SHOWCASE=1, SHOW_SCRIPT=preview_variety.py). Writes SHOW_OUT/*.jpg and a contact sheet."""
SHOW = os.environ.get("SHOW_OUT", os.path.join(ROOT, "showcase")); os.makedirs(SHOW, exist_ok=True)
CAP = []; RTS = int(os.environ.get("SHOW_RT", "8"))
A0 = ANN[0]; cam0 = cams[0]; op0 = cam_ops[0]

def set_sky(cat, el, az, hdri_i=0, rot=0.0):
    L = dict(clear=(1600, 6000, 450), cloudy=(650, 6500, 600), overcast=(120, 7000, 650), dusk=(900, 3100, 230))[cat]
    set_sun(el, az, L[0] * LIGHT_SCALE, L[1]); dome.GetTextureFileAttr().Set(S3 + SKIES[cat][hdri_i % len(SKIES[cat])]); dome.GetIntensityAttr().Set(float(L[2] * LIGHT_SCALE)); dome_rot.Set(float(rot))

def look(eye, tgt, hfov):
    set_trees([dict(eye=np.asarray(eye, float), tgt=np.asarray(tgt, float), hfov=hfov)])
    if VEG is not None: VEG.place([dict(eye=np.asarray(eye, float), tgt=np.asarray(tgt, float), hfov=hfov)], W, H, seed=3)
    f = 20.955 / 2 / math.tan(math.radians(hfov) / 2); cam0.GetFocalLengthAttr().Set(float(f)); op0.Set(look_at_matrix(np.asarray(eye, float), np.asarray(tgt, float), M))

def render(warm=5):
    settle(app, 3)
    for _ in range(warm): app.update(); rep.orchestrator.step(rt_subframes=4)
    app.update(); rep.orchestrator.step(rt_subframes=RTS)
    img = np.asarray(A0["rgb"].get_data())[..., :3].astype(np.uint8); dep = np.asarray(A0["distance_to_image_plane"].get_data(), np.float32)
    cp = A0["camera_params"].get_data(); cg = G.camera({"cameraViewTransform": np.asarray(cp["cameraViewTransform"], float).ravel().tolist(), "cameraProjection": np.asarray(cp["cameraProjection"], float).ravel().tolist()}, W, H)
    return img, dep, cg

def hide_dx():
    for cl in DXPOOL:
        for M_ in DXPOOL[cl]: M_.show(False)

def place_seq(sp, fr):
    """build the scripted rig and motion of a real sequence, show frame fr, return (rig, N)."""
    rng = np.random.default_rng(sp["seed"]); N = n_drones(sp, rng)
    rig = design_rig(sp, rng); Pos, grp, ev = design_motion(sp, rig, N, rng); Vel, yaw, pitch = orientations(Pos)
    tsel = rng.choice(list(MIX), size=N, p=list(MIX.values()))
    from common import fit_types
    tsel = fit_types(tsel, by_type); used = {k: 0 for k in by_type}; idx = []
    for k in tsel: idx.append(int(by_type[k][used[k] % len(by_type[k])])); used[k] += 1
    spans = rng.uniform(0.3, 1.0, N); aps = [sample_appearance(rng, CMODE, CSTR, CWEAR) for _ in range(N)]
    pool.set_appearance(idx, aps)
    quats = [quat_from_euler_deg(0, float(pitch[fr, n]), float(yaw[fr, n])) for n in range(N)]
    pool.set(idx, Pos[fr], quats, spans)
    # a few distractors if the sequence has them
    hide_dx()
    c0 = rig["cams"][0]; fwd0 = unit(np.asarray(c0["tgt"]) - np.asarray(c0["eye"])); rt0, up0, _ = basis(fwd0)
    fx0 = W / 2 / math.tan(math.radians(c0["hfov"]) / 2); K0 = np.array([[fx0, 0, W / 2 - 0.5], [0, fx0, H / 2 - 0.5], [0, 0, 1.0]])
    items = DX.plan(sp.get("distractor_level") or "few", sp["view"], dict(K=K0, R=np.stack([rt0, -up0, fwd0]), C=np.asarray(c0["eye"], float)), W, H, max(fr + 1, 8), FPS, np.random.default_rng(sp["seed"] + 7), TREES_XYH, 1e4, drones=Pos[:max(fr + 1, 8)] if len(Pos) >= max(fr + 1, 8) else Pos)
    DX.release(DXPOOL); used_m = []
    for it in items:
        try: used_m.append((DX.take(DXPOOL, it), it))
        except Exception: break
    if used_m: DX.apply_frame([m for m, _ in used_m], [it for _, it in used_m], min(fr, max(len(used_m[0][1]["pos"]) - 1, 0)))
    return rig, N, ev

def caption(sp, cam, weather, overlay):
    eye, tgt = np.asarray(cam["eye"], float), np.asarray(cam["tgt"], float); d = tgt - eye
    yaw = math.degrees(math.atan2(d[1], d[0])); pit = math.degrees(math.asin(np.clip(d[2] / (np.linalg.norm(d) + 1e-9), -1, 1)))
    loc = "in the trees" if float(eye[0]) > edge_x(float(eye[1])) else "in the field"
    return (f"{sp['seq_id']}  {loc}  heading {yaw:.0f} deg  pitch {pit:.0f} deg  hfov {cam['hfov']:.0f}  "
            f"sky {weather}  overlay {overlay}  {cam.get('role','')}")

def save(img, name, cap):
    Image.fromarray(img).save(os.path.join(SHOW, name), quality=92); CAP.append((name, cap)); log("saved", name, cap)

# two real sequences: field (horizon, along the edge, cameras in the field at different headings)
# and in-trees (canopy, through_trees, cameras in the forest looking out)
SP_FIELD = next(s for s in SPECS if s["seq_id"] == "horizon_medium_00")
SP_TREES = next(s for s in SPECS if s["seq_id"] == "canopy_medium_00")
# weather 1: clear sky, no overlay. weather 2: cloudy sky + fog overlay (applied to the clean render, same as the dataset).
WEATHERS = [("clear", "none", 48.0, 200.0, 0, 40.0), ("cloudy", "fog", 40.0, 160.0, 1, 30.0)]
FR_SHOW = 20   # mid-ish frame of a 60-frame sequence
sheet = []
for sp, tag, fr in ((SP_FIELD, "field", FR_SHOW), (SP_TREES, "trees", min(FR_SHOW, 20))):
    hide_dx(); rig, N, ev = place_seq(sp, fr)
    # two cameras at different headings / pitches (cam0 reference, cam1 same centre rotated or cam3 wide baseline)
    pair = [rig["cams"][0], rig["cams"][1] if len(rig["cams"]) > 1 else rig["cams"][0]]
    if tag == "trees" and len(rig["cams"]) > 3: pair[1] = rig["cams"][3]   # a second spot in the trees
    row = []
    for weather, overlay, el, az, hi, rot in WEATHERS:
        set_sky(weather, el, az, hi, rot); FOREST = all(float(c["eye"][0]) > edge_x(float(c["eye"][1])) for c in pair)
        set_exposure(FOREST)
        for ci, cam in enumerate(pair):
            look(cam["eye"], cam["tgt"], cam["hfov"]); img, dep, cg = render(6)
            cap = caption(sp, cam, weather, overlay)
            if overlay != "none":
                wp = WX.sample(overlay, weather, np.random.default_rng(11)); A = WX.airlight(img, dep, weather)
                img = WX.apply(img, dep, cg["K"], wp, A, np.random.default_rng(11))
            name = f"{tag}_cam{ci}_{weather}_{overlay}.jpg"
            # burn a readable label into the still (also in captions.json)
            vis = img.copy()
            from PIL import ImageDraw, ImageFont
            im = Image.fromarray(vis); d = ImageDraw.Draw(im)
            try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            except Exception: font = ImageFont.load_default()
            d.rectangle([0, 0, im.size[0], 28], fill=(0, 0, 0)); d.text((8, 6), cap, fill=(255, 255, 255), font=font)
            vis = np.asarray(im); save(vis, name, cap); row.append(vis)
    sheet.append(row)

# contact sheet: rows = field then trees; within each, clear cam0, clear cam1, cloudy+fog cam0, cloudy+fog cam1
try:
    import cv2
    cells = []
    for r in sheet:
        cells.append(np.hstack([cv2.resize(x, (640, 360)) for x in r]))
    cv2.imwrite(os.path.join(SHOW, "contact_sheet.jpg"), cv2.cvtColor(np.vstack(cells), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    log("saved contact_sheet.jpg")
except Exception as e:
    log("contact sheet failed", e)

json.dump({"captions": [{"file": n, "caption": c} for n, c in CAP], "quality": "preview" if QUALITY == "preview" else QUALITY,
           "note": "Sanity stills of one field rig (horizon_medium_00) and one in-trees rig (canopy_medium_00) at two camera angles under clear (no overlay) and cloudy + fog. Same generator, QUALITY as this run."},
          open(os.path.join(SHOW, "captions.json"), "w"), indent=1)
log("variety preview done", SHOW)
