"""Clean showcase stills, run inside gen_fma_v2.py (FMA_SHOWCASE=1, started by showcase.py) so the scene is exactly the dataset scene.
Writes <SHOW_OUT>/*.jpg and captions.json: the forest-field scene alone, each drone model, each distractor, a mixed shot, one view in 8 weather settings."""
SHOW = os.environ.get("SHOW_OUT", os.path.join(ROOT, "showcase")); os.makedirs(SHOW, exist_ok=True)
CAP = []; RTS = int(os.environ.get("SHOW_RT", "16"))
A0 = ANN[0]; cam0 = cams[0]; op0 = cam_ops[0]
def hide_all():
    pool.set([], [], [], [])
    for cl in DXPOOL:
        for M_ in DXPOOL[cl]: M_.show(False)
def set_sky(cat, el, az, hdri_i=0, rot=0.0):
    L = dict(clear=(1600, 6000, 450), cloudy=(650, 6500, 600), overcast=(120, 7000, 650), dusk=(900, 3100, 230))[cat]
    set_sun(el, az, L[0] * LIGHT_SCALE, L[1]); dome.GetTextureFileAttr().Set(S3 + SKIES[cat][hdri_i % len(SKIES[cat])]); dome.GetIntensityAttr().Set(float(L[2] * LIGHT_SCALE)); dome_rot.Set(float(rot))
def look(eye, tgt, hfov):
    set_trees([dict(eye=np.asarray(eye, float), tgt=np.asarray(tgt, float), hfov=hfov)])   # all trees are NVIDIA models (frustum-culled with TREE_CULL=frustum)
    if VEG is not None: VEG.place([dict(eye=np.asarray(eye, float), tgt=np.asarray(tgt, float), hfov=hfov)], W, H, seed=1)
    f = 20.955 / 2 / math.tan(math.radians(hfov) / 2); cam0.GetFocalLengthAttr().Set(float(f)); op0.Set(look_at_matrix(np.asarray(eye, float), np.asarray(tgt, float), M))
def render(warm=6):
    settle(app, 4)
    for _ in range(warm): app.update(); rep.orchestrator.step(rt_subframes=4)
    app.update(); rep.orchestrator.step(rt_subframes=RTS)
    img = np.asarray(A0["rgb"].get_data())[..., :3].astype(np.uint8); dep = np.asarray(A0["distance_to_image_plane"].get_data(), np.float32)
    cp = A0["camera_params"].get_data(); cg = G.camera({"cameraViewTransform": np.asarray(cp["cameraViewTransform"], float).ravel().tolist(), "cameraProjection": np.asarray(cp["cameraProjection"], float).ravel().tolist()}, W, H)
    return img, dep, cg
def save(img, name, caption):
    Image.fromarray(img).save(os.path.join(SHOW, name), quality=92); CAP.append((name, caption)); log("saved", name)
def bird_item(bt, span, cols, pos, yaw, wing=22.0):
    q = DX.attitude(np.array([[math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0]]), np.zeros((1, 3)))
    return dict(cls="bird", type=bt, span_m=span, colors=cols, pos=np.array([pos]), quat=q, anim={"sh": np.array([wing]), "el": np.array([0.5 * wing - 4])})
def craft_item(cls, cols, pos, yaw, pitch=0.0):
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); v = np.array([[c, s_, math.tan(math.radians(pitch))]])
    q = DX.attitude(v, np.zeros((1, 3)))
    an = {"prop": np.array([30.0])} if cls == "plane" else {"rotor": np.array([20.0]), "trotor": np.array([40.0])}
    return dict(cls=cls, type="small_plane" if cls == "plane" else "light_helicopter", span_m=10.8 if cls == "plane" else 10.6, colors=cols, pos=np.array([pos]), quat=q, anim=an)
def show_items(items):
    cnt = {"bird": 0, "plane": 0, "helicopter": 0}; ms = []
    for cl in DXPOOL:
        for M_ in DXPOOL[cl]: M_.show(False)
    for it in items:
        Mdl = DXPOOL[it["cls"]][cnt[it["cls"]]]; cnt[it["cls"]] += 1
        Mdl.cols[0].Set(Gf.Vec3f(*it["colors"][0])); Mdl.cols[1].Set(Gf.Vec3f(*it["colors"][1])); Mdl.show(True); ms.append(Mdl)
    DX.apply_frame(ms, items, 0)

# ---- 1. forest-field scene, nothing in the air
hide_all(); set_sky("clear", 48, 200, 1, 40)
ex0 = edge_x(0.0); exm = edge_x(-60.0)
def at(e, az, el, d=100.0): e = np.asarray(e, float); return e + d * dir_from(el, az)
shots = [("scene_overview.jpg", (-330, -250, 190), (ex0 - 20, 20, 0), 70, "PREVIEW ONLY (high viewpoint, not a dataset camera). Overview: dense forest (right) opening onto the large open grass field (left), thin tree lines around the far end of the field; no drones, no distractors."),
         ("scene_overview_high.jpg", (-160, 0, 520), (-40, 0, 0), 80, "PREVIEW ONLY (high viewpoint, not a dataset camera). High view over the field towards the forest edge (top of the image = +x, into the forest)."),
         ("scene_view_horizon_forest_edge.jpg", (exm - 110, -60, 2.0), at((exm - 110, -60, 2.0), 12, 5), 70, "Horizon view from the field (tripod camera 2 m high, 5 deg up) towards the forest edge, as in the `horizon` sequences."),
         ("scene_view_up.jpg", (ex0 - 70, 0, 1.7), at((ex0 - 70, 0, 1.7), 10, 30), 65, "Up view from the field (camera 1.7 m high, 30 deg up): mostly sky with the forest canopy at the bottom, as in the `up` sequences."),
         ("scene_view_along_edge.jpg", (edge_x(-150.0) - 18, -150, 2.0), (edge_x(0.0) - 8, 0, 9), 70, "Along the forest edge: layered tree line (tall canopy, small trees in front) on the right, the field on the left."),
         ("scene_view_canopy_up.jpg", (edge_x(0.0) + 20, 2, 1.5), at((edge_x(0.0) + 20, 2, 1.5), 40, 65), 75, "Canopy view: tripod camera 1.5 m high, 20 m inside the forest, looking up through the canopy, as in the `canopy` sequences."),
         ("scene_view_inside_edge.jpg", (ex0 + 6, 3, 1.7), at((ex0 + 6, 3, 1.7), 180, 3), 80, "From just inside the forest edge looking out over the field.")]
for name, e, t, fov, cap in shots:
    look(e, t, fov); img, dep, cg = render(10); save(img, name, cap)

# ---- 2. drone models alone (close-up against the park sky)
set_sky("clear", 50, 200, 0, 120)
EYE = np.array([ex0 - 80, 0.0, 1.6]); FWD = unit(np.array([1.0, 0.0, math.tan(math.radians(18))]))
NAMES = {"cf2x": "Crazyflie 2.x (cf2x)", "quad": "Isaac Quadcopter", "arl": "ARL-Robot-1"}
for k, (tp, label) in enumerate(NAMES.items()):
    i0 = int(by_type[tp][0]); span = 0.6; D = 3.2; P = EYE + FWD * D
    hide_all(); ap = sample_appearance(np.random.default_rng(7 + k), CMODE, CSTR, CWEAR)
    pool.set_appearance([i0], [ap]); pool.set([i0], [P], [quat_from_euler_deg(0, 12, 35)], [span])
    look(EYE, P, 16); img, dep, cg = render(8)
    save(img, f"drone_{tp}.jpg", f"{label} alone, scaled to 0.6 m span (the dataset scales every drone to 0.3-1.0 m and gives it a random paint, as here).")

# ---- 3. distractors alone
hide_all(); set_sky("clear", 50, 200, 0, 120)
for k, (bt, B) in enumerate(DX.BIRDS.items()):
    span = float(np.mean(B["span"])); D = span / (0.45 * 2 * math.tan(math.radians(8))); P = EYE + FWD * D
    show_items([bird_item(bt, span, B["cols"][0], P, 60.0, 24.0)]); look(EYE, P, 16); img, dep, cg = render(8)
    save(img, f"distractor_bird_{bt}.jpg", f"Bird distractor `{bt}` (span {span:.2f} m, flaps {B['hz'][0]}-{B['hz'][1]} Hz, wings shown mid-stroke). Class bird, ids 1001+.")
for cls, cols, yaw, cap in (("plane", DX.PLANE_COLS[0], 35.0, "Small civil plane distractor (about 11 m span, spinning propeller). Class plane, ids 2001+."),
                            ("helicopter", DX.HELI_COLS[0], 35.0, "Light civil helicopter distractor (10.6 m rotor, spinning main and tail rotors). Class helicopter, ids 3001+.")):
    D = 12.0 / (0.55 * 2 * math.tan(math.radians(12))); P = EYE + FWD * D
    show_items([craft_item(cls, cols, P, yaw)]); look(EYE, P, 24); img, dep, cg = render(8)
    save(img, f"distractor_{cls}.jpg", cap)

# ---- 3b. mixed swarm with distractors (dataset motion code, one frame)
sp = dict(view="horizon", density="medium", seed=777, edge_mode="along"); rng = np.random.default_rng(31)
rig = design_rig(sp, rng); N = 34; Pos, grp, events = design_motion(sp, rig, N, rng); Vel, yaw_, pitch_ = orientations(Pos)
tsel = list(rng.choice(list(MIX), size=N, p=list(MIX.values()))); from common import fit_types
tsel = fit_types(np.array(tsel), by_type); used = {k: 0 for k in by_type}; idx = []
for k in tsel: idx.append(int(by_type[k][used[k] % len(by_type[k])])); used[k] += 1
idx = list(dict.fromkeys(idx)); N = len(idx); spans = rng.uniform(0.3, 1.0, N)
pool.set_appearance(idx, [sample_appearance(rng, CMODE, CSTR, CWEAR) for _ in range(N)])
c0 = rig["cams"][0]; fwd0 = unit(np.asarray(c0["tgt"]) - np.asarray(c0["eye"])); rt0, up0, _ = basis(fwd0)
fx0 = W / 2 / math.tan(math.radians(c0["hfov"]) / 2); K0 = np.array([[fx0, 0, W / 2 - 0.5], [0, fx0, H / 2 - 0.5], [0, 0, 1.0]])
items = DX.plan("many", "horizon", dict(K=K0, R=np.stack([rt0, -up0, fwd0]), C=np.asarray(c0["eye"], float)), W, H, FR, FPS, np.random.default_rng(5), TREES_XYH, 1e4)
fr = FR // 2; pool.set(idx, Pos[fr, :N], [quat_from_euler_deg(0, float(pitch_[fr, n]), float(yaw_[fr, n])) for n in range(N)], spans)
cnt = {"bird": 0, "plane": 0, "helicopter": 0}; ms = []
for cl in DXPOOL:
    for M_ in DXPOOL[cl]: M_.show(False)
for it in items:
    if cnt[it["cls"]] >= len(DXPOOL[it["cls"]]): continue
    Mdl = DXPOOL[it["cls"]][cnt[it["cls"]]]; cnt[it["cls"]] += 1; Mdl.cols[0].Set(Gf.Vec3f(*it["colors"][0])); Mdl.cols[1].Set(Gf.Vec3f(*it["colors"][1])); Mdl.show(True); ms.append((Mdl, it))
DX.apply_frame([m for m, _ in ms], [it for _, it in ms], fr)
set_sky("cloudy", 40, 160, 0, 30); look(c0["eye"], c0["tgt"], c0["hfov"]); img, dep, cg = render(10)
nb = sum(1 for _, it in ms if it["cls"] == "bird"); npl = sum(1 for _, it in ms if it["cls"] == "plane"); nh = sum(1 for _, it in ms if it["cls"] == "helicopter")
save(img, "mixed_swarm_with_distractors.jpg", f"Mixed scene as in a `horizon_medium` sequence with the swarm flying along the forest edge: {N} drones plus {nb} birds, {npl} plane(s), {nh} helicopter(s) (frame {fr + 1} of 60).")

# ---- 4. weather: same view, same drones / distractors
WXIMG = []
for cat, el, az in (("clear", 45, 160), ("cloudy", 40, 160), ("overcast", 45, 160), ("dusk", 6, 230)):
    set_sky(cat, el, az, 0, 30); img, dep, cg = render(8); save(img, f"weather_sky_{cat}.jpg", f"Same view, sky `{cat}` (sun {el} deg), no overlay."); WXIMG.append((f"sky: {cat}", img))
    if cat == "cloudy": base = (img.copy(), dep.copy(), cg)
    if cat == "overcast": base_o = (img.copy(), dep.copy(), cg)
for ov, src in (("haze", base), ("fog", base_o), ("rain_light", base), ("rain_heavy", base_o)):
    img0, dep0, cg0 = src; skyc = "cloudy" if src is base else "overcast"
    p = WX.sample(ov, skyc, np.random.default_rng(11)); A = WX.airlight(img0, dep0, skyc); out = WX.apply(img0, dep0, cg0["K"], p, A, np.random.default_rng(12))
    vis = f", visibility {p['visibility_m']:.0f} m" if "visibility_m" in p else ""
    save(out, f"weather_{ov}.jpg", f"Same view, `{skyc}` sky + `{ov}` overlay{vis} (overlay added from the rendered depth; labels unchanged)."); WXIMG.append((f"{skyc} + {ov}", out))
import cv2
tiles = []
for lab, im_ in WXIMG:
    t = cv2.resize(im_, (640, 360), interpolation=cv2.INTER_AREA); cv2.rectangle(t, (0, 0), (16 * len(lab) + 16, 34), (0, 0, 0), -1)
    cv2.putText(t, lab, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(t)
grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])]); Image.fromarray(grid).save(os.path.join(SHOW, "weather_grid_labeled.jpg"), quality=90)
CAP.append(("weather_grid_labeled.jpg", "Labeled grid: the same view under the four skies (top) and the four overlays (bottom)."))
json.dump(CAP, open(os.path.join(SHOW, "captions.json"), "w"), indent=1)
log("showcase done", len(CAP))
