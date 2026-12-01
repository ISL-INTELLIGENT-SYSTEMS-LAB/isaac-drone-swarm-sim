"""forest_v3 previews, run inside gen_fma_v2.py (FMA_SHOWCASE=1 SHOW_SCRIPT=preview_v3.py) so the scene is exactly the dataset scene.
Shots come from the dataset's own tripod rigs (cam0 of the named sequence, same seed -> same camera, drones and frame), except the
dirt-path shot (a tripod-height camera on the path) and the overview (high viewpoint, PREVIEW ONLY, not a dataset camera).
Writes <SHOW_OUT>/*.jpg, grass_sway_frames/*.jpg, grass_sway.gif and captions.json (with render seconds per frame and GPU memory)."""
SHOW = os.environ.get("SHOW_OUT", os.path.join(ROOT, "showcase", "forest_v3")); os.makedirs(SHOW, exist_ok=True)
CAP = []; RTS = int(os.environ.get("SHOW_RT", "16")); A0 = ANN[0]; cam0 = cams[0]; op0 = cam_ops[0]; TIMES = {}
DRN = None
ONLY = [x for x in os.environ.get("SHOW_ONLY", "").split(",") if x]
def hide_all():
    pool.set([], [], [], [])
    for cl in DXPOOL:
        for M_ in DXPOOL[cl]: M_.show(False)
def set_sky(cat="clear", el=46.0, az=210.0, hdri_i=0, rot=40.0):
    L = dict(clear=(1600, 6000, 450), cloudy=(650, 6500, 600), overcast=(120, 7000, 650), dusk=(900, 3100, 230))[cat]
    set_sun(el, az, L[0] * LIGHT_SCALE, L[1]); dome.GetTextureFileAttr().Set(S3 + SKIES[cat][hdri_i % len(SKIES[cat])]); dome.GetIntensityAttr().Set(float(L[2] * LIGHT_SCALE)); dome_rot.Set(float(rot))
def look(c):
    set_trees([c]); set_exposure(float(c["eye"][0]) > edge_x(float(c["eye"][1])))
    if VEG is not None: VEG.place([c], W, H, seed=1, drones=DRN); log("grass clumps", VEG.n, VEG.counts)
    cam0.GetFocalLengthAttr().Set(float(20.955 / 2 / math.tan(math.radians(c["hfov"]) / 2))); op0.Set(look_at_matrix(np.asarray(c["eye"], float), np.asarray(c["tgt"], float), M))
def render(warm=6, t=0.0):
    if VEG is not None: VEG.set_time(t)
    settle(app, 4)
    for _ in range(warm): app.update(); rep.orchestrator.step(rt_subframes=4)
    t0_ = time.time(); app.update(); rep.orchestrator.step(rt_subframes=RTS); dt = time.time() - t0_
    return np.asarray(A0["rgb"].get_data())[..., :3].astype(np.uint8), dt
def save(img, name, caption, dt):
    Image.fromarray(img).save(os.path.join(SHOW, name), quality=92); CAP.append(dict(file=name, caption=caption, render_s=round(dt, 2), vram_mb=peak["cur"])); log("saved", name, "s", round(dt, 2), "vram", peak["cur"])
def seq_shot(seq_id, frame, name, caption):
    if ONLY and name not in ONLY: return
    sp = next(s for s in SPECS if s["seq_id"] == seq_id); rng = np.random.default_rng(sp["seed"])
    lo, hi = DENS[sp["density"]]; N = int(rng.integers(lo, hi + 1))
    rig = design_rig(sp, rng); Pos, grp, events = design_motion(sp, rig, N, rng); Vel, yaw_, pitch_ = orientations(Pos)
    tsel = rng.choice(list(MIX), size=N, p=list(MIX.values())); from common import fit_types
    tsel = fit_types(tsel, by_type); used = {k: 0 for k in by_type}; idx = []
    for k in tsel: idx.append(int(by_type[k][used[k] % len(by_type[k])])); used[k] += 1
    spans = rng.uniform(0.3, 1.0, N); aps = [sample_appearance(rng, CMODE, CSTR, CWEAR) for _ in range(N)]
    keep = [n for n, p in enumerate(idx) if p not in idx[:n]]    # the preview pool is smaller than the dataset pool: show each pool model once
    idx = [idx[n] for n in keep]; hide_all(); pool.set_appearance(idx, [aps[n] for n in keep]); f = frame - 1
    pool.set(idx, Pos[f, keep], [quat_from_euler_deg(0, float(pitch_[f, n]), float(yaw_[f, n])) for n in keep], spans[keep])
    N_all = N; N = len(keep)
    global DRN
    DRN = Pos; c = dict(rig["cams"][0], aim=rig["Tdr"]); look(c); img, dt = render(10, f / FPS); DRN = None
    e = np.asarray(c["eye"]); dE = edge_x(float(e[1])) - float(e[0])
    where = f"in the forest {-dE:.0f} m behind the edge" if dE < 0 else f"in the field {dE:.0f} m from the forest edge"
    save(img, name, f"{caption} Dataset camera: {seq_id} cam0, tripod {e[2]:.2f} m, {where}, hfov {c['hfov']:.0f} deg, edge_mode {rig['edge_mode']}, {N} of the sequence's {N_all} drones shown (preview model pool), frame {frame} of {FR}.", dt)
    return rig
set_sky()
seq_shot("horizon_medium_04", 30, "v3_field_to_edge.jpg", "Field camera looking at the forest edge: unmown meadow (mixed NVIDIA and CC0 grasses, weeds and wildflowers) all the way to the tree line, shrubs at the edge.")
seq_shot("horizon_medium_02", 25, "v3_drones_through_trees.jpg", "Drones flying out of the forest between the trunks, below the crowns (through_trees).")
seq_shot("canopy_sparse_05", 20, "v3_in_trees_looking_out.jpg", "Camera in the trees looking out towards the field, drones flying between the trunks (through_trees).")
if os.environ.get("SHOW_SWEEP") and (not ONLY or "v3_in_trees_looking_out.jpg" in ONLY):   # forest lighting sweep "iso:amb:gi,..." on the same camera
    for k in os.environ["SHOW_SWEEP"].split(","):
        iso, amb, gi = k.split(":"); os.environ.update(FOREST_ISO=iso, FOREST_AMBIENT=amb, FOREST_GI=gi); set_exposure(True); img, dt = render(8, 1.9)
        save(img, f"debug_forest_iso{iso}_amb{amb}_gi{gi}.jpg", "debug: forest lighting sweep", dt)
    for k in ("FOREST_ISO", "FOREST_AMBIENT", "FOREST_GI"): os.environ.pop(k)
seq_shot("canopy_sparse_00", 30, "v3_canopy_up.jpg", "Forest camera looking up through the canopy (canopy view).")
# dirt path: tripod-height camera standing on the path in the field, looking along it to where it enters the forest
if not ONLY or "v3_dirt_path.jpg" in ONLY:
    hide_all(); PTS = np.asarray(PARK["paths"][0]["points"], float); ent = int(np.argmin([abs(p[0] - edge_x(p[1])) for p in PTS]))
    j = max(0, ent - 1); acc = 0.0
    while j > 0 and acc < 45: acc += np.linalg.norm(PTS[j] - PTS[j - 1]); j -= 1
    eye = np.array([PTS[j][0], PTS[j][1], 1.5]); tgt = np.array([PTS[ent][0], PTS[ent][1], 4.5])
    look(dict(eye=eye, tgt=tgt, hfov=62.0)); img, dt = render(10)
    save(img, "v3_dirt_path.jpg", f"Dirt path across the field into the forest, seen from a tripod-height camera (1.5 m) standing on the path {acc:.0f} m before it enters the trees (path cleared of trees inside the forest).", dt)
# grass sway clip: low tripod camera at the field edge, 20 frames at 10 fps
if not ONLY or "grass_sway.gif" in ONLY:
    hide_all(); y = 30.0; E, tg, nf = edge_frame(y); eye = E + nf * 22 + np.array([0, 0, 1.0]); eye[2] = 1.0; tgt = E + tg * 6 + np.array([0, 0, 3.0])
    look(dict(eye=eye, tgt=tgt, hfov=60.0)); os.makedirs(os.path.join(SHOW, "grass_sway_frames"), exist_ok=True); FR_ = []; dts = []
    for f in range(20):
        img, dt = render(2 if f else 8, f / 10.0); FR_.append(img); dts.append(dt); Image.fromarray(img).save(os.path.join(SHOW, "grass_sway_frames", f"{f:02d}.jpg"), quality=90)
    sm = [Image.fromarray(x).resize((960, 540)) for x in FR_]; sm[0].save(os.path.join(SHOW, "grass_sway.gif"), save_all=True, append_images=sm[1:], duration=100, loop=0)
    CAP.append(dict(file="grass_sway.gif", caption="Grass sway at the forest edge, 20 frames at 10 fps from a tripod camera 1.0 m high, 22 m in front of the tree line (mixed meadow grasses, weeds and wildflowers, per-frame wind sway; Privet / Switchgrass at the edge).", render_s=round(float(np.mean(dts)), 2), vram_mb=peak["cur"]))
# overview: PREVIEW ONLY
if not ONLY or "v3_overview_PREVIEW_ONLY.jpg" in ONLY:
    hide_all(); ex0 = edge_x(0.0); look(dict(eye=np.array([ex0 - 260, -190, 120.0]), tgt=np.array([ex0 + 10, 20, 0.0]), hfov=70.0)); img, dt = render(10)
    save(img, "v3_overview_PREVIEW_ONLY.jpg", "PREVIEW ONLY (high viewpoint, not a dataset camera; every dataset camera is on a 1-2 m tripod). Field, dirt path and forest edge.", dt)
json.dump(dict(captions=CAP, gpu="see vram_mb (MB in use after each shot)"), open(os.path.join(SHOW, "captions.json"), "w"), indent=1); log("preview v3 done", len(CAP))
