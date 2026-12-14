# Validation-set renderer. Runs INSIDE the unchanged data_collection_v2/tools/gen_fma_v2.py through its showcase hook
# (FMA_SHOWCASE=1, SHOW_SCRIPT=<this file>, started by valset_launch.py), so the full park scene (terrain, 5224 instanced trees /
# 52 prototypes, 3D grass + undergrowth, Poly Haven ground scans) is built by the production generator itself; this script adds:
#   - the photoreal sky + sun of the clip's weather variant (de-sunned Poly Haven pure-sky HDRI, 8k, CC0; sun matched to the HDRI sun),
#   - N drones (up to 1,000,000) as instanceable references of 9 model/colour variants, authored in batches,
#     in a group / jitter-bucket hierarchy so a frame needs only groups x 9 xform writes (no per-drone Python loop per frame),
#   - distractors (birds / planes / helicopters, data_collection_v2/tools/distractors.py) with their own mask (separate id space),
#   - per frame: rgb_raw (RTX LDR), hdr (linear HdrColor, for post_fx.py), depth, 32-bit drone mask (drone k -> id k, 1..N),
#     32-bit distractor mask, drones/<fo>.npz (projected centre, depth, pixel count, image velocity, world position, occlusion),
#     frames/<fo>.json (camera, counts, timing, GPU memory). A frame whose frames/<fo>.json exists is skipped (resumable).
# Job file: env VS_JOB (written by valset_launch.py). Nothing outside the job's output folder and cache is written.
import re, subprocess
VS_JOB = json.load(open(os.environ["VS_JOB"]))
sys.path.insert(0, VS_JOB["tools_dir"])
import valset_spec as VSS, variants as VAR, idmap as IDM
from swarm_motion import Plan
from park_geom import unit as _unit, basis as PG_basis
from common import asset_url
from pxr import Vt
CFG = VS_JOB["cfg"]; MODE = VS_JOB["mode"]; OUTR = VS_JOB["out"]; GPU = int(VS_JOB.get("gpu", 0))
RTS = int(os.environ["RT"]); FPS_ = float(CFG["fps"]); NDR = int(CFG["n_drones"])
# per-clip drone count: clip["n_drones"] (clip jobs and preview --preview-clip); --n (VS_N_FORCE) overrides every clip; plain previews use the default
_CLIPJ = VS_JOB.get("clip") or VS_JOB.get("preview_clip")
if _CLIPJ is not None and _CLIPJ.get("n_drones") is not None and not (os.environ.get("VS_N_FORCE") or CFG.get("_n_override")):
    NDR = int(_CLIPJ["n_drones"])
assert 1 <= NDR <= IDM.MAX_DRONES, NDR
assert (W, H) == tuple(CFG["resolution"]), ((W, H), CFG["resolution"])
def gpu_mb():
    try: return int(subprocess.check_output(["nvidia-smi", f"--id={GPU}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=10).decode().split()[0])
    except Exception: return -1
import psutil
PROC = psutil.Process(os.getpid())
def rss_mb(): return round(PROC.memory_info().rss / 2**20)
INFO = dict(mode=MODE, gpu=GPU, renderer=RENDER_INFO, quality=QUALITY, resolution=[W, H], vram_after_park_mb=gpu_mb(), rss_after_park_mb=rss_mb(),
            t_park_build_s=round(time.time() - PROC.create_time(), 1))
log("VALSET start", json.dumps(INFO))
# ---------------------------------------------------------------- scene state: production pool and distractor pool hidden
pool.set([], [], [], [])
for cl in DXPOOL:
    for M_ in DXPOOL[cl]: M_.show(False)
# ---------------------------------------------------------------- photoreal sky + sun per weather variant (same maths as the approved VIPL-55 wrapper)
# Every weather variant is a real HDRI (Poly Haven pure sky, CC0) with its sun disk removed (fetch_sky.py, sky irradiance normalised to 1);
# the sun is a DistantLight at the HDRI sun's elevation, colour and sun:sky ratio, at an azimuth chosen per camera so the sun is never in or
# near the frame (valset_spec.sun_az_for). Skies without a sun disk (overcast) get no DistantLight sun.
# No light disc in view: the sun DistantLight and the de-sunned HDRI patch both sit at that azimuth (out of view), and the production
# generator's forest fill light FillTop (a 20 deg DistantLight pointing straight down, which showed as a pale disc near the zenith of the
# under_canopy view) is switched off; its share goes to FillCam, which shines along the view axis from behind the camera (never in view).
LC = CFG["light"]; _D = float(LC["dome_intensity"]); _K = float(LC["rtx_unit_ratio"]); SKY_E = 1.0 / _K
for _lp in (sun.GetPrim(), FILL[0][0].GetPrim(), FILL[1][0].GetPrim()):     # Kit RTX: lights not visible to camera rays (belt and braces, see above)
    try: _lp.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    except Exception as _e: log("note: visibleInPrimaryRay not set", _e)
_SKY_CUR = [None]
def apply_weather(wname, cam):
    W_ = VS_JOB["weathers"][wname]; P_ = json.load(open(W_["sky_json"])); el = float(P_["sun_centroid_el_deg"]); u = float(P_["sun_centroid_u"])
    has_sun = bool(P_.get("has_sun", True)); ratio = float(P_["sun_to_sky_horizontal_ratio"]) if has_sun else 0.0
    c_ = np.asarray(P_["sun_horiz_irradiance_rgb_raw"], float)
    c_ = c_ / max(1e-9, 0.2126 * c_[0] + 0.7152 * c_[1] + 0.0722 * c_[2]) if c_.sum() > 0 else np.ones(3)
    ov = W_.get("sun_override")     # sky whose HDRI has no usable direct sun (soft sunrise, moonlit night): a DistantLight of given elevation / sun:sky ratio / colour
    if ov:
        has_sun = True; el = float(ov["el_deg"]); ratio = float(ov["ratio"]); c_ = np.asarray(ov["rgb"], float); c_ = c_ / max(1e-9, 0.2126 * c_[0] + 0.7152 * c_[1] + 0.0722 * c_[2])
    az, daz = VSS.sun_az_for(el, float(W_.get("sun_az_pref", LC["sun_az_deg"])), cam["fwd"], cam["hfov"], has_sun or bool(W_.get("keep_peak_out", False)))
    I_ = ratio * _D / (_K * math.sin(math.radians(max(el, 1.0)))) if has_sun else 0.0
    # Kit latlong dome: HDRI column u at world azimuth (dome_rot - 360 u) (measured on the Dec 9 previews), so dome_rot = az + 360 u puts the
    # de-sunned HDRI sun patch on the DistantLight sun. "vipl55": the older formula az - (u - 0.5) 360 (patch 108 deg off; kept for reference).
    rot = float((az - (u - 0.5) * 360.0) % 360.0) if LC.get("dome_az_convention", "kit") == "vipl55" else float((az + 360.0 * u) % 360.0)
    set_sun(el, az, I_, 5313.0); sun.GetEnableColorTemperatureAttr().Set(False); sun.GetColorAttr().Set(Gf.Vec3f(*[float(x) for x in c_]))
    if _SKY_CUR[0] != W_["sky_hdr"]: dome.GetTextureFileAttr().Set(W_["sky_hdr"].replace("\\", "/")); _SKY_CUR[0] = W_["sky_hdr"]
    dome.GetIntensityAttr().Set(_D); dome_rot.Set(rot); dome.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    iso_f = float(LC["film_iso_field"]) * (1.0 + float(W_["ratio_ref"])) / (1.0 + ratio)      # same exposure for every variant (field cameras)
    L_ = dict(weather=wname, hdri=W_["hdri"], sky_file=os.path.basename(W_["sky_hdr"]), source=W_["url"], license=W_["license"], has_sun=has_sun,
              sun_el_deg=round(el, 3), sun_az_deg=round(az, 3), sun_az_shift_deg=daz, dome_rot_deg=round(rot, 3), dome_intensity=_D, sun_intensity=round(I_, 2),
              sun_rgb=[round(float(x), 4) for x in c_], sun_to_sky_ratio=ratio, rtx_unit_ratio=_K, film_iso_field=round(iso_f, 2), post=W_.get("post") or {},
              fill_top="off (FillTop intensity 0; its share on FillCam behind the camera)", sun_override=ov or None)
    if wname == CFG["weather"]["default"] and daz == 0:
        for k_, v_ in (("sun_el_deg", "expected_sun_el_deg"), ("dome_rot_deg", "expected_dome_rot_deg"), ("sun_intensity", "expected_sun_intensity")):
            if abs(L_[k_] - float(LC[v_])) > 0.05 * max(1.0, abs(float(LC[v_]))): log("WARNING light", k_, L_[k_], "differs from the approved clip", LC[v_])
    log("VALSET light", json.dumps(L_))
    return L_, dict(el=el, inten=I_, dome=_D), iso_f
# ---------------------------------------------------------------- distant forest + hills to the horizon (tools/far_forest.py, config "far_forest")
import far_forest as FF
_FFP = FF.params(CFG)
if _FFP.get("enabled", True):
    _t_ff = time.time()
    INFO["far_forest"] = FF.build(stage, VS_JOB["cache"], _FFP, TREE_USE, protos, instancer, NV_IDX, NV_SC, edge_x=edge_x, log=log)
    INFO["far_forest"].update(build_s=round(time.time() - _t_ff, 1), vram_mb=gpu_mb())
else: INFO["far_forest"] = None
# ---------------------------------------------------------------- cameras / plans
CAMS = {k: dict(name=k, eye=np.asarray(v["eye"], float), tgt=np.asarray(v["tgt"], float), fwd=_unit(np.asarray(v["tgt"], float) - np.asarray(v["eye"], float)),
                hfov=float(v["hfov_deg"]), swarm_dist_m=float(v["swarm_dist_m"]), family=v["family"], kind=v["kind"], placement=v.get("placement", {})) for k, v in VS_JOB["cameras"].items()}
PARK_ = VSS.park()
if MODE == "clip":
    CLIP = VS_JOB["clip"]; JOBS = [dict(out=OUTR, cam=CLIP["camera"], plan=Plan(NDR, int(CFG["frames"]), FPS_, CAMS[CLIP["camera"]], W, H, CLIP["pattern"], CLIP["seed"], PARK_,
                                                                       spacing=float(CFG.get("drone_spacing_m", 2.0)), params=CLIP.get("params")), frames=VS_JOB.get("frames"), seed=CLIP["seed"], weather=VS_JOB["weather"])]
else:   # preview: one frame per camera, cruise formation (same drones and same formation for every camera; the group yaw turns it to face each camera)
    PF = int(VS_JOB.get("preview_frame") or max(1, int(CFG["frames"]) // 2)); PSEED = int(CFG["seed"]) ^ 0x5A5A
    _PL = {}
    def _pplan(cn):
        if cn not in _PL: _PL[cn] = Plan(NDR, int(CFG["frames"]), FPS_, CAMS[cn], W, H, "cruise", PSEED, PARK_, spacing=float(CFG.get("drone_spacing_m", 2.0)))
        return _PL[cn]
    JOBS = [dict(out=os.path.join(OUTR, wn, cn), cam=cn, plan=_pplan(cn), frames=[PF], seed=PSEED, weather=wn) for wn, cn in VS_JOB["preview_jobs"]]
    if VS_JOB.get("preview_clip"):   # a clip's own pattern / seed on a few frames, through the preview path (one job)
        CLIP = VS_JOB["preview_clip"]; wn = VS_JOB["preview_jobs"][0][0]
        JOBS = [dict(out=os.path.join(OUTR, wn, CLIP["clip_id"]), cam=CLIP["camera"], plan=Plan(NDR, int(CFG["frames"]), FPS_, CAMS[CLIP["camera"]], W, H, CLIP["pattern"],
                     CLIP["seed"], PARK_, spacing=float(CFG.get("drone_spacing_m", 2.0)), params=CLIP.get("params")), frames=VS_JOB["preview_frames"], seed=CLIP["seed"], weather=wn)]
P0 = JOBS[0]["plan"]; NG = P0.G; NB = P0.J.shape[2]
# ---------------------------------------------------------------- drone variants (instanceable)
DM = CFG["drone_models"]; MODELS = list(DM["models"]); TINTS = DM["tints"]
INFO_M = pool.info   # per-model raw span / centre (stage units) probed by the production pool
VURL, VREP = VAR.build(VS_JOB["cache"], MODELS, TINTS, asset_url, log=log); INFO["variants"] = VREP
vrng = np.random.default_rng([int(CFG["seed"]), 9])   # model / tint per drone id: the same for every clip
MOD_I = vrng.integers(0, len(MODELS), NDR); TIN_I = vrng.integers(0, len(TINTS), NDR); TNAMES = list(TINTS)
# ---------------------------------------------------------------- build the hierarchy /Root/VS/g_GGGG/b_BB/d_NNNNN/c/asset  (Sdf, batches)
t_b = time.time(); layer = stage.GetRootLayer(); UsdGeom.Xform.Define(stage, "/Root/VS")
def _xf_spec(parent, name, ops):
    ps = Sdf.PrimSpec(parent, name, Sdf.SpecifierDef, "Xform"); attrs = {}
    for nm, tp, val in ops:
        a = Sdf.AttributeSpec(ps, nm, tp); a.default = val; attrs[nm] = a
    oo = Sdf.AttributeSpec(ps, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform); oo.default = Vt.TokenArray([o[0] for o in ops])
    return ps, attrs
GT_, GR_, BT_, DT_ = [], [], [], []   # group translate / rotateZ, bucket translate, per-drone translate attribute specs
with Sdf.ChangeBlock():
    vs = layer.GetPrimAtPath("/Root/VS")
    for g in range(NG):
        gs, ga = _xf_spec(vs, f"g_{g:04d}", [("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0)), ("xformOp:rotateZ", Sdf.ValueTypeNames.Float, 0.0)])
        GT_.append(ga["xformOp:translate"]); GR_.append(ga["xformOp:rotateZ"]); row = []
        for b in range(NB):
            bs, ba = _xf_spec(gs, f"b_{b:02d}", [("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0))]); row.append(ba["xformOp:translate"])
        BT_.append(row)
app.update()
GRP, BKT, O_ = P0.grp, P0.bkt, P0.O
CHUNK = int(os.environ.get("VS_CHUNK", "2000"))   # one 60k change block crashed usdrt population on Dec 9; 2000 per batch worked
SC_ = np.array([P0.span[k] / INFO_M[MODELS[MOD_I[k]]]["span"] for k in range(NDR)])
for k0 in range(0, NDR, CHUNK):
    with Sdf.ChangeBlock():
        for k in range(k0, min(NDR, k0 + CHUNK)):
            md = MODELS[MOD_I[k]]; par = layer.GetPrimAtPath(f"/Root/VS/g_{GRP[k]:04d}/b_{BKT[k]:02d}")
            r_ = math.radians(P0.yaw0[k]) / 2; s_ = float(SC_[k]); cc = INFO_M[md]["center"]
            ds, da = _xf_spec(par, IDM.drone_name(k + 1), [("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(*[float(x) for x in O_[k]])),
                                                       ("xformOp:orient", Sdf.ValueTypeNames.Quatf, Gf.Quatf(math.cos(r_), 0, 0, math.sin(r_))),
                                                       ("xformOp:scale", Sdf.ValueTypeNames.Float3, Gf.Vec3f(s_, s_, s_))])
            DT_.append(da["xformOp:translate"])
            cs, _ = _xf_spec(ds, "c", [("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(-cc[0], -cc[1], -cc[2]))])
            asp = Sdf.PrimSpec(cs, "asset", Sdf.SpecifierDef, "Xform"); asp.referenceList.Prepend(Sdf.Reference(VURL[(md, TNAMES[TIN_I[k]])])); asp.instanceable = True
    app.update()
    if (k0 // CHUNK) % 5 == 0 or k0 + CHUNK >= NDR: log("authored", min(NDR, k0 + CHUNK), "of", NDR, "vram", gpu_mb(), "rss", rss_mb())
t_auth = time.time() - t_b; settle(app, 30)
nsamp = list(range(1, NDR + 1, max(1, NDR // 400)))
def _dpath(k): return IDM.drone_path(k, GRP, BKT)
ninst = sum(1 for k in nsamp if stage.GetPrimAtPath(_dpath(k)).IsInstance())
INFO["build"] = dict(drone_motion=P0.motion_info(), n_drones=NDR, n_groups=NG, n_buckets=NB, author_s=round(t_auth, 1), author_plus_settle_s=round(time.time() - t_b, 1), chunk=CHUNK,
                     instance_check=f"{ninst} of {len(nsamp)} sampled drone asset prims IsInstance()", vram_mb=gpu_mb(), rss_mb=rss_mb(),
                     models={m: int((MOD_I == i).sum()) for i, m in enumerate(MODELS)}, tints={t: int((TIN_I == i).sum()) for i, t in enumerate(TNAMES)})
log("VALSET build", json.dumps(INFO["build"]))
A0 = ANN[0]; assert "instance_id_segmentation_fast" in A0, "run with NO_SEG=0 (valset_launch.py sets it)"
HDRA = rep.AnnotatorRegistry.get_annotator("HdrColor"); HDRA.attach(rps[0])
def set_groups(plan, t, dyaw=0.0):
    T, Y, J = plan.group_poses(t)
    with Sdf.ChangeBlock():
        for g in range(NG):
            GT_[g].default = Gf.Vec3d(*[float(x) for x in T[g]]); GR_[g].default = float(math.degrees(Y[g] + dyaw))
            for b in range(NB): BT_[g][b].default = Gf.Vec3d(*[float(x) for x in J[g, b]])
    if plan.motion:   # per-drone motion: each drone prim's translate inside its (rotated) group, in change blocks of VS_POSE_CHUNK
        L_ = plan.drone_local(t, dyaw).tolist()
        for k0 in range(0, NDR, POSE_CHUNK):
            with Sdf.ChangeBlock():
                for k in range(k0, min(NDR, k0 + POSE_CHUNK)): DT_[k].default = Gf.Vec3d(*L_[k])
POSE_CHUNK = int(os.environ.get("VS_POSE_CHUNK", "50000"))
def heading(plan): return math.atan2(plan.ey[1], plan.ey[0])
def colorize(m):
    hsh = (m.astype(np.uint32) * np.uint32(2654435761)) >> np.uint32(8)
    rgb = np.stack([(hsh & 255), ((hsh >> 8) & 255), ((hsh >> 16) & 255)], -1).astype(np.uint8) | np.uint8(64); rgb[m == 0] = 0; return rgb
# ---------------------------------------------------------------- per job (clip, or one camera of the preview)
H0 = heading(P0); SUMMARY = []
for JB in JOBS:
    plan = JB["plan"]; cam = CAMS[JB["cam"]]; OUT = JB["out"]
    assert plan.G == NG and np.array_equal(plan.grp, GRP) and np.array_equal(plan.bkt, BKT), "drone hierarchy differs from the built one"
    dyaw = heading(plan) - H0 if MODE == "preview" else 0.0     # rotate the built formation (P0 offsets) onto this camera's formation axes
    if MODE == "preview":   # the built offsets turned by dyaw must be this camera's formation offsets (same seed, same formation)
        _c, _s = math.cos(dyaw), math.sin(dyaw); _Or = np.c_[_c * P0.O[:, 0] - _s * P0.O[:, 1], _s * P0.O[:, 0] + _c * P0.O[:, 1], P0.O[:, 2]]
        assert np.allclose(_Or, plan.O, atol=1e-4), "preview formation mismatch"
    for dd in ("rgb_raw", "hdr", "depth", "masks", "masks_dx", "drones", "frames", "falsecolor"): os.makedirs(os.path.join(OUT, dd), exist_ok=True)
    PNG16 = CFG.get("mask_png16", "auto")
    cd = dict(eye=cam["eye"], tgt=cam["tgt"], hfov=cam["hfov"]); set_trees([cd])
    if VEG is not None: VEG.place([cd], W, H, seed=int(JB["seed"]) & 0xFFFFFF)
    cams[0].GetFocalLengthAttr().Set(float(20.955 / 2 / math.tan(math.radians(cam["hfov"]) / 2))); cam_ops[0].Set(look_at_matrix(cam["eye"], cam["tgt"], M))
    forest = cam["family"] in ("under_trees", "between_trees")
    LIGHT, LGT, ISO_F = apply_weather(JB["weather"], cam)
    EXPO = set_exposure(forest, float(cam["placement"].get("sky_open_frac", 0.0)), ground_irradiance(LGT, SKY_E), cam["fwd"])
    _wf = float(EXPO["fill_intensity"]); FILL[0][0].GetIntensityAttr().Set(0.0); FILL[1][0].GetIntensityAttr().Set(_wf)   # no FillTop disc in view
    EXPO.update(fill_top_intensity=0.0, fill_cam_intensity=round(_wf, 1))
    if not forest: _CS.set_float("/rtx/post/tonemap/filmIso", ISO_F); EXPO["film_iso"] = round(ISO_F, 2)
    # distractors (own id space 1..M, separate mask)
    F_ = plan.F; K0 = VSS.intrinsics(cam["hfov"], W, H); _rt, _up, _fw = PG_basis(cam["fwd"]); R0 = np.stack([_rt, -_up, _fw])
    dlev = os.environ.get("VS_DISTRACTORS", CFG.get("distractors", {}).get("level", "few"))
    drng = np.random.default_rng([int(JB["seed"]), 11]); _ss = max(1, NDR // 4000)   # distractor plan only needs ~4,000 drones per frame (keeps 200 frames x 500k out of memory)
    sub = np.stack([plan.positions_t(t)[::_ss] for t in range(1, F_ + 1)])
    tmax_g = float(cam["eye"][2] / max(1e-3, -cam["fwd"][2])) if cam["fwd"][2] < -0.05 else 1e4
    items = DX.plan(dlev, "horizon", dict(K=K0, R=R0, C=np.asarray(cam["eye"], float)), W, H, F_, FPS_, drng, TREES_XYH, tmax_g, drones=sub) if dlev != "none" else []
    DX.release(DXPOOL); dmodels = []; dx2id = {}; DXI = []
    for j, it in enumerate(items):
        Mdl = DX.take(DXPOOL, it); dx2id[Mdl.path.split("/")[-1]] = j + 1; dmodels.append(Mdl)
        DXI.append(dict(id=j + 1, cls=it["cls"], type=it.get("type"), model=Mdl.model, span_m=it.get("span_m")))
    # distractors have their own id space and mask (masks_dx), so drone ids 1..N never clash with them
    want16 = PNG16 in ("auto", True, "on") and IDM.png16_allowed(NDR, len(items))
    if want16: os.makedirs(os.path.join(OUT, "masks16"), exist_ok=True)
    # static per-clip arrays (ids, models, groups, trajectories, event members)
    np.savez_compressed(os.path.join(OUT, "drones_static.npz"), id=np.arange(1, NDR + 1, dtype=np.int32), model=MOD_I.astype(np.int8), tint=TIN_I.astype(np.int8),
                        span_m=plan.span.astype(np.float32), group=plan.grp, bucket=plan.bkt, yaw0_deg=plan.yaw0.astype(np.float32), offset_m=plan.O.astype(np.float32),
                        T=plan.T.astype(np.float32), yaw=plan.yaw.astype(np.float32), J=plan.J, lift_m=plan.lift.astype(np.float32), **plan.member_sets)
    rinfo = dict(INFO, camera=VS_JOB["cameras"][JB["cam"]], weather=dict(name=JB["weather"], **{k: LIGHT[k] for k in ("hdri", "source", "license", "post")}), light=LIGHT, exposure=EXPO, distractors=DXI, n_distractors=len(items),
                 distractor_level=dlev, models=MODELS, tints=TNAMES, events=plan.events, seed=int(JB["seed"]), pattern=plan.pattern, n_groups=NG,
                 swarm_half_extent_m=[round(float(x), 2) for x in plan.ext], drone_motion=plan.motion_info(), rt_subframes=RTS, fps=FPS_, frames_total=plan.F, dyaw_rad=dyaw)
    json.dump(rinfo, open(os.path.join(OUT, "render_info.json"), "w"), indent=1, default=float)
    todo = [f for f in (JB["frames"] or range(1, plan.F + 1)) if not os.path.exists(os.path.join(OUT, "frames", f"{f:06d}.json"))]
    log("VALSET job", JB["cam"], plan.pattern, "frames todo", len(todo), "of", len(JB["frames"] or range(1, plan.F + 1)), "distractors", len(items))
    first = True
    for fo in todo:
        tw = time.time(); set_groups(plan, fo, dyaw); DX.apply_frame(dmodels, items, fo - 1)
        if VEG is not None: VEG.set_time(fo / FPS_)
        t_set = time.time() - tw
        if first:
            settle(app, 10)
            for _ in range(3): app.update(); rep.orchestrator.step(rt_subframes=4)
            first = False
        ts = time.time(); app.update(); rep.orchestrator.step(rt_subframes=RTS); t_step = time.time() - ts
        t1 = time.time()
        rgb = np.asarray(A0["rgb"].get_data())[..., :3].astype(np.uint8); dep = np.asarray(A0["distance_to_image_plane"].get_data(), np.float32)
        hdr = np.asarray(HDRA.get_data())[..., :3].astype(np.float16)
        sd = A0["instance_id_segmentation_fast"].get_data(); seg = np.asarray(sd["data"]).astype(np.int64); lab = sd["info"]["idToLabels"]
        cp = A0["camera_params"].get_data(); camd = {"cameraViewTransform": np.asarray(cp["cameraViewTransform"], float).ravel().tolist(), "cameraProjection": np.asarray(cp["cameraProjection"], float).ravel().tolist()}
        t_fetch = time.time() - t1; t2 = time.time()
        m32, md32, full, bad, rmax = IDM.to_masks(seg, lab, dx2id, NDR)
        cg = G.camera(camd, W, H); P = plan.positions_t(fo); uv, z = G.project(cg, P)
        uvm, _ = G.project(cg, plan.positions_t(fo - 1)); uvp, _ = G.project(cg, plan.positions_t(fo + 1)); vel = (uvp - uvm) / 2.0
        cnt = np.bincount(m32.ravel(), minlength=NDR + 1)[1:NDR + 1]
        inimg = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ci = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, W - 1); cj = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, H - 1)
        dc = dep[cj, ci]; mc = m32[cj, ci].astype(np.int64); ids_ = np.arange(1, NDR + 1)
        covered = inimg & np.isfinite(dc) & (dc > 0) & (dc < z - np.maximum(0.5, 0.02 * z))
        occl = np.where(~inimg, -1, np.where(covered & (mc > 0) & (mc != ids_), 2, np.where(covered, 1, 0))).astype(np.int8)
        vis4 = int((cnt >= 4).sum()); ign = int(((cnt >= 1) & (cnt <= 3)).sum())
        dxs = []
        if items:
            cntd = np.bincount(md32.ravel(), minlength=len(items) + 1)[1:]
            Pd = np.stack([it["pos"][fo - 1] for it in items]); uvd, zd = G.project(cg, Pd)
            dxs = [dict(id=j + 1, cls=items[j]["cls"], center_px=[round(float(uvd[j, 0]), 2), round(float(uvd[j, 1]), 2)], depth_m=round(float(zd[j]), 2), mask_px=int(cntd[j]),
                        pos_w=[round(float(x), 3) for x in Pd[j]]) for j in range(len(items))]
        t_lab = time.time() - t2; t3 = time.time()
        Image.fromarray(rgb).save(os.path.join(OUT, "rgb_raw", f"{fo:06d}.png")); np.save(os.path.join(OUT, "hdr", f"{fo:06d}.npy"), hdr)
        np.savez_compressed(os.path.join(OUT, "depth", f"{fo:06d}.npz"), depth=dep)
        IDM.save_mask(IDM.mask_path(OUT, fo), m32); IDM.save_mask(IDM.mask_path(OUT, fo, "masks_dx"), md32)
        back = IDM.read(OUT, fo).astype(np.int64); png_ok = bool(np.array_equal(back, full))      # lossless round trip of the 32-bit mask
        if want16: IDM.save_png16(os.path.join(OUT, "masks16", f"{fo:06d}.png"), m32)
        if MODE == "preview" or fo % 10 == 1: Image.fromarray(colorize(m32)).save(os.path.join(OUT, "falsecolor", f"{fo:06d}.png"))
        np.savez_compressed(os.path.join(OUT, "drones", f"{fo:06d}.npz"), center_px=uv.astype(np.float32), depth_m=z.astype(np.float32), in_image=inimg, mask_px=cnt.astype(np.int32),
                            vel_px=vel.astype(np.float32), pos_w=P.astype(np.float32), occl=occl)
        t_io = time.time() - t3; vnow = gpu_mb()
        rec = dict(frame=fo, camera=dict(K=np.round(cg["K"], 6).tolist(), R=np.round(cg["R"], 9).tolist(), t=np.round(cg["t"], 6).tolist()), n_drones=NDR,
                   n_visible=vis4, n_ignore=ign, n_any_px=int((cnt > 0).sum()), n_in_image=int(inimg.sum()), n_occluded_scene=int(((occl == 1) & (cnt == 0)).sum()), n_occluded_drone=int(((occl == 2) & (cnt == 0)).sum()),
                   mask_max_id=int(m32.max()), mask_dtype=IDM.MASK_DTYPE, mask_roundtrip_exact=png_ok, mask_png16=bool(want16), unmatched_drone_paths=bad, raw_seg_max_id=rmax, idToLabels_entries=len(lab),
                   distractors=dxs, timing=dict(set_pose_s=round(t_set, 3), step_s=round(t_step, 3), fetch_s=round(t_fetch, 3), label_s=round(t_lab, 3), io_s=round(t_io, 3), wall_s=round(time.time() - tw, 3)),
                   vram_mb=vnow, rss_mb=rss_mb())
        json.dump(rec, open(os.path.join(OUT, "frames", f"{fo:06d}.json"), "w"), separators=(",", ":"))
        log("VALSET frame", JB["cam"], fo, json.dumps(dict(rec["timing"], n_visible=vis4, n_any_px=rec["n_any_px"], max_id=rec["mask_max_id"], mask_ok=png_ok, vram_mb=vnow, rss_mb=rec["rss_mb"])))
        SUMMARY.append(dict(cam=JB["cam"], frame=fo, **rec["timing"], vram_mb=vnow))
json.dump(dict(INFO, frames=SUMMARY), open(os.path.join(OUTR, "render_run_%d.json" % os.getpid()), "w"), indent=1, default=float)
log("VALSET DONE", len(SUMMARY), "frames")
