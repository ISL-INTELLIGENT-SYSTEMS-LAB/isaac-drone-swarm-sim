"""Validation-set driver (plain Python 3 + numpy / scipy / Pillow; Isaac Sim's own python works).
  setup      sky (download or --sky-src, then de-sun), cameras.json, config_used.json, plan dry-run   [no GPU]
  dry-run    plan every clip offline and print in-frame fraction / drone size / clearance          [no GPU]
  preview    ONE frame per camera and weather (cruise formation, the clip drone count), one Isaac process [GPU]
  render     clips, one Isaac process per clip; frames already on disk are skipped (resumable)     [GPU]
  post       photographic post (rgb/), all ids motion-blurred                                       [CPU]
  finalize   frames.jsonl + manifest.json per clip, label check, GT v2, mp4, splits/validation.json [CPU]
  status     what is rendered / post-processed / checked
Weather: every clip has a weather variant (config "weather", real HDRIs); --weather overrides it (render) or picks the preview variants.
Common: --out DIR (default <package>/out), --gpu N, --clips a,b, --n N, --frames F, --res WxH, --quality max|preview, --isaac <python>
The drone count / frames / resolution of an output folder are fixed by its config_used.json (written by the first setup / render)."""
import os, sys, json, time, glob, shutil, argparse, subprocess, platform, datetime
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE); REPO = os.path.dirname(PKG)
sys.path.insert(0, HERE)
import valset_spec as VSS, idmap as IDM
GEN = os.path.join(REPO, "data_collection_v2", "tools", "gen_fma_v2.py")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def apply_overrides(a):
    if a.n: os.environ["VS_N"] = str(a.n); os.environ["VS_N_FORCE"] = "1"
    if a.frames: os.environ["VS_FRAMES"] = str(a.frames)
    if a.res: os.environ["VS_RES"] = a.res
    if a.clips: os.environ["VS_CLIPS"] = a.clips


def config_for(out, a, write=True):
    """config of this output folder: config_used.json if it exists (overrides must agree), else valset.json + overrides."""
    cu = os.path.join(out, "config_used.json"); cfg = VSS.load_config(a.config)
    if os.path.exists(cu):
        old = json.load(open(cu))
        for k in ("n_drones", "frames", "resolution", "seed", "fps"):
            if old[k] != cfg[k] and (a.n or a.frames or a.res or a.config):
                raise SystemExit(f"{out} was set up with {k}={old[k]}, this run asks for {cfg[k]}: use another --out")
        old.pop("written", None); cfg = old
    if a.quality: cfg = dict(cfg, renderer=dict(cfg["renderer"], quality=a.quality, renderer="PathTracing" if a.quality == "max" else "RayTracedLighting"))
    if write:
        os.makedirs(out, exist_ok=True); cfg2 = dict(cfg); cfg2["written"] = datetime.datetime.now().isoformat(timespec="seconds")
        json.dump(cfg2, open(cu, "w"), indent=1)
    return cfg


def selected_clips(cfg, a):
    cl = [dict(c, clip_id=VSS.clip_id(c), seed=VSS.clip_seed(cfg, c)) for c in cfg["clips"]]
    sel = [x for x in (a.clips or "").split(",") if x]
    if sel:
        known = {c["clip_id"] for c in cl}; bad = [s for s in sel if s not in known]
        if bad: raise SystemExit(f"unknown clip ids {bad}; known: {sorted(known)}")
        cl = [c for c in cl if c["clip_id"] in sel]
    if a.shard:
        i, n = [int(x) for x in a.shard.split("/")]; cl = [c for k, c in enumerate(cl) if k % n == i]
    return cl


def cameras_for(cfg, out):
    p = os.path.join(out, "cameras.json")
    if os.path.exists(p): return json.load(open(p))
    cams = {k: VSS.cam_json(v) for k, v in VSS.cameras(cfg).items()}; json.dump(cams, open(p, "w"), indent=1); return cams


def sky_for(cfg, a, names=None):
    """{weather: job entry} for the given weather variants (default: all): sky downloaded / copied and de-sunned once (assets/skies)."""
    import fetch_sky
    ref = None; out = {}
    for w in (names or VSS.weather_names(cfg)):
        nosun, js = fetch_sky.ensure_sky(cfg, w, src=a.sky_src, log=log); v = fetch_sky.variant(cfg, w)
        if ref is None:
            _, _, _, jref = fetch_sky.sky_paths(fetch_sky.variant(cfg, cfg["weather"]["default"]))
            if not os.path.exists(jref): fetch_sky.ensure_sky(cfg, cfg["weather"]["default"], src=a.sky_src, log=log)
            ref = float(json.load(open(jref))["sun_to_sky_horizontal_ratio"])
        out[w] = dict(sky_hdr=os.path.abspath(nosun), sky_json=os.path.abspath(js), hdri=v["hdri"], url=v["url"], license=v["license"],
                      sun_az_pref=v.get("sun_az_pref", cfg["light"]["sun_az_deg"]), post=v.get("post") or {}, ratio_ref=ref, sun_override=v.get("sun_override"), keep_peak_out=bool(v.get("keep_peak_out", False)))
    return out


def isaac_cmd(a):
    py = a.isaac or os.environ.get("ISAAC_PY") or (os.path.expanduser("~/isaacsim/python.sh") if platform.system() != "Windows" else None)
    if not py: raise SystemExit("give --isaac <Isaac Sim python> (Linux: ~/isaacsim/python.sh)")
    return [py]


def run_isaac(a, cfg, job, tag, out):
    os.makedirs(os.path.join(out, "logs"), exist_ok=True); os.makedirs(os.path.join(out, "_jobs"), exist_ok=True)
    jp = os.path.join(out, "_jobs", f"{tag}.json"); json.dump(job, open(jp, "w"), indent=1)
    R = cfg["renderer"]; W, H = cfg["resolution"]
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONDONTWRITEBYTECODE="1", FMA_SHOWCASE="1", SHOW_SCRIPT=os.path.join(HERE, "render_clip.py"),
               SHOW_W=str(W), SHOW_H=str(H), NO_SEG="0", NCAM="1", COLOR_MODE="none", QUALITY=R["quality"], VS_JOB=jp, VS_GEN=GEN, VS_GPU=str(a.gpu),
               GRASS=str(R.get("grass", 1)), PT_DENOISE="1" if R.get("denoiser", True) else "0")
    if R["quality"] == "max":
        env.update(RENDERER="PathTracing", PT_SPP=str(R["pt_spp"]), RT=str(R["rt_subframes"]), PT_BOUNCES=str(R["pt_bounces"]), GROUND_RES=R["ground_res"])
    else:   # preview quality (RTX real-time): check images only
        env.update(RENDERER="RayTracedLighting", RT="4", GROUND_RES="2k")
    for k in ("SEED",): env.pop(k, None)
    cmd = isaac_cmd(a) + [os.path.join(HERE, "isaac_entry.py")]; lp = os.path.join(out, "logs", f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log("isaac", tag, "gpu", a.gpu, "log", lp)
    if a.dry_run: log("dry run: would run", " ".join(cmd)); return 0
    t0 = time.time()
    with open(lp, "w") as fh: rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.dirname(GEN))
    txt = open(lp, errors="replace").read()
    if rc == 0 and "VALSET DONE" not in txt: rc = 3      # Kit can exit 0 after a Python error in the hook script
    log("isaac", tag, "exit", rc, f"{time.time() - t0:.0f} s")
    if rc != 0:
        tail = open(lp, errors="replace").read().splitlines()[-25:]; log("last log lines:\n" + "\n".join(tail))
    return rc


def base_job(a, cfg, out, mode, weathers=None):
    return dict(tools_dir=HERE, cfg=cfg, mode=mode, gpu=a.gpu, weathers=sky_for(cfg, a, weathers), cameras=cameras_for(cfg, out), cache=os.path.join(out, "_cache"))


def weather_list(cfg, a):
    if not a.weather: return [cfg["weather"]["default"]]
    ws = VSS.weather_names(cfg) if a.weather == "all" else a.weather.split(",")
    for w in ws: VSS.clip_weather(cfg, {}, w)
    return ws


def cmd_setup(a, out):
    cfg = config_for(out, a); sky_for(cfg, a); cams = cameras_for(cfg, out)
    for c in selected_clips(cfg, a): log(f"clip {c['clip_id']:26s} weather {VSS.clip_weather(cfg, c, a.weather if a.weather != 'all' else None)}")
    for k, v in cams.items(): log(f"camera {k:14s} eye {v['eye']} pitch {v['pitch_deg']} yaw {v['yaw_deg']} hfov {v['hfov_deg']} {v.get('placement', {})}")
    return cmd_dry(a, out)


def cmd_dry(a, out):
    cfg = config_for(out, a); env = dict(os.environ, VS_FRAMES=str(cfg["frames"]), VS_RES="%dx%d" % tuple(cfg["resolution"]))
    if a.clips: env["VS_CLIPS"] = a.clips
    return subprocess.call([sys.executable, os.path.join(HERE, "valset_spec.py"), "dry-run", "--out", out], env=env)


def cmd_preview(a, out):
    """one frame per (weather, camera): out/preview/<weather>/<camera>/ and out/preview/<weather>/<camera>.png. --weather a,b | all (default: the default weather)."""
    cfg = config_for(out, a); cams = a.cameras.split(",") if a.cameras else list(cfg["cameras"]); ws = weather_list(cfg, a)
    pj = [(w, c) for w in ws for c in cams]
    if a.pairs:                       # explicit (camera:weather) pairs, e.g. the 20-camera set of config "preview_set"
        pj = [(p.split(":")[1], p.split(":")[0]) for p in a.pairs.split(",")]
        for w, c in pj: VSS.clip_weather(cfg, {}, w); assert c in cfg["cameras"], c
    if a.preview_clip:                # one clip's own motion on --frame-list frames: out/preview/<weather>/<clip_id>/
        c = [x for x in VSS.clips(cfg) if x["clip_id"] == a.preview_clip][0]; w = VSS.clip_weather(cfg, c)
        job = base_job(a, cfg, out, "preview", [w]); fl = [int(x) for x in (a.frame_list or "1").split(",")]
        job.update(out=os.path.join(out, "preview"), preview_jobs=[(w, c["camera"])], preview_clip=c, preview_frames=fl); os.makedirs(job["out"], exist_ok=True)
        rc = run_isaac(a, cfg, job, f"previewclip_{c['clip_id']}_gpu{a.gpu}", out)
        if rc == 0 and not a.no_post:
            d = os.path.join(out, "preview", w, c["clip_id"]); subprocess.call([sys.executable, os.path.join(HERE, "post_fx.py"), d, "-j", "1", "--exp", str((cfg["cameras"].get(c["camera"]) or {}).get("post_exp", "auto"))])
        return rc
    if a.shard: i, n = [int(x) for x in a.shard.split("/")]; pj = [p for k, p in enumerate(pj) if k % n == i]
    todo = [(w, c) for w, c in pj if not glob.glob(os.path.join(out, "preview", w, c, "frames", "*.json"))]
    if not todo: log("preview: every (weather, camera) already has its frame (delete out/preview/<weather>/<camera> to redo)"); return 0
    job = base_job(a, cfg, out, "preview", sorted({w for w, _ in todo}))
    job.update(out=os.path.join(out, "preview"), preview_jobs=todo, preview_frame=a.preview_frame); os.makedirs(job["out"], exist_ok=True)
    rc = run_isaac(a, cfg, job, f"preview_gpu{a.gpu}", out)
    if rc == 0 and not a.dry_run and not a.no_post:
        for w, c in todo:
            d = os.path.join(out, "preview", w, c); subprocess.call([sys.executable, os.path.join(HERE, "post_fx.py"), d, "-j", "1", "--exp", str((cfg["cameras"].get(c) or {}).get("post_exp", "auto"))])
            for f in sorted(glob.glob(os.path.join(d, "rgb", "*.png"))): shutil.copy2(f, os.path.join(out, "preview", w, f"{c}.png"))
        log("preview images:", os.path.join(out, "preview", "<weather>", "<camera>.png"))
    return rc


def cmd_render(a, out):
    cfg = config_for(out, a); cl = selected_clips(cfg, a); rc_all = 0
    frames = [int(x) for x in a.frame_list.split(",")] if a.frame_list else None
    for c in cl:
        d = os.path.join(out, "clips", c["clip_id"]); want = frames or list(range(1, cfg["frames"] + 1))
        have = [f for f in want if os.path.exists(os.path.join(d, "frames", f"{f:06d}.json"))]
        if len(have) == len(want): log("clip", c["clip_id"], "already rendered", len(have), "frames"); continue
        wn = VSS.clip_weather(cfg, c, a.weather if a.weather != "all" else None)
        ri_ = os.path.join(d, "render_info.json")
        if os.path.exists(ri_) and json.load(open(ri_)).get("weather", {}).get("name", wn) != wn:
            raise SystemExit(f"{d} was rendered with another weather; use another --out for --weather {wn}")
        job = base_job(a, cfg, out, "clip", [wn]); job.update(out=d, clip=c, frames=frames, weather=wn); os.makedirs(d, exist_ok=True)
        log("clip", c["clip_id"], "weather", wn, "frames todo", len(want) - len(have), "of", len(want))
        rc = run_isaac(a, cfg, job, f"{c['clip_id']}_gpu{a.gpu}", out); rc_all = rc_all or rc
        if rc != 0 and not a.keep_going: return rc
    return rc_all


def cmd_post(a, out):
    cfg = config_for(out, a, write=False); rc = 0
    for c in selected_clips(cfg, a):
        d = os.path.join(out, "clips", c["clip_id"])
        if not os.path.isdir(os.path.join(d, "frames")): log("post: not rendered", c["clip_id"]); continue
        args = [sys.executable, os.path.join(HERE, "post_fx.py"), d, "-j", str(a.jobs)] + (["--frames", a.frame_list] if a.frame_list else [])
        rc = subprocess.call(args) or rc
    return rc


def git_rev():
    try: return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], timeout=10).decode().strip()
    except Exception: return None


def finalize_clip(a, cfg, d, cid):
    fr = sorted(glob.glob(os.path.join(d, "frames", "*.json")))
    if not fr: log("finalize: nothing rendered", cid); return False
    with open(os.path.join(d, "frames.jsonl"), "w") as fh:
        for p in fr: fh.write(json.dumps(json.load(open(p)), separators=(",", ":")) + "\n")
    ri = json.load(open(os.path.join(d, "render_info.json")))
    runs = [json.load(open(p)) for p in glob.glob(os.path.join(d, "render_run_*.json"))]
    walls = [f["wall_s"] for r in runs for f in r.get("frames", [])]; vr = [f["vram_mb"] for r in runs for f in r.get("frames", []) if f.get("vram_mb", -1) >= 0]
    lc = None
    if not a.no_check:
        import label_check; res = label_check.check_clip(d, a.sample); json.dump(res, open(os.path.join(d, "label_check.json"), "w"), indent=1)
        lc = dict(PASS=res["PASS"], frames_checked=res["frames_checked"], frames_failed=res["frames_failed"]); log("label check", cid, "PASS" if res["PASS"] else "FAIL", res["frames_failed"][:10])
    if not a.no_gt: subprocess.call([sys.executable, os.path.join(HERE, "build_gt_v2_valset.py"), d])
    if not a.no_gt: subprocess.call([sys.executable, os.path.join(HERE, "build_eval_gt.py"), d])   # spec metric GT: occupancy, density, spec polygons, spec lineage, strata
    n_rgb = len(glob.glob(os.path.join(d, "rgb", "*.png")))
    if a.mp4 and n_rgb and shutil.which("ffmpeg"):
        subprocess.call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(cfg["fps"]), "-start_number", str(int(os.path.basename(fr[0])[:6])), "-i", os.path.join(d, "rgb", "%06d.png"),
                         "-c:v", "libx264", "-crf", str(cfg["post"].get("crf", 20)), "-pix_fmt", "yuv420p", os.path.join(d, "clip.mp4")])
    gts = os.path.join(d, "gt_v2", "stats.json")
    man = dict(dataset=cfg["name"], split="validation", clip_id=cid, pattern=ri["pattern"], seed=ri["seed"], camera=ri["camera"], n_drones=ri["build"]["n_drones"],
               n_distractors=ri["n_distractors"], distractor_level=ri["distractor_level"], frames_total=ri["frames_total"], frames_rendered=len(fr), frames_post=n_rgb, fps=ri["fps"],
               resolution=ri["resolution"], weather=ri.get("weather"), far_forest=ri.get("far_forest"), renderer=dict(ri["renderer"], quality=ri["quality"], rt_subframes=ri["rt_subframes"]), light=ri["light"], exposure=ri["exposure"],
               post=json.load(open(os.path.join(d, "post", "exposure_lock.json"))) if os.path.exists(os.path.join(d, "post", "exposure_lock.json")) else None,
               drone_models=dict(models=ri["models"], tints=ri["tints"], counts=dict(models=ri["build"]["models"], tints=ri["build"]["tints"]), instance_check=ri["build"]["instance_check"]),
               events=[{k: v for k, v in e.items()} for e in ri["events"]], swarm_half_extent_m=ri["swarm_half_extent_m"],
               mask_format=IDM.MASK_FORMAT, mask_dtype=IDM.MASK_DTYPE, mask_png16=os.path.isdir(os.path.join(d, "masks16")),
               mask_bytes_median=int(sorted(os.path.getsize(p) for p in glob.glob(os.path.join(d, "masks", "*.npz")))[len(glob.glob(os.path.join(d, "masks", "*.npz"))) // 2]) if glob.glob(os.path.join(d, "masks", "*.npz")) else None,
               labels=dict(masks="masks/<frame>.npz, array 'ids' uint32 (H, W): 0 background, k = drone id k (1..n_drones); same id = same drone in every frame and camera of the set. "
                                 "Load: np.load(path)['ids']",
                           masks_dx="masks_dx/<frame>.npz, array 'ids' uint32: 0 background, j = distractor j (1..n_distractors, render_info.json distractors); separate id space, never in masks/",
                           masks16="masks16/<frame>.png: optional 16-bit PNG copy of masks/, only written when n_drones + n_distractors <= 65,535",
                           drones="drones/<frame>.npz: center_px (N,2), depth_m, in_image, mask_px, vel_px, pos_w, occl (-1 out of image, 0 clear, 1 scene in front, 2 drone in front); row k-1 = drone k",
                           frames_jsonl="one line per frame: camera K/R/t, counts (n_visible >= 4 px, n_ignore 1-3 px), distractors, timing",
                           gt_v2="gt_v2/: clusters.jsonl, drones_gt/<frame>.npz, lineage.json, stats.json (GT v2 rules, swarm_detection/gt_v2/GT_SPEC.md)",
                           rgb="rgb/<frame>.png = U-Net input (camera model post); rgb_clean/ without camera effects; rgb_raw/ renderer LDR"),
               timing=dict(frames_timed=len(walls), wall_s_median=round(sorted(walls)[len(walls) // 2], 1) if walls else None, wall_s_total=round(sum(walls), 1),
                           author_s=ri["build"]["author_s"], vram_mb_max=max(vr) if vr else None, gpu=ri.get("gpu")),
               label_check=lc, gt_v2_stats=json.load(open(gts)) if os.path.exists(gts) else None, code_commit=git_rev(),
               created=datetime.datetime.now().isoformat(timespec="seconds"))
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1, default=float); log("manifest", os.path.join(d, "manifest.json"))
    return lc is None or lc["PASS"]


def cmd_finalize(a, out):
    cfg = config_for(out, a, write=False); ok = True
    for c in selected_clips(cfg, a):
        d = os.path.join(out, "clips", c["clip_id"])
        if os.path.isdir(d): ok &= finalize_clip(a, cfg, d, c["clip_id"])
    if not a.clips: subprocess.call([sys.executable, os.path.join(HERE, "make_split.py"), out])
    if not a.clips: subprocess.call([sys.executable, os.path.join(HERE, "eval_index.py"), out])      # splits/eval_index.json: strata + event latency per clip
    return 0 if ok else 1


def cmd_status(a, out):
    cfg = config_for(out, a, write=False); F = cfg["frames"]
    print(f"{out}: N={cfg['n_drones']} frames/clip={F} res={cfg['resolution']} quality={cfg['renderer']['quality']}")
    for c in selected_clips(cfg, a):
        d = os.path.join(out, "clips", c["clip_id"]); n = lambda s, e: len(glob.glob(os.path.join(d, s, "*" + e)))
        lc = json.load(open(os.path.join(d, "label_check.json")))["PASS"] if os.path.exists(os.path.join(d, "label_check.json")) else "-"
        print(f"  {c['clip_id']:26s} rendered {n('frames', '.json'):3d}/{F}  post {n('rgb', '.png'):3d}  label_check {lc}  manifest {'yes' if os.path.exists(os.path.join(d, 'manifest.json')) else '-'}")
    pv = sorted(os.path.relpath(p, os.path.join(out, "preview"))[:-4] for p in glob.glob(os.path.join(out, "preview", "*", "*.png"))); print("  preview images:", pv or "-")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "dry-run", "preview", "render", "post", "finalize", "status"])
    ap.add_argument("--out", default=os.path.join(PKG, "out")); ap.add_argument("--config"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--clips"); ap.add_argument("--shard", help="i/n: this process takes clips (or preview cameras) i, i+n, ... (two GPUs: 0/2 and 1/2)")
    ap.add_argument("--n", type=int); ap.add_argument("--frames", type=int, help="frames per clip"); ap.add_argument("--res", help="WxH")
    ap.add_argument("--frame-list", help="render / post only these frames (1-based), e.g. 1,2"); ap.add_argument("--quality", choices=["max", "preview"])
    ap.add_argument("--cameras"); ap.add_argument("--pairs", help="preview: camera:weather,camera:weather,... (instead of weather x camera)"); ap.add_argument("--preview-frame", type=int); ap.add_argument("--preview-clip", help="preview: render this clip's own motion on --frame-list frames (one Isaac process)"); ap.add_argument("--no-post", action="store_true")
    ap.add_argument("--isaac"); ap.add_argument("--sky-src"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=6); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--no-gt", action="store_true"); ap.add_argument("--mp4", action="store_true")
    ap.add_argument("--weather", help="preview: weather variants a,b or all (default: the default variant); render: override every selected clip's weather (needs its own --out)")
    a = ap.parse_args(); out = os.path.abspath(a.out); apply_overrides(a)
    fn = dict(setup=cmd_setup, preview=cmd_preview, render=cmd_render, post=cmd_post, finalize=cmd_finalize, status=cmd_status)
    fn["dry-run"] = cmd_dry
    sys.exit(fn[a.cmd](a, out) or 0)


if __name__ == "__main__":
    main()
