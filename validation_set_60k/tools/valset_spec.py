"""Validation-set definition: config/valset.json -> cameras, clips (pattern x camera), per-clip seeds, plans.
CLI (no Isaac needed):
  python valset_spec.py list                 clips, cameras, seeds
  python valset_spec.py dry-run [--out DIR]  plan every clip offline (motion, in-frame fraction, drone size in px, clearance) and
                                             check the id budget; writes DIR/plans/<clip>.json
Overrides (env): VS_N (drone count), VS_FRAMES (frames per clip), VS_CLIPS (comma list of clip ids), VS_CONFIG (config path)."""
import os, sys, json, zlib, math, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from park_geom import Park, resolve_cameras, intrinsics, dir_from
from swarm_motion import Plan, PATTERNS

PKG = os.path.dirname(HERE)
MAX_ID = 1_000_000          # drone ids are uint32 in the masks (idmap.MAX_DRONES)
MAX_CLIP_DRONES = 200_000   # hard cap per clip (Dec 14): any clip above this is refused at plan load


def load_config(path=None):
    cfg = json.load(open(path or os.environ.get("VS_CONFIG") or os.path.join(PKG, "config", "valset.json")))
    if os.environ.get("VS_N"): cfg["n_drones"] = int(os.environ["VS_N"]); cfg["_n_override"] = True   # --n / VS_N: one count for every clip
    if os.environ.get("VS_FRAMES"): cfg["frames"] = int(os.environ["VS_FRAMES"])
    if os.environ.get("VS_RES"): cfg["resolution"] = [int(x) for x in os.environ["VS_RES"].lower().split("x")]
    assert 1 <= cfg["n_drones"] <= MAX_ID, f"n_drones must be 1..{MAX_ID}"
    return cfg


def clip_id(c): return f"{c['pattern']}__{c['camera']}"


def clip_n(cfg, c):
    """drone count of a clip: clip["n_drones"] if the clip sets one, else cfg["n_drones"]. A global override (--n / VS_N) wins over both."""
    n = int(cfg["n_drones"]) if cfg.get("_n_override") or c.get("n_drones") is None else int(c["n_drones"])
    assert 1 <= n <= MAX_ID, f"{clip_id(c)}: n_drones must be 1..{MAX_ID}, got {n}"
    if n > MAX_CLIP_DRONES: raise ValueError(f"{clip_id(c)}: n_drones {n} is over the {MAX_CLIP_DRONES:,} per-clip cap")
    return n


def clip_seed(cfg, c): return (int(cfg["seed"]) ^ zlib.crc32(clip_id(c).encode())) & 0x7FFFFFFF


def clips(cfg):
    out = [dict(c, clip_id=clip_id(c), seed=clip_seed(cfg, c)) for c in cfg["clips"]]
    sel = [x for x in os.environ.get("VS_CLIPS", "").split(",") if x]
    if sel:
        known = {c["clip_id"] for c in out}; bad = [s for s in sel if s not in known]
        assert not bad, f"unknown clip ids {bad}; known: {sorted(known)}"
        out = [c for c in out if c["clip_id"] in sel]
    for c in out: assert c["pattern"] in PATTERNS and c["camera"] in cfg["cameras"], c
    return out


_PARK = None
def park():
    global _PARK
    if _PARK is None: _PARK = Park()
    return _PARK


def sun_dir(cfg):
    """(elevation, azimuth) of the sun: elevation from the de-sunned sky json when it exists, else the expected value."""
    el = cfg["light"]["expected_sun_el_deg"]
    return (el, cfg["light"]["sun_az_deg"])


def weather_names(cfg):
    return list(cfg["weather"]["variants"])


def clip_weather(cfg, clip, override=None):
    """weather variant of a clip: --weather override, else the clip's "weather" in the config, else the default."""
    w = override or clip.get("weather") or cfg["weather"]["default"]
    if w not in cfg["weather"]["variants"]: raise SystemExit(f"unknown weather {w}; known: {weather_names(cfg)}")
    return w


def sun_az_for(el, pref, fwd, hfov, has_sun=True, step=5.0):
    """sun azimuth for a weather variant and camera: the azimuth closest to pref (the approved clip's 343.091 deg) that keeps the sun
    (elevation el, from the HDRI) out of and away from the camera view (park_geom.sun_ok). No direct sun (overcast): pref."""
    from park_geom import sun_ok
    if not has_sun: return float(pref), 0.0
    for k in range(0, int(360 / step) // 2 + 1):
        for d in ((0.0,) if k == 0 else (k * step, -k * step)):
            az = (float(pref) + d) % 360.0
            if sun_ok(fwd, hfov, (el, az)): return az, d
    raise RuntimeError("no sun azimuth keeps the sun out of view")


def cameras(cfg):
    W, H = cfg["resolution"]; return resolve_cameras(park(), cfg["cameras"], W, H, sun=sun_dir(cfg))


def make_plan(cfg, clip, cams=None):
    cams = cams or cameras(cfg); W, H = cfg["resolution"]
    return Plan(clip_n(cfg, clip), cfg["frames"], cfg["fps"], cams[clip["camera"]], W, H, clip["pattern"], clip["seed"], park(),
                spacing=float(cfg.get("drone_spacing_m", 2.0)), params=clip.get("params"))


def cam_json(c):
    return dict(name=c["name"], kind=c["kind"], family=c["family"], eye=[round(float(x), 3) for x in c["eye"]], tgt=[round(float(x), 3) for x in c["tgt"]],
                hfov_deg=c["hfov"], pitch_deg=round(math.degrees(math.asin(float(c["fwd"][2]))), 2), yaw_deg=round(math.degrees(math.atan2(c["fwd"][1], c["fwd"][0])), 2),
                swarm_dist_m=c["swarm_dist_m"], sun_angle_deg=c.get("sun_angle_deg"), placement=c.get("placement", {}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["list", "dry-run", "cameras"]); ap.add_argument("--out", default=None)
    a = ap.parse_args(); cfg = load_config(); cl = clips(cfg)
    if a.cmd == "list":
        for c in cl: print(f"{c['clip_id']:28s} seed {c['seed']:>10d}  n_drones {clip_n(cfg, c):>7d}  params {c.get('params', {})}")
        print(f"{len(cl)} clips x {cfg['frames']} frames, default {cfg['n_drones']} drones, {sum(clip_n(cfg, c) for c in cl)} drone-clips, "
              f"{cfg['resolution'][0]}x{cfg['resolution'][1]}"); return
    cams = cameras(cfg)
    if a.cmd == "cameras":
        print(json.dumps({k: cam_json(v) for k, v in cams.items()}, indent=1)); return
    out = a.out or os.path.join(os.getcwd(), "valset_out"); os.makedirs(os.path.join(out, "plans"), exist_ok=True); ok = True
    print(f"dry run: {len(cl)} clips, default N={cfg['n_drones']}{' (global override)' if cfg.get('_n_override') else ''}, max id <= {MAX_ID}, {cfg['frames']} frames, {cfg['resolution']}")
    print(f"{'clip_id':26s} {'N':>7s}  groups  in-frame     span px med  min cam dist  clearance  lift")
    for c in cl:
        t0 = time.time(); p = make_plan(cfg, c, cams); sm = p.summary()
        rec = dict(clip_id=c["clip_id"], pattern=c["pattern"], camera=cam_json(cams[c["camera"]]), seed=c["seed"], n_drones=p.N, n_groups=p.G, frames=p.F,
                   events=p.events, drone_motion=p.motion_info(), swarm_half_extent_m=[round(float(x), 1) for x in p.ext], max_lift_m=round(float(p.lift.max()), 2), per_frame=sm, plan_s=round(time.time() - t0, 2))
        json.dump(rec, open(os.path.join(out, "plans", c["clip_id"] + ".json"), "w"), indent=1)
        fin = [s["in_image_frac"] for s in sm]; clr = min(s["min_clearance_m"] for s in sm)
        warn = []
        if max(fin) < 0.2: warn.append("swarm mostly out of frame")
        if clr < -1e-6: warn.append(f"clearance {clr} m < 0")
        ok &= not warn
        print(f"{c['clip_id']:26s} {p.N:7d}  groups {p.G:3d}  in-frame {min(fin):.2f}-{max(fin):.2f}  span px med {sm[len(sm)//2]['span_px_median']}  "
              f"min cam dist {min(s['min_cam_dist_m'] for s in sm):6.1f} m  clearance {clr:5.2f} m  lift {p.lift.max():5.1f} m  {time.time()-t0:4.1f}s  {' / '.join(warn)}")
    print("DRY_RUN_OK" if ok else "DRY_RUN_WARNINGS"); sys.exit(0)


if __name__ == "__main__":
    main()
