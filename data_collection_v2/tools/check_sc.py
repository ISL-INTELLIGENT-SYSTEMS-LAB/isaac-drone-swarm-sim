"""Offline check of the sequence designs (no Isaac Sim, no GPU): runs the generator's own camera / flight-path code for every
single still camera sequence (sequences/sc_*.json) and checks the result. Needs numpy and opencv-python (the generator imports them).
  python tools/check_sc.py                    every sc_* sequence: table + checks (writes nothing)
  python tools/check_sc.py --ids sc_orbit_00  only these
  python tools/check_sc.py --main --hash out.json   also hash the 72 main sequences (camera rigs + flight paths) to compare two code versions
Checks per sequence: one camera, tripod 1-2 m above the ground and clear of trunks / crowns, drones above the crown keep-out
(tree top + 2 m) unless the pattern flies between the trunks, no two drones closer than 1 m, drones in the camera's view in part of the clip,
orbit: distance to the lens, treeline: fraction of drone-frames whose line of sight crosses a tree crown (rough occlusion estimate)."""
import os, sys, types, json, math, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__))

class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return _Any()
class _Any:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Any()
    def __getattr__(self, name): return _Any()
    def __iter__(self): return iter(())

def load_generator(path):
    """execute the generator up to its stage section with Isaac Sim / USD stubbed out; returns its namespace."""
    for m in ("isaacsim", "omni", "omni.usd", "omni.replicator", "omni.replicator.core", "pxr", "common"):
        sys.modules.setdefault(m, _Stub(m))
    sys.modules["common"].log = lambda *a, **k: None
    if "distractors" not in sys.modules:
        try: import distractors  # noqa: F401  (imports pxr: stubbed)
        except Exception: sys.modules["distractors"] = _Stub("distractors")
    src = open(path, encoding="utf-8").read(); cut = src.index("# ---------------- stage ----------------")
    ns = {"__file__": os.path.abspath(path), "__name__": "gen_fma_v2_check"}
    exec(compile(src[:cut], path, "exec"), ns); return ns

def in_view(cam, X, W, H):
    eye = np.asarray(cam["eye"], float); fwd = unit(np.asarray(cam["tgt"], float) - eye); rt, up, _ = G_basis(fwd)
    q = X - eye; z = q @ fwd; x = q @ rt; y = q @ up; tx = math.tan(math.radians(cam["hfov"]) / 2); ty = tx * H / W
    return (z > 0.5) & (np.abs(x) < tx * z) & (np.abs(y) < ty * z)

def main():
    global np, unit, G_basis
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", default=os.path.join(HERE, "gen_fma_v2.py")); ap.add_argument("--ids", default="")
    ap.add_argument("--main", action="store_true"); ap.add_argument("--hash", default=""); ap.add_argument("--no-sc", action="store_true")
    a = ap.parse_args(); sys.path.insert(0, HERE)
    ns = load_generator(a.gen); import numpy as np_; np = np_; unit = ns["unit"]; G_basis = ns["basis"]
    W, H, FPS, top_at = ns["W"], ns["H"], ns["FPS"], ns["top_at"]
    SPECS = ns["SPECS"]; want = [x for x in a.ids.split(",") if x]
    sc = [] if a.no_sc else [s for s in SPECS if s.get("single_cam") and (not want or s["seq_id"] in want)]
    problems = []; rows = []
    for sp in sc:
        rng = np.random.default_rng(sp["seed"]); N = ns["n_drones"](sp, rng); rig = ns["design_rig"](sp, rng)
        Pos, grp, ev = ns["design_motion"](sp, rig, N, rng); F = sp["frames"]; cam = rig["cams"][0]; eye = np.asarray(cam["eye"], float)
        bad = []
        if len(rig["cams"]) != 1: bad.append(f"{len(rig['cams'])} cameras")
        if Pos.shape != (F, N, 3) or not np.isfinite(Pos).all(): bad.append("bad positions")
        if not 0.99 <= eye[2] <= 2.01: bad.append(f"tripod height {eye[2]:.2f}")
        if not ns["trunk_clear"](eye): bad.append("tripod at a trunk")
        fd = ns["foliage_dist"](eye)
        if fd < 2.0: bad.append(f"leaves {fd:.2f} m from the lens")
        keep = top_at(Pos) - Pos[..., 2]; worst = float(keep.max())
        if worst > 0.05: bad.append(f"drone {worst:.2f} m inside the crown keep-out")
        if Pos[..., 2].min() < 1.0: bad.append("drone below 1 m")
        dmin = 99.0
        for f in range(0, F, 5):
            if N > 1:
                D = np.linalg.norm(Pos[f][:, None] - Pos[f][None], axis=2) + np.eye(N) * 1e9; dmin = min(dmin, float(D.min()))
        if dmin < 0.75: bad.append(f"drones {dmin:.2f} m apart")
        vis = in_view(cam, Pos, W, H); fr_vis = float(vis.any(1).mean())
        if fr_vis < (0.15 if sp["edge_mode"] == "orbit" else 0.4): bad.append(f"drones in view in only {fr_vis:.0%} of the frames")   # orbit: behind the camera for part of the turn
        lens = float(np.linalg.norm(Pos - eye, axis=-1).min())
        if sp["edge_mode"] == "orbit" and lens < 10.0: bad.append(f"drone {lens:.1f} m from the lens")
        occ = None
        if sp["edge_mode"] == "treeline":
            hits = tot = 0
            for f in range(0, F, 10):
                for n in range(0, N, max(1, N // 12)):
                    if vis[f, n]: tot += 1; hits += int(not ns["sight_clear"](eye, Pos[f, n]))
            occ = hits / max(1, tot)
            if tot and not 0.02 <= occ <= 0.98: bad.append(f"line of sight through crowns {occ:.0%} (want partial occlusion)")
        e0 = ev[0] if ev else {}
        rows.append((sp["seq_id"], sp["batch"], ns["CAT"].pattern_of(sp) + ("/" + sp["treeline_mode"] if sp.get("treeline_mode") else ""), sp["cam_view"], sp["sky"], sp["overlay"],
                     sp["density"], N, F, round(float(eye[2]), 2), round(float(ns["edge_x"](float(eye[1])) - eye[0]), 1), round(fr_vis, 2), None if occ is None else round(occ, 2), round(lens, 1),
                     e0.get("type", "-"), e0.get("turns_completed_by_whole_formation", ""), "; ".join(bad) or "ok"))
        if bad: problems.append((sp["seq_id"], bad))
    if rows:
        hdr = ("seq_id", "batch", "pattern", "cam_view", "sky", "overlay", "dens", "N", "frames", "tripod_m", "edge_dist_m", "frac_frames_in_view", "los_through_crowns", "min_lens_dist_m", "event", "turns", "check")
        print("\t".join(hdr))
        for r in rows: print("\t".join(str(x) for x in r))
    if a.main or a.hash:
        hs = {}
        for sp in [s for s in SPECS if not s.get("single_cam")]:
            rng = np.random.default_rng(sp["seed"]); N = ns["n_drones"](sp, rng); rig = ns["design_rig"](sp, rng); Pos, grp, ev = ns["design_motion"](sp, rig, N, rng)
            h = hashlib.sha1(); h.update(np.round(Pos, 5).tobytes()); h.update(np.asarray(grp).tobytes())
            for c in rig["cams"]: h.update(np.round(np.r_[c["eye"], c["tgt"], c["hfov"]], 6).tobytes())
            hs[sp["seq_id"]] = h.hexdigest()[:16]
        print(f"main sequences hashed: {len(hs)}")
        if a.hash: json.dump(hs, open(a.hash, "w"), indent=1)
    print(f"{len(rows)} single-camera sequence(s) checked, {len(problems)} with problems")
    for sid, b in problems: print("PROBLEM", sid, "; ".join(b))
    sys.exit(1 if problems else 0)

if __name__ == "__main__":
    main()
