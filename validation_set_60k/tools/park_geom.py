"""Pure-numpy park geometry for the validation set (no Isaac needed): tree keep-out height map, forest edge, clearings,
tree-crown ray tests and the camera presets. Mirrors the helpers of data_collection_v2/tools/gen_fma_v2.py (top_at, edge_x,
sky_open, trunk_clear, foliage_dist) so trajectories and cameras can be planned and checked offline (--dry-run)."""
import os, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
REPO = os.path.dirname(PKG)
DC2 = os.path.join(REPO, "data_collection_v2")


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def dir_from(el_deg, az_deg):
    e, a = math.radians(el_deg), math.radians(az_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def basis(fwd):
    """camera basis like gen_fma_v2.basis: right, up, forward (z-up world)."""
    fwd = unit(fwd); up0 = np.array([0, 0, 1.0]) if abs(fwd[2]) < 0.995 else np.array([0, 1.0, 0])
    rt = unit(np.cross(fwd, up0)); up = np.cross(rt, fwd); return rt, up, fwd


class Park:
    def __init__(self, layout_path=None):
        layout_path = layout_path or os.path.join(DC2, "assets", "park", "park_layout.json")
        P = json.load(open(layout_path)); self.layout = P
        self.T = np.array([[t["x"], t["y"], t["height_m"]] for t in P["trees"]])
        self.CR = np.array([t.get("crown_r_m", 0.3 * t["height_m"]) for t in P["trees"]])
        self.CB = np.array([t.get("crown_base_m", 0.25 * t["height_m"]) for t in P["trees"]])
        self.CON = np.array([t["species"] in ("Douglas_Fir", "Eastern_Hemlock", "Red_Cedar") for t in P["trees"]])
        self.clearings = [c for c in P.get("clearings", []) if c["kind"] == "camera_band"]
        self.ey, self.ex = np.array(P["forest_edge"]["y"]), np.array(P["forest_edge"]["x"])
        self.field_end = float(P["field"]["x_min"])
        top = np.zeros((900, 900), np.float32)   # same keep-out map as gen_fma_v2 TOP: tree top + 2 m within crown radius + 1.2 m
        for (tx, ty, th), cr in zip(self.T, self.CR):
            r = cr + 1.2; i0, i1 = int(max(0, ty + 450 - r)), int(min(899, ty + 450 + r)) + 1; j0, j1 = int(max(0, tx + 450 - r)), int(min(899, tx + 450 + r)) + 1
            yy, xx = np.mgrid[i0:i1, j0:j1]; inside = np.hypot(xx + 0.5 - 450 - tx, yy + 0.5 - 450 - ty) < r
            top[i0:i1, j0:j1] = np.where(inside, np.maximum(top[i0:i1, j0:j1], th + 2.0), top[i0:i1, j0:j1])
        self.TOP = top

    def edge_x(self, y): return float(np.interp(y, self.ey, self.ex))

    def top_at(self, P):
        P = np.asarray(P); j = np.clip((P[..., 0] + 450).astype(np.int64), 0, 899); i = np.clip((P[..., 1] + 450).astype(np.int64), 0, 899)
        return self.TOP[i, j]

    def trunk_clear(self, p, margin=0.8):
        d = np.hypot(self.T[:, 0] - p[0], self.T[:, 1] - p[1]); h = self.T[:, 2]
        return not np.any(d < np.where(self.CON, 0.6 + 0.30 * h, np.where(h < 10, 0.6 + 0.35 * h, margin + 0.02 * h)))

    def foliage_dist(self, p, rad=60.0):
        d = np.hypot(self.T[:, 0] - p[0], self.T[:, 1] - p[1]); k = d < rad
        if not k.any(): return float("inf")
        d, cr, cb, h = d[k], self.CR[k], self.CB[k], self.T[k, 2]
        crown = np.hypot(np.maximum(d - cr, 0), np.maximum(np.maximum(cb - p[2], p[2] - h), 0)); trunk = d - (0.25 + 0.02 * h)
        return float(min(crown.min(), trunk.min()))

    def sky_open(self, eye, fwd, hfov, W=1920, H=1080, n=9, reach=120.0, step=1.5):
        """fraction of view rays (n x n over the central 80 % of the frame) that leave every tree crown within reach m."""
        eye = np.asarray(eye, float); rt, up, fw = basis(fwd); tx = math.tan(math.radians(hfov) / 2) * 0.8; ty = tx * H / W
        d = np.hypot(self.T[:, 0] - eye[0], self.T[:, 1] - eye[1]); k = d < reach + 15
        if not k.any(): return 1.0
        T, cr, cb = self.T[k], self.CR[k], self.CB[k]; s_ = np.arange(step, reach, step)
        u, v = np.meshgrid(np.linspace(-tx, tx, n), np.linspace(-ty, ty, n)); D = fw[None] + u.reshape(-1, 1) * rt[None] + v.reshape(-1, 1) * up[None]
        D /= np.linalg.norm(D, axis=1, keepdims=True); P = eye[None, None] + D[:, None] * s_[None, :, None]
        hit = np.zeros(P.shape[:2], bool)
        for j in range(len(T)):
            hit |= (np.hypot(P[..., 0] - T[j, 0], P[..., 1] - T[j, 1]) < cr[j]) & (P[..., 2] > cb[j]) & (P[..., 2] < T[j, 2])
        return float((~hit.any(1)).mean())


def center_open(park, eye, fwd, hfov, W=1920, H=1080, frac=0.35, n=5, reach=60.0):
    """fraction of rays over the central `frac` of the frame (where the swarm sits) that leave every tree crown within reach m."""
    h2 = math.degrees(2 * math.atan(frac * math.tan(math.radians(hfov) / 2) / 0.8))
    return park.sky_open(eye, fwd, h2, W, H, n=n, reach=reach)


def cam_from(eye, fwd, hfov):
    eye = np.asarray(eye, float); fwd = unit(fwd)
    return dict(eye=eye, fwd=fwd, tgt=eye + 100.0 * fwd, hfov=float(hfov))


def sun_ok(fwd, hfov, sun, margin_deg=12.0):
    """True if the sun direction (el, az) is at least hfov / 2 x 1.2 + margin away from the view axis (sun not in or near the frame)."""
    if sun is None: return True
    s = dir_from(*sun); ang = math.degrees(math.acos(float(np.clip(np.dot(unit(fwd), s), -1, 1))))
    return ang >= 0.6 * hfov + margin_deg


def resolve_cameras(park, specs, W=1920, H=1080, sun=None):
    """camera presets (config 'cameras') -> {name: dict(eye, fwd, tgt, hfov, swarm_dist_m, kind, placement)}. Deterministic.
    sun = (elevation, azimuth) in degrees: the searched presets (under_canopy, inside_edge) never look into the sun."""
    out = {}
    for name, c in specs.items():
        kind = c["kind"]; place = {}
        if c.get("pin"):                        # result of the placement search of this kind, stored so the search need not be rerun (see "pin_note")
            pn = c["pin"]; cam = cam_from(pn["eye"], np.asarray(pn["tgt"], float) - np.asarray(pn["eye"], float), c["hfov"]); place = dict(pn.get("placement", {}), pinned=True)
        elif kind == "fixed":                     # explicit eye + target
            cam = cam_from(c["eye"], np.asarray(c["tgt"], float) - np.asarray(c["eye"], float), c["hfov"])
        elif kind == "field":                   # field tripod / mast: x offset from the forest edge at y, azimuth, elevation
            y = float(c["y"]); x = park.edge_x(y) + float(c["dx_from_edge"]); eye = np.array([x, y, float(c["height_m"])])
            cam = cam_from(eye, dir_from(c["el_deg"], c["az_deg"]), c["hfov"])
        elif kind == "edge_along":              # just outside the forest edge looking along it, a little up
            y0, y1 = float(c["y_from"]), float(c["y_to"]); eye = np.array([park.edge_x(y0) + float(c["dx_from_edge"]), y0, float(c["height_m"])])
            tgt = np.array([park.edge_x(y1) + float(c["dx_target"]), y1, 0.0]); f = tgt - eye; f[2] = 0; f = unit(f)
            el = math.radians(c["el_deg"]); f = unit(np.r_[f[:2] * math.cos(el), math.sin(el)])
            cam = cam_from(eye, f, c["hfov"])
        elif kind == "under_canopy":            # inside a forest clearing, looking up through the gaps between the crowns
            best = None
            for ci, cl in enumerate(park.clearings[: int(c.get("max_clearings", 12))]):
                if c.get("clearing_ids") is not None and ci not in c["clearing_ids"]: continue
                for rr, aa in [tuple(x) for x in c.get("rr_aa", ((0.0, 0.0), (0.3, 0.0), (0.3, 120.0), (0.3, 240.0)))]:
                    e = np.array([cl["x"] + rr * cl["r_m"] * math.cos(math.radians(aa)), cl["y"] + rr * cl["r_m"] * math.sin(math.radians(aa)), float(c["height_m"])])
                    if not park.trunk_clear(e): continue
                    fd = park.foliage_dist(e)
                    if fd < float(c.get("min_foliage_m", 2.5)): continue
                    for el in c["el_choices"]:
                        for az in c.get("az_choices", range(0, 360, 30)):
                            if not c.get("sun_free") and not sun_ok(dir_from(el, az), c["hfov"], sun): continue
                            so = park.sky_open(e, dir_from(el, az), c["hfov"], W, H)
                            lo, hi = c["sky_open_range"]
                            score = -abs(so - 0.5 * (lo + hi)) if lo <= so <= hi else -1.0 - min(abs(so - lo), abs(so - hi))
                            if c.get("center_open"): score -= 3.0 * max(0.0, float(c["center_open"]) - center_open(park, e, dir_from(el, az), c["hfov"], W, H, reach=100.0))
                            key = (score, -ci, el, az)
                            if best is None or key > best[0]: best = (key, e, el, az, so, fd, ci)
            if best is None: raise RuntimeError(f"camera {name}: no clearing spot found")
            _, e, el, az, so, fd, ci = best
            cam = cam_from(e, dir_from(el, az), c["hfov"]); place = dict(clearing_index=ci, sky_open_frac=round(so, 3), foliage_dist_m=round(fd, 2), el_deg=el, az_deg=az)
        elif kind == "inside_edge":             # a few metres inside the forest edge, between the trunks, looking out over the field
            best = None
            for y in np.arange(float(c["y_from"]), float(c["y_to"]), 4.0):
                for dx in c["dx_choices"]:
                    e = np.array([park.edge_x(y) + dx, y, float(c["height_m"])])
                    if not park.trunk_clear(e): continue
                    fd = park.foliage_dist(e)
                    if fd < float(c.get("min_foliage_m", 1.5)): continue
                    f = dir_from(c["el_deg"], c["az_deg"]); so = park.sky_open(e, f, c["hfov"], W, H, reach=60.0)
                    lo, hi = c["sky_open_range"]
                    score = -abs(so - 0.5 * (lo + hi)) if lo <= so <= hi else -1.0 - min(abs(so - lo), abs(so - hi))
                    key = (score, -abs(y), dx)
                    if best is None or key > best[0]: best = (key, e, so, fd)
            if best is None: raise RuntimeError(f"camera {name}: no spot found")
            _, e, so, fd = best
            cam = cam_from(e, dir_from(c["el_deg"], c["az_deg"]), c["hfov"]); place = dict(sky_open_frac=round(so, 3), foliage_dist_m=round(fd, 2))
        elif kind == "in_forest":               # inside the forest at dx metres behind the edge: between trunks / under the crowns, looking out or up
            best = None; lo, hi = c["sky_open_range"]; yy0, yy1 = c["y_range"]; d0, d1 = c["dx_range"]
            for cthr in ([float(c["center_open"]), 0.85, 0.75] if c.get("center_open") else [0.0]):      # the swarm (frame centre) must be seen through a gap; relax only if there is none
                for y in np.arange(float(yy0), float(yy1) + 1e-6, float(c.get("y_step", 6.0))):
                    for dx in np.arange(float(d0), float(d1) + 1e-6, float(c.get("dx_step", 5.0))):
                        e = np.array([park.edge_x(y) + dx, y, float(c["height_m"])])
                        if not park.trunk_clear(e, float(c.get("trunk_margin", 0.8))): continue
                        fd = park.foliage_dist(e)
                        if fd < float(c.get("min_foliage_m", 1.5)): continue
                        for el in c.get("el_choices", [c.get("el_deg", 20.0)]):
                            for az in c.get("az_choices", [c.get("az_deg", 180.0)]):
                                f = dir_from(el, az); R_ = float(c.get("reach_m", 90.0))
                                cen = center_open(park, e, f, c["hfov"], W, H, reach=R_)
                                if cen < cthr: continue
                                so = park.sky_open(e, f, c["hfov"], W, H, reach=R_)
                                score = -abs(so - 0.5 * (lo + hi)) if lo <= so <= hi else -1.0 - min(abs(so - lo), abs(so - hi))
                                key = (score, -abs(y - 0.5 * (yy0 + yy1)), -dx, el, az)
                                if best is None or key > best[0]: best = (key, e, el, az, so, fd, cen)
                if best is not None: break
            if best is None: raise RuntimeError(f"camera {name}: no in-forest spot found")
            _, e, el, az, so, fd, cen = best
            cam = cam_from(e, dir_from(el, az), c["hfov"]); place = dict(sky_open_frac=round(so, 3), center_open_frac=round(cen, 3), foliage_dist_m=round(fd, 2), el_deg=el, az_deg=az, in_forest_m=round(float(e[0] - park.edge_x(e[1])), 1))
        else:
            raise ValueError(f"unknown camera kind {kind}")
        cam["sun_angle_deg"] = None if sun is None else round(math.degrees(math.acos(float(np.clip(np.dot(cam["fwd"], dir_from(*sun)), -1, 1)))), 1)
        cam.update(name=name, kind=kind, swarm_dist_m=float(c["swarm_dist_m"]), placement=place, family=c.get("family", kind))
        out[name] = cam
    return out


def intrinsics(hfov, W, H):
    """same pinhole as gen_fma_v2 (K0): principal point at the pixel-centre convention W/2 - 0.5."""
    fx = W / 2 / math.tan(math.radians(hfov) / 2)
    return np.array([[fx, 0, W / 2 - 0.5], [0, fx, H / 2 - 0.5], [0, 0, 1.0]])


def world_to_cam(cam):
    rt, up, fw = basis(cam["fwd"]); return np.stack([rt, -up, fw])       # OpenCV: x right, y down, z forward


def project(P, cam, W, H):
    """P (..., 3) world -> (uv (..., 2), z (...))  with the planning camera (render uses the annotator's camera)."""
    K = intrinsics(cam["hfov"], W, H); R = world_to_cam(cam); q = (np.asarray(P) - cam["eye"]) @ R.T
    z = q[..., 2]; zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return np.stack([K[0, 0] * q[..., 0] / zz + K[0, 2], K[1, 1] * q[..., 1] / zz + K[1, 2]], -1), z
