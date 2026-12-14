"""Seeded, vectorised swarm patterns for the 60k validation set (pure numpy, no N x N tables, no Isaac).

Motion model (cheap to render at 60k): every drone k belongs to one rigid motion group g(k) and one jitter bucket b(k):
    P_k(t) = T[t, g] + Rz(yaw[t, g]) @ O_k + J[t, g, b]
T / yaw are the group trajectories, O_k the drone's fixed offset in its group, J a small per-bucket bob (8 buckets per group with
their own phases), so a frame only needs len(groups) x (1 + buckets) USD xform writes, not 60k.
Splits, break-offs and peel-offs are separate groups that leave the main swarm; peel-offs can be single drones.
Per-drone motion (default on, Plan._setup_drone_motion + Plan._setup_dynamics): every drone follows its own target with a critically damped
spring (own natural frequency), events run through the swarm as reaction waves (front first, the rest up to ~1.5 s late, then catch up),
turns lag from front to back, travelling ripple waves and OU drift move drones inside the formation, children re-form into rounded blobs
after a split, and close neighbours are pushed apart. J is then zero and the renderer writes each drone prim's translate per frame
(drone_local), the same per-drone USD writes as before.

Time index t = 0 .. F+1: t = fo is rendered frame fo (1-based); t = 0 and t = F+1 exist only for the image velocity at the clip ends."""
import math
import numpy as np
from park_geom import unit, basis, project

PATTERNS = ("cruise", "split", "breakoff", "peeloff", "enter", "approach", "multi_breakoff", "converge", "flyby", "split_merge")
SHAPES = ("ellipsoid", "ring", "vee", "sheet", "column", "sphere")
N_BUCKETS = 8


def smoothstep(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def rotz_apply(O, yaw):
    """O (..., 3) rotated about z by yaw (radians, broadcastable)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * O[..., 0] - s * O[..., 1], s * O[..., 0] + c * O[..., 1], O[..., 2]], -1)


def formation(N, spacing, rng, aspect=(1.0, 0.5, 0.3), shape="ellipsoid", plane="uw", return_jitter=False):
    """N offsets (swarm-local u = right, v = depth, w = up; metres) on a jittered grid inside a shape; jitter +-0.2 spacing,
    so neighbouring drones are >= 0.6 x spacing apart (no N x N check needed). Returns (N, 3) and the half extents.
    shape: cu_* = cumulus swarms (CUMULUS, the validation set's shapes; see _cumulus). Older primitives: ellipsoid (semi-axes ~ aspect), sphere, sheet (thin wall facing the camera), column (long thin line), ring (torus standing
    in the u-w plane, facing the camera), vee (V / chevron in the u-w plane). Any N up to 1,000,000.
    Irregular shapes (IRREGULAR: blob, lobes, crescent, stream, pancake, core_halo, scatter) are seeded subsets of the same jittered grid,
    see _field(); plane ("uw" / "uv") only applies to them."""
    assert shape in SHAPES, shape
    if shape in CUMULUS:                     # cumulus swarm on its own rotated lattice (pitch 1.15-1.4 m, >= 0.96 m apart); spacing / aspect unused
        G = _cumulus(N, rng, shape, plane); perm = rng.permutation(N); G = G[perm]; jit = np.zeros_like(G)
        return (G, np.abs(G).max(0), jit) if return_jitter else (G, np.abs(G).max(0))
    if shape in IRREGULAR:
        G = _irregular(N, spacing, rng, shape, plane)
        jit = rng.uniform(-0.2, 0.2, G.shape) * spacing; G = G + jit
        perm = rng.permutation(N); G = G[perm]; jit = jit[perm]     # drone ids are not ordered by position
        return (G, np.abs(G).max(0), jit) if return_jitter else (G, np.abs(G).max(0))
    if shape in ("ellipsoid", "sphere", "sheet", "column"):
        a_, b_, c_ = dict(sphere=(1.0, 1.0, 1.0), sheet=(1.0, 0.08, 0.5), column=(1.0, 0.1, 0.1)).get(shape, aspect)
        k = (N * spacing ** 3 / (4.0 / 3.0 * math.pi * a_ * b_ * c_)) ** (1.0 / 3.0) * 1.12
        ax = np.array([a_, b_, c_]) * k
        gs = [np.arange(-math.ceil(x / spacing), math.ceil(x / spacing) + 1) * spacing for x in ax]
        U, V, Wg = np.meshgrid(*gs, indexing="ij"); G = np.c_[U.ravel(), V.ravel(), Wg.ravel()]
        r = np.sqrt(((G / ax) ** 2).sum(1))
    else:
        k = (N * spacing ** 3) ** (1.0 / 3.0)            # grow the shape until it holds N grid points
        while True:
            if shape == "ring": R, rr = k, 0.3 * k; box = (R + rr, rr, R + rr)
            else: L_, rr = k, 0.16 * k; box = (L_ + rr, rr, 0.55 * L_ + rr)
            gs = [np.arange(-math.ceil(x / spacing), math.ceil(x / spacing) + 1) * spacing for x in box]
            U, V, Wg = np.meshgrid(*gs, indexing="ij"); G = np.c_[U.ravel(), V.ravel(), Wg.ravel()]
            if shape == "ring":
                r = np.sqrt((np.hypot(G[:, 0], G[:, 2]) - R) ** 2 + G[:, 1] ** 2) / rr
            else:   # two arms from the apex (0, -0.55 L) up to (+-L, +0.55 L)
                A = np.array([0.0, -0.55 * L_]); dmin = None
                for sx in (-1.0, 1.0):
                    B = np.array([sx * L_, 0.55 * L_]); d = B - A; q = G[:, [0, 2]] - A
                    tt = np.clip(q @ d / (d @ d), 0, 1); dd = np.hypot(q[:, 0] - tt * d[0], q[:, 1] - tt * d[1])
                    dmin = dd if dmin is None else np.minimum(dmin, dd)
                r = np.sqrt(dmin ** 2 + G[:, 1] ** 2) / rr
            if (r <= 1.0).sum() >= N: break
            k *= 1.08
    assert len(G) >= N, (len(G), N)
    sel = np.argsort(r, kind="stable")[:N]; G = G[sel]
    jit = rng.uniform(-0.2, 0.2, G.shape) * spacing; G = G + jit   # (jit is returned so the lattice slot G - jit is known)
    G = G - np.r_[0.0, 0.0, 1.0] * G[:, 2].mean() * (shape == "vee")   # centre the chevron vertically
    perm = rng.permutation(N); G = G[perm]; jit = jit[perm]     # drone ids are not ordered by position
    ext = np.abs(G).max(0)
    return (G, ext, jit) if return_jitter else (G, ext)



# ---------------------------------------------------------------- irregular formations
# All irregular shapes are a SUBSET of the same jittered 2 m grid as the shapes above (grid points are only removed, never added
# or moved closer), so the minimum drone separation is unchanged (>= 0.6 x spacing). Each shape is a scalar "level" field
# (<= 1 inside) and a density field in (0, 1]; a grid point is kept when level <= 1 and a seeded uniform draw < density, which gives
# dense cores and sparse edges. The field is scaled up until it holds N kept points; the N points with the lowest level are used.
# Fields are written in canonical coordinates (a = across the image, b = depth / thickness, c = up in the image) and mapped to the
# swarm frame by plane: "uw" (camera looks roughly horizontally: c = up) or "uv" (camera looks up steeply: c = image-up depth axis).
IRREGULAR = ("blob", "lobes", "crescent", "stream", "pancake", "core_halo", "scatter")
SHAPES = SHAPES + IRREGULAR


def _fourier(rng, n, freq, dim=3):
    """smooth seeded noise R^dim -> R (sum of n random plane waves), roughly unit variance."""
    d = rng.normal(size=(n, dim)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    K = (d * (freq * rng.uniform(0.7, 1.4, n))[:, None]).T; ph = rng.uniform(0, 2 * math.pi, n)
    a = 1.0 / np.sqrt(np.arange(1, n + 1)); a = a / math.sqrt((a ** 2).sum() / 2.0)
    return lambda X: np.sin(np.asarray(X, np.float64).reshape(len(X), dim) @ K + ph) @ a


def _harm(rng, kmin, kmax, amp):
    """seeded 1-D periodic roughness r(theta) = sum_k amp / k^0.8 * cos(k theta + phi_k)."""
    ks = np.arange(kmin, kmax + 1); ph = rng.uniform(0, 2 * math.pi, len(ks)); am = amp / ks ** 0.8 * rng.uniform(0.5, 1.2, len(ks))
    return lambda th: (am[None] * np.cos(np.asarray(th)[:, None] * ks[None] + ph[None])).sum(1)


def _field(shape, r):
    """(box half extents (a, b, c) in unit coords, fn(X unit coords (M, 3)) -> (level, density), rough unit volume x mean density)."""
    ss = lambda x: smoothstep(x)
    if shape == "blob":                       # noise-deformed lumpy blob, dense core -> sparse edge
        ax = np.array([1.0, r.uniform(0.5, 0.75), r.uniform(0.5, 0.8)]); nd = _fourier(r, 12, 2.2); nx = _fourier(r, 8, 6.0)
        def fn(X):
            Y = X / ax; rr = np.linalg.norm(Y, axis=1); dirs = Y / np.maximum(rr, 1e-9)[:, None]
            lev = rr / (1.0 + 0.3 * np.clip(nd(dirs), -2, 2)) + 0.05 * nx(X)
            return lev, 1.0 - 0.65 * ss((lev - 0.3) / 0.7)
        return ax * 1.8, fn, 4.19 * ax.prod() * 0.6
    if shape == "lobes":                      # 2-4 connected lobes of unequal size
        m = int(r.integers(2, 5)); rad = np.r_[1.0, r.uniform(0.4, 0.85, m - 1)]; cen = [np.zeros(3)]
        axs = [rad[i] * np.array([1.0, r.uniform(0.6, 0.9), r.uniform(0.6, 1.0)]) for i in range(m)]
        for i in range(1, m):
            j = int(r.integers(0, i)); a_ = r.uniform(0, 2 * math.pi)
            d = unit(np.array([math.cos(a_), r.uniform(-0.4, 0.4), math.sin(a_)]))
            cen.append(cen[j] + d * (rad[j] + rad[i]) * r.uniform(0.55, 0.8))
        cen = np.array(cen); cen -= cen.mean(0); nx = _fourier(r, 8, 4.0)
        def fn(X):
            lev = np.min(np.stack([np.linalg.norm((X - cen[i]) / axs[i], axis=1) for i in range(m)]), 0) + 0.06 * nx(X)
            return lev, 1.0 - 0.45 * ss((lev - 0.4) / 0.6)
        box = np.abs(cen).max(0) + 1.3
        return box, fn, sum(4.19 * a.prod() for a in axs) * 0.7
    if shape == "crescent":                   # arc in the image plane, thick in the middle, tapering horns
        span = r.uniform(2.4, 3.8); th0 = r.uniform(0, 2 * math.pi); w0 = r.uniform(0.25, 0.38); bf = r.uniform(0.6, 1.0); nx = _fourier(r, 8, 5.0)
        def fn(X):
            rel = (np.arctan2(X[:, 2], X[:, 0]) - th0) % (2 * math.pi); s = rel / span; inside = s <= 1.0
            w = w0 * (0.08 + 0.92 * np.sin(math.pi * np.clip(s, 0, 1)) ** 0.6) * (1.0 + 0.15 * nx(X))
            dr = np.hypot(X[:, 0], X[:, 2]) - 1.0; lev = np.sqrt(dr ** 2 + (X[:, 1] / bf) ** 2) / np.maximum(w, 1e-3)
            lev = np.where(inside, lev, 9.0)
            return lev, 1.0 - 0.35 * ss((lev - 0.5) / 0.5)
        return np.array([1.0 + w0, w0 * bf + 0.05, 1.0 + w0]) * 1.05, fn, span * 1.0 * math.pi * w0 * w0 * bf * 0.55
    if shape == "stream":                     # long curved ribbon: blunt dense head, thin sparse tail
        A1 = r.uniform(0.08, 0.22); bend = r.uniform(-0.25, 0.25); f1 = r.uniform(0.6, 1.4); p1 = r.uniform(0, 2 * math.pi)
        A2 = r.uniform(0.03, 0.1); f2 = r.uniform(0.5, 1.2); p2 = r.uniform(0, 2 * math.pi)
        h0 = r.uniform(0.11, 0.17); t0 = h0 * r.uniform(0.7, 1.0); head = float(r.choice([-1.0, 1.0])); n1 = _fourier(r, 6, 4.0, dim=1)
        def fn(X):
            a = X[:, 0]; cc = A1 * np.sin(math.pi * f1 * a + p1) + bend * a ** 2; cb = A2 * np.sin(math.pi * f2 * a + p2)
            slope = A1 * math.pi * f1 * np.cos(math.pi * f1 * a + p1) + 2 * bend * a
            q = np.clip((head * a + 1) / 2, 0, 1); h = h0 * (0.3 + 0.7 * np.sqrt(q)) * (1 + 0.2 * np.clip(n1(a[:, None]), -2, 2))
            lev = np.sqrt(((X[:, 2] - cc) / (h * np.sqrt(1 + slope ** 2))) ** 2 + ((X[:, 1] - cb) / (t0 * (0.4 + 0.6 * np.sqrt(q)))) ** 2)
            lev = np.where(np.abs(a) <= 1.0, lev, 9.0)
            return lev, (0.45 + 0.55 * q) * (1.0 - 0.3 * ss((lev - 0.5) / 0.5))
        return np.array([1.02, A2 + t0 + 0.05, A1 + abs(bend) + 1.3 * h0 + 0.05]), fn, 2 * math.pi * h0 * t0 * 0.45
    if shape == "pancake":                    # flat ragged-edged disc, tilted out of the image plane
        Rr = _harm(r, 2, 9, 0.22); cs = r.uniform(0.65, 0.95); t0 = r.uniform(0.07, 0.13); tilt = math.radians(r.uniform(25, 50)) * r.choice([-1, 1])
        ct, st = math.cos(tilt), math.sin(tilt); nx = _fourier(r, 8, 6.0)
        def fn(X):
            a = X[:, 0]; b = ct * X[:, 1] - st * X[:, 2]; c = (st * X[:, 1] + ct * X[:, 2]) / cs
            th = np.arctan2(c, a); rr = np.hypot(a, c) / np.maximum(1.0 + Rr(th) + 0.05 * nx(X), 0.3)
            tr = t0 * (1.0 - 0.5 * np.minimum(rr, 1.0) ** 2); lev = np.maximum(rr, np.abs(b) / tr)
            return lev, 1.0 - 0.55 * ss((rr - 0.6) / 0.4)
        return np.array([1.6, 1.6 * abs(st) + 0.2, 1.6]), fn, math.pi * cs * 2 * t0 * 0.75 * 0.75
    if shape == "core_halo":                  # dense core with a sparse halo around it
        rc = r.uniform(0.28, 0.4) * np.array([1.0, r.uniform(0.7, 1.0), r.uniform(0.7, 1.0)]); c0 = r.uniform(-0.12, 0.12, 3)
        ax = np.array([1.0, r.uniform(0.6, 0.85), r.uniform(0.6, 0.9)]); hb = r.uniform(0.08, 0.14); nd = _fourier(r, 10, 2.0)
        def fn(X):
            Y = X / ax; rr = np.linalg.norm(Y, axis=1); lev = rr / (1.0 + 0.15 * np.clip(nd(Y / np.maximum(rr, 1e-9)[:, None]), -2, 2))
            rcn = np.linalg.norm((X - c0) / rc, axis=1)
            return lev, np.maximum(hb * (1.0 - 0.6 * ss(lev)), np.exp(-(np.maximum(rcn - 1.0, 0) / 0.25) ** 2))
        return ax * 1.35, fn, 4.19 * ax.prod() * hb * 0.8 + 4.19 * rc.prod()
    if shape == "scatter":                    # loose scattered field with sub-clumps
        ax = np.array([1.0, r.uniform(0.45, 0.7), r.uniform(0.4, 0.6)]); bg = r.uniform(0.05, 0.09); nd = _fourier(r, 10, 2.0)
        k = int(r.integers(5, 13)); cc = []
        while len(cc) < k:
            p = r.uniform(-1, 1, 3)
            if np.linalg.norm(p) < 0.8: cc.append(p * ax)
        cc = np.array(cc); cr = r.uniform(0.06, 0.18, k)
        def fn(X):
            Y = X / ax; rr = np.linalg.norm(Y, axis=1); lev = rr / (1.0 + 0.2 * np.clip(nd(Y / np.maximum(rr, 1e-9)[:, None]), -2, 2))
            den = np.full(len(X), bg)
            for i in range(k): den = np.maximum(den, np.exp(-(np.linalg.norm(X - cc[i], axis=1) / cr[i]) ** 2))
            return lev, den
        return ax * 1.3, fn, 4.19 * ax.prod() * bg * 1.3 + 4.19 * (cr ** 3).sum() * 0.5
    raise ValueError(shape)


def _irregular(N, spacing, rng, shape, plane="uw", chunk=1_000_000):
    srng = np.random.default_rng(int(rng.integers(0, 2 ** 62)))     # one draw from the clip rng; everything else from srng
    box_u, fn, vol = _field(shape, srng)
    k = (N * spacing ** 3 / max(vol, 1e-6)) ** (1.0 / 3.0)
    for it in range(80):
        gs = [np.arange(-math.ceil(x * k / spacing), math.ceil(x * k / spacing) + 1) * spacing for x in box_u]
        M = len(gs[0]) * len(gs[1]) * len(gs[2]); lev = np.empty(M, np.float32); den = np.empty(M, np.float32)
        U, V, Wg = np.meshgrid(*[g.astype(np.float32) for g in gs], indexing="ij"); G = np.c_[U.ravel(), V.ravel(), Wg.ravel()]; del U, V, Wg
        for s in range(0, M, chunk):
            l_, d_ = fn(G[s:s + chunk].astype(np.float64) / k); lev[s:s + chunk] = l_; den[s:s + chunk] = d_
        ok = (lev <= 1.0) & (srng.random(M) < den); n_ok = int(ok.sum())
        if n_ok >= N: break
        k *= min(1.6, max(1.03, (N / max(n_ok, 1)) ** (1.0 / 3.0) * 1.02)) if it == 0 else 1.04
    else:
        raise RuntimeError(f"{shape}: could not fit {N} drones")
    idx = np.nonzero(ok)[0]; idx = idx[np.argsort(lev[idx], kind="stable")[:N]]
    G = G[idx].astype(np.float64); G = G - G.mean(0)                        # centre on the swarm centroid
    if plane == "uv": G = G[:, [0, 2, 1]]
    return G


# ---------------------------------------------------------------- cumulus swarms (default shapes of the validation set)
# A swarm is a lumpy metaball cloud: a few primary lobes, each carrying generations of smaller lobes on its surface; the surface is
# warped by smooth 3-D noise, and drones are thinned by a multi-octave density noise (clumps and gaps) and towards the edge (soft,
# ragged outline). Drones sit on a randomly rotated, jittered lattice (pitch U(1.15, 1.4) m per clip); points closer than
# CUMULUS_MIN_SEP are removed (never moved), so every pair of slots is >= 0.96 m apart. Canonical axes: a = across the image (long
# axis), b = depth along the view (shallow), c = image-up; mapped to the swarm frame by plane like the irregular shapes.
# Variety comes from the style parameters (lobe layout, proportions, warp, density noise, edge softness), not from primitives.
CUMULUS_MIN_SEP = 0.96
CUMULUS = {   # proportions (a, c, b), lobe layout, sub-lobe levels / children, surface warp, density noise, octaves, edge softness
    "cu_deck":       dict(aspect=(2.4, 1.3, 0.5), layout="single", levels=3, children=6, warp=0.22, dn=0.13, oct=2, edge=0.12),
    "cu_billow":     dict(aspect=(2.0, 1.5, 0.55), layout="single", levels=3, children=6, warp=0.28, dn=0.2, oct=2, edge=0.2),
    "cu_lobes":      dict(aspect=(3.4, 1.4, 0.5), layout="row", lobes=(3, 5), levels=2, children=5, warp=0.24, dn=0.15, oct=2, edge=0.15),
    "cu_sheet":      dict(aspect=(3.6, 1.5, 0.38), layout="single", levels=3, children=6, warp=0.22, dn=0.12, oct=2, edge=0.12),
    "cu_stream":     dict(aspect=(4.5, 1.0, 0.42), layout="tail", lobes=(4, 6), levels=2, children=5, warp=0.2, dn=0.15, oct=2, edge=0.18),
    "cu_wedge":      dict(aspect=(3.0, 1.5, 0.48), layout="wedge", lobes=(3, 5), levels=2, children=5, warp=0.22, dn=0.15, oct=2, edge=0.15),
    "cu_arc":        dict(aspect=(3.2, 1.4, 0.48), layout="arc", lobes=(4, 6), levels=2, children=5, warp=0.24, dn=0.15, oct=2, edge=0.15),
    "cu_loose":      dict(aspect=(2.6, 1.4, 0.55), layout="single", levels=3, children=6, warp=0.3, dn=0.35, oct=3, edge=0.4),
    "cu_dense": dict(aspect=(2.2, 1.4, 0.52), layout="single", levels=3, children=6, warp=0.25, dn=0.18, oct=2, edge=0.45),
}
CUMULUS_ALIAS = dict(ellipsoid="cu_deck", sphere="cu_billow", blob="cu_billow", lobes="cu_lobes", core_halo="cu_dense", scatter="cu_loose",
                     pancake="cu_sheet", sheet="cu_sheet", crescent="cu_arc", ring="cu_arc", stream="cu_stream", column="cu_stream", vee="cu_wedge")   # old shape -> style used for it in valset.json
SHAPES = SHAPES + tuple(CUMULUS)


def _fbm(rng, freq, octaves, waves=10):
    fs = [_fourier(rng, waves, freq * 2.0 ** o) for o in range(octaves)]; w = 0.5 ** np.arange(octaves); w = w / math.sqrt((w ** 2).sum())
    return lambda X: sum(wi * f(X) for wi, f in zip(w, fs))


def _cumulus_lobes(st, r):
    """(centres (K, 3), radii (K, 3)) in canonical unit coords (a, b, c) after the proportions."""
    lay = st["layout"]; prim = []
    if lay == "single":
        prim = [(np.zeros(3), 0.75)]
    else:
        m = int(r.integers(st["lobes"][0], st["lobes"][1] + 1)); s = np.linspace(-1, 1, m)
        for i, x in enumerate(s):
            if lay == "row": rad = 0.5 * r.uniform(0.75, 1.15); c = np.array([x * 0.42, r.uniform(-0.1, 0.1), r.uniform(-0.18, 0.18)])
            elif lay == "tail": q = 1.0 - i / max(m - 1, 1); rad = 0.22 + 0.25 * q * r.uniform(0.8, 1.1); c = np.array([x * 0.55, r.uniform(-0.05, 0.05), 0.15 * math.sin(2.2 * x + r.uniform(0, 6.28))])
            elif lay == "wedge": q = 1.0 - i / max(m - 1, 1); rad = 0.25 + 0.4 * q * r.uniform(0.85, 1.1); c = np.array([x * 0.45, r.uniform(-0.08, 0.08), r.uniform(-0.1, 0.1) + 0.12 * q])
            else:   # arc: lobes on a bow across the image
                rad = 0.4 * r.uniform(0.8, 1.15); c = np.array([0.5 * math.sin(1.1 * x), r.uniform(-0.08, 0.08), 0.6 * (math.cos(1.1 * x) - 0.75)])
            prim.append((c, rad))
    blobs = list(prim); level = list(prim)
    for _ in range(st["levels"]):
        nxt = []
        for c, rad in level:
            d = r.normal(size=(st["children"], 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
            for dv in d: nxt.append((c + dv * rad * r.uniform(0.55, 0.95), rad * 0.55 * r.uniform(0.7, 1.25)))
        blobs += nxt; level = nxt
    a_, c_, b_ = st["aspect"]; asp = np.array([a_, b_, c_]) * r.uniform(0.88, 1.12, 3)
    return np.array([c for c, _ in blobs]) * asp, np.array([rd for _, rd in blobs])[:, None] * asp


def _cumulus(N, rng, style, plane="uw", chunk=2_000_000):
    """N drone slots of a cumulus swarm (canonical a, b, c -> swarm frame by plane), centred on the centroid, >= CUMULUS_MIN_SEP apart."""
    from scipy.spatial import cKDTree
    st = CUMULUS[style]; r = np.random.default_rng(int(rng.integers(0, 2 ** 62)))
    pitch = r.uniform(1.15, 1.4); jit = 0.3
    C, R = _cumulus_lobes(st, r); C = C.astype(np.float32); iR2 = (1.0 / R ** 2).astype(np.float32); TH = math.exp(-2.0)
    wf = [_fbm(r, 1.8, 4) for _ in range(3)]; dfs = [_fbm(r, 0.8 * 2 ** o, 2) for o in range(st["oct"])]
    sk = _fourier(r, 10, 3.0); sst = np.array([0.35, 1.0, 2.2]) * r.uniform(0.8, 1.25, 3)      # density streaks along the long axis
    hf = r.uniform(0.10, 0.18)                                                               # fraction of stragglers in the outer halo
    def field(U):
        Wp = U + st["warp"] * np.stack([f(U) for f in wf], 1)
        f = np.zeros(len(U), np.float32); Wp = Wp.astype(np.float32)
        for k in range(len(C)): f += np.exp(-2.0 * (((Wp - C[k]) ** 2) * iR2[k]).sum(1))
        return f
    def dens(U):
        d = np.ones(len(U))
        for g in dfs: d *= 1.0 - st["dn"] * (1.0 - smoothstep((g(U) / 0.8 + 1.0) / 2.0))
        return d * (1.0 - 0.35 * (1.0 - smoothstep((np.clip(sk(U * sst), -2, 2) + 1.0) / 2.0)))
    def keep_p(U, f):     # body: dense cores, broad soft fall-off towards the surface
        mg = np.log(np.maximum(f, 1e-30) / TH); core = (0.18 + 0.82 * smoothstep(mg / 2.5)) ** (1.0 + st["edge"])
        return dens(U) * core
    def halo_p(U, f):     # outside the surface: sparse stragglers, thinning with distance
        mg = np.log(np.maximum(f, 1e-30) / TH); return dens(U) * 0.5 * np.exp(1.1 * np.minimum(mg, 0.0)) * (mg > -5.5)
    lo = (C - 2.4 * R).min(0); hi = (C + 2.4 * R).max(0)
    mc = r.uniform(lo, hi, (20000, 3)); fm = field(mc); ins = fm > TH
    frac = float(np.mean(np.where(ins, keep_p(mc, fm), 0.0)))
    scale = (N * pitch ** 3 / (np.prod(hi - lo) * frac * 0.8)) ** (1.0 / 3.0)
    q, _ = np.linalg.qr(r.normal(size=(3, 3))); Rot = q * np.sign(np.linalg.det(q))       # random lattice orientation
    # coarse occupancy (unit coords) to skip empty lattice regions
    nc = np.maximum(np.ceil((hi - lo) / (R.min() * 0.6)).astype(int), 4); nc = np.minimum(nc, 96)
    gx = [np.linspace(lo[i], hi[i], nc[i] + 1) for i in range(3)]; cc = np.stack(np.meshgrid(*[(g[1:] + g[:-1]) / 2 for g in gx], indexing="ij"), -1).reshape(-1, 3)
    occ = (field(cc) > TH * math.exp(-6.0)).reshape(nc)
    from scipy import ndimage; occ = ndimage.binary_dilation(occ, iterations=1)
    for it in range(40):
        lo_m, hi_m = lo * scale, hi * scale; ctr = (lo_m + hi_m) / 2; hw = (hi_m - lo_m) / 2
        hl = np.abs(Rot.T) @ hw                                                     # box half extents in lattice coords
        ax = [np.arange(-math.ceil(h / pitch), math.ceil(h / pitch) + 1) * pitch for h in hl]
        per = len(ax[1]) * len(ax[2]); step = max(1, chunk // per); keep = []
        for s0 in range(0, len(ax[0]), step):
            B = np.stack(np.meshgrid(ax[0][s0:s0 + step], ax[1], ax[2], indexing="ij"), -1).reshape(-1, 3)
            B = B + r.uniform(-jit, jit, B.shape) * pitch
            Pw = ctr + B @ Rot.T; U = Pw / scale
            ii = np.floor((U - lo) / (hi - lo) * nc).astype(np.int64)
            ok = np.all((ii >= 0) & (ii < nc), 1); ii = ii[ok]; Pw = Pw[ok]
            ok = occ[ii[:, 0], ii[:, 1], ii[:, 2]]; keep.append(Pw[ok])
        P = np.concatenate(keep); U = P / scale; f = field(U); ins = f > TH
        kb = ins & (r.random(len(P)) < keep_p(U, f)); kh = ~ins & (r.random(len(P)) < halo_p(U, f))
        P = P[kb | kh]; isb = kb[kb | kh]
        Nh = int(round(hf * N)); Nb = N - Nh
        if isb.sum() >= Nb and (~isb).sum() >= Nh:
            pr = cKDTree(P).query_pairs(CUMULUS_MIN_SEP, output_type="ndarray")
            if len(pr):
                pri = r.random(len(P)); lose = np.where(pri[pr[:, 0]] < pri[pr[:, 1]], pr[:, 0], pr[:, 1])
                m = np.ones(len(P), bool); m[lose] = False; P = P[m]; isb = isb[m]
            ib, ih = np.nonzero(isb)[0], np.nonzero(~isb)[0]
            if len(ib) >= Nb and len(ih) >= Nh:
                sel = np.sort(np.r_[r.choice(ib, Nb, replace=False), r.choice(ih, Nh, replace=False)])
                P = P[sel]; P = P - P.mean(0)
                return P[:, [0, 2, 1]] if plane == "uv" else P
        scale *= 1.06 if isb.sum() > 0.7 * Nb else 1.15
    raise RuntimeError(f"cumulus {style}: could not fit {N} drones")


class Plan:
    """Trajectories of one clip. Arrays: T (F+2, G, 3), yaw (F+2, G), J (F+2, G, B, 3), grp (N,), bkt (N,), O (N, 3)."""

    def __init__(self, N, F, fps, cam, W, H, pattern, seed, park, spacing=2.0, params=None):
        assert pattern in PATTERNS, pattern
        assert 1 <= N <= 1_000_000, "drone ids are 1..N (uint32 masks); the package is set up for N <= 1,000,000"
        self.N, self.F, self.fps, self.cam, self.W, self.H, self.pattern, self.seed = N, F, fps, cam, W, H, pattern, int(seed)
        self.park = park; self.params = dict(params or {}); self.events = []; self.member_sets = {}
        rng = np.random.default_rng([self.seed, 1])
        rt, up, fw = basis(cam["fwd"]); fh = fw.copy(); fh[2] = 0
        if np.linalg.norm(fh) < 1e-3: fh = up.copy(); fh[2] = 0      # camera looking straight up: depth axis = image up direction
        self.ey = unit(fh); self.ez = np.array([0.0, 0.0, 1.0]); self.ex = unit(np.cross(self.ey, self.ez))
        self.shape = str(self.params.get("shape", "cu_deck"))
        self.plane = str(self.params.get("plane", "uv" if fw[2] > 0.7 else "uw"))   # irregular shapes: image plane of the shape
        L, ext, jit = formation(N, spacing, rng, tuple(self.params.get("aspect", (1.0, 0.5, 0.3))), self.shape, self.plane, return_jitter=True)
        self.ext = ext                                           # half extents (u, v, w) in metres
        self.O = L[:, :1] * self.ex + L[:, 1:2] * self.ey + L[:, 2:3] * self.ez
        self.L = L
        self.spacing = float(spacing); self.motion = bool(self.params.get("drone_motion", True))
        if self.motion: self._setup_drone_motion(jit, np.random.default_rng([self.seed, 4]))   # own rng stream: formation / events unchanged
        D = float(self.params.get("dist_m", cam["swarm_dist_m"]))
        n_ref = float(self.params.get("dist_ref_n", 60000))     # camera distances are set for 60k drones; a bigger swarm (2 m spacing) is
        if N > n_ref and "dist_m" not in self.params:            # moved back by (N / 60k)^(1/3) so it still fits the frame (drones get smaller)
            D *= (N / n_ref) ** (1.0 / 3.0)
        D *= float(self.params.get("dist_scale", 1.1 if self.shape in CUMULUS else 1.0))   # cumulus swarms (soft halo) sit 10 % further out by default
        self.D = D; self.C0 = np.asarray(cam["eye"], float) + fw * D
        self.TT = F + 2; t = np.arange(self.TT, dtype=float); self.t = t
        self.grp = np.zeros(N, np.int32); self.G = 1
        self.span = rng.uniform(0.3, 1.0, N)                  # rotor-tip span (m), as gen_fma_v2
        self.yaw0 = rng.uniform(0, 360, N)
        self._base = None; self._ramps = {}; self._reform = {}
        nrng = np.random.default_rng([self.seed, 7]); self._cut_amp = float(self.params.get("cut_noise_m", nrng.uniform(5, 10)))
        self._cut_fn = _fourier(nrng, 8, 2 * math.pi / float(self.params.get("cut_noise_scale_m", 40.0)))
        getattr(self, "_" + pattern)(np.random.default_rng([self.seed, 2]))
        self.G = int(self.grp.max()) + 1
        brng = np.random.default_rng([self.seed, 3])
        self.bkt = brng.integers(0, N_BUCKETS, N).astype(np.int16)
        ph = brng.uniform(0, 2 * math.pi, (self.G, N_BUCKETS, 3)); w = 2 * math.pi * brng.uniform(0.25, 0.5, (self.G, N_BUCKETS, 3)) / fps
        amp = np.array([0.12, 0.12, 0.25])
        self.J = (amp[None, None, None] * np.sin(w[None] * t[:, None, None, None] + ph[None])).astype(np.float32)
        if self.motion: self.J[:] = 0.0          # per-drone motion replaces the per-bucket bob (buckets stay in the hierarchy, at rest)
        if self.motion: self._setup_dynamics(np.random.default_rng([self.seed, 5]))   # own rng stream
        self._lift()

    # ---------------------------------------------------------------- per-drone motion
    def _setup_drone_motion(self, jit, rng):
        """Per-drone parameters that do not depend on the pattern (params: drone_motion (default true), ou_sigma_m, ou_tau_s, ripple_amp_m,
        ripple_wavelength_m, ripple_period_s). See _setup_dynamics for the full motion model."""
        N = self.N; f2w = 1.0 / self.fps                                   # rad/s -> rad/frame
        P = self.params
        # Ornstein-Uhlenbeck drift around the slot (stationary OU: sigma, correlation time tau), as a random-access spectral sum:
        # per drone and axis M cosines with angular frequencies drawn from the OU (Lorentzian) spectrum, cut at 1.5 rad/s.
        self.ou_sigma = float(P.get("ou_sigma_m", 0.35)); self.ou_tau = float(P.get("ou_tau_s", 3.0)); M = 4
        wq = np.abs(np.tan(math.pi * (rng.uniform(0, 1, (N, 3, M)) - 0.5))) / self.ou_tau
        self.ou_w = (np.minimum(wq, 1.5) * f2w).astype(np.float32); self.ou_p = rng.uniform(0, 2 * math.pi, (N, 3, M)).astype(np.float32)
        self.ou_a = np.float32(self.ou_sigma * math.sqrt(2.0 / M))
        # travelling ripple waves through the formation (swarm-local coordinates): ~3 m, ~80 m wavelength, ~5 s period, displacement across the wave
        A = float(P.get("ripple_amp_m", rng.uniform(2.5, 3.5))); lam = float(P.get("ripple_wavelength_m", rng.uniform(65, 95)))
        per = float(P.get("ripple_period_s", rng.uniform(4.8, 6.0))); self.rk, self.ra, self.rw, self.rp = [], [], [], []
        for j, (aj, lj, pj) in enumerate(((A, lam, per), (0.25 * A, lam * rng.uniform(0.6, 0.85), per * rng.uniform(0.8, 0.9)))):
            th = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(th), math.sin(th) * 0.5, math.sin(th)]); d /= np.linalg.norm(d)
            wj = 2 * math.pi / pj; zc = min(1.0, 0.6 / max(aj * wj, 1e-6))            # vertical drone speed from the ripple <= 0.6 m/s
            n = np.array([0.0, 1.0, rng.uniform(-1, 1) * zc]); n /= np.linalg.norm(n)   # across the u (travel) axis: ripples bend the swarm, they do not surge it
            self.rk.append(d * 2 * math.pi / lj); self.ra.append(aj * n); self.rw.append(2 * math.pi / pj * f2w); self.rp.append(rng.uniform(0, 2 * math.pi))
        self.rk = np.array(self.rk, np.float32); self.ra = np.array(self.ra, np.float32); self.rw = np.array(self.rw); self.rp = np.array(self.rp)
        # one slow swarm-scale bend wave (wavelength 1.5 x swarm length, amplitude 5 % of it, drone speed from it <= 1.5 m/s): big swarms
        # undulate as a whole instead of only rippling at the 80 m scale
        Ls = 2.0 * float(np.max(self.ext)); AL = float(P.get("bend_amp_frac", 0.05)) * Ls; lamL = 1.5 * Ls
        wL = min(2 * math.pi / 12.0, 1.5 / max(AL, 1e-6)); th = rng.uniform(0, 2 * math.pi)
        d = np.array([1.0, 0.3 * math.cos(th), 0.3 * math.sin(th)]); d /= np.linalg.norm(d)
        n = np.array([0.0, 1.0, rng.uniform(-0.3, 0.3)]); n /= np.linalg.norm(n)
        self.rk = np.vstack([self.rk, (d * 2 * math.pi / lamL)[None]]).astype(np.float32); self.ra = np.vstack([self.ra, (AL * n)[None]]).astype(np.float32)
        self.rw = np.r_[self.rw, wL * f2w]; self.rp = np.r_[self.rp, rng.uniform(0, 2 * math.pi)]
        # and one slow longitudinal (accordion) wave along the travel axis (wavelength 3 x swarm length, amplitude 4 % of it, drone speed
        # from it <= 1.5 m/s): the swarm stretches and bunches front to back as a whole
        AA = float(P.get("accordion_amp_frac", 0.04)) * Ls; wA = min(2 * math.pi / 10.0, 1.5 / max(AA, 1e-6))
        self.rk = np.vstack([self.rk, (np.array([1.0, 0.0, 0.0]) * 2 * math.pi / (3.0 * Ls))[None]]).astype(np.float32)
        self.ra = np.vstack([self.ra, (AA * np.array([1.0, 0.0, 0.0]))[None]]).astype(np.float32)
        self.rw = np.r_[self.rw, wA * f2w]; self.rp = np.r_[self.rp, rng.uniform(0, 2 * math.pi)]
        self.ripple_info = dict(amp_m=round(A, 2), wavelength_m=round(lam, 1), period_s=round(per, 2), bend_amp_m=round(AL, 1), bend_wavelength_m=round(lamL, 1), bend_period_s=round(2 * math.pi / wL, 1), accordion_amp_m=round(AA, 1), accordion_period_s=round(2 * math.pi / wA, 1))
        # spring-follow natural frequency per drone, U(0.6, 1.4) rad/s, quantised to N_WBINS values (filter tables are per bin)
        self.n_wbins = 16; self.wbins = np.linspace(0.6, 1.4, self.n_wbins); w = rng.uniform(0.6, 1.4, N)
        self.wbin = np.clip(np.rint((w - 0.6) / 0.8 * (self.n_wbins - 1)), 0, self.n_wbins - 1).astype(np.int16)
        self.min_sep_hard = float(P.get("min_sep_m", 0.96)); self.push_r = float(P.get("push_r_m", 1.25))
        self.dyn = False; self.L32 = self.L.astype(np.float32)

    @staticmethod
    def _spring(Y, wb, fps, sub=10):
        """critically damped spring-follow with velocity feed-forward: x'' = w^2 (y - x) + 2 w (y' - x'), x(0) = y(0), x'(0) = y'(0).
        Y (TT, C) target samples per frame (piecewise linear), wb (K,) rad/s -> (K, TT, C)."""
        TT, C = Y.shape; dt = 1.0 / fps / sub; w = np.asarray(wb, float)[:, None]
        dY = np.diff(Y, axis=0, append=Y[-1:] + (Y[-1:] - Y[-2:-1])) * fps          # slope of each segment (per s)
        x = np.repeat(Y[:1], len(wb), 0).astype(float); v = np.repeat(dY[:1], len(wb), 0).astype(float)
        out = np.empty((len(wb), TT, C)); out[:, 0] = x
        for t in range(TT - 1):
            for s in range(sub):
                y = Y[t] + dY[t] * (s * dt); a = w * w * (y - x) + 2 * w * (dY[t] - v)
                v = v + a * dt; x = x + v * dt
            out[:, t + 1] = x
        return out

    def _setup_dynamics(self, rng):
        """Motion model (after the pattern, before the lift). Drone k in group g at time t (frames):
            P_k(t) = B_w(t - d_turn,k) + d_turn,k * Vbar + D_w,g(t - d_ev,k * c_g(t)) + Rz_w,g(t - d_turn,k) (O_k + r_g(t) R_k + ripple(O_k, t) + ou_k(t))
          B = the swarm's base track (cruise), D_g = group g's track relative to it (split / break-off / peel / enter ...), Rz_g its yaw;
          every target is followed by a critically damped spring with velocity feed-forward (_spring) whose natural frequency w_k is the
          drone's own (U(0.6, 1.4) rad/s): steady flight follows exactly, accelerations (turns, surges, leaving) make slow drones lag
          (the swarm stretches and bunches).
          d_turn,k: turn lag, 0 at the front of the swarm (direction of travel) to turn_lag_s (default 1.0 s) at the back; Vbar = mean base velocity,
                    so only changes of heading / speed run back through the swarm.
          d_ev,k:   reaction wave of an event: drones facing the group's new direction go first, the rest follow up to ev_lag_s late
                    (U(1.0, 1.5) s; merges / joins: merge_lag_s = 1.5 s); c_g(t) = 1 (late drones stay behind: the leaving group trails out).
          r_g R_k:  after a split / break-off each child re-forms into a lumpy blob over 3-4 s (no flat cut faces, no circles).
          ripple:   travelling waves (default ~3 m, ~80 m wavelength, ~5 s period); ou_k: OU drift (sigma 0.35 m, tau 3 s).
        Neighbours closer than push_r_m (1.25 m; the lattice slots are >= 0.96 m apart) are pushed apart (eight smooth passes) at every frame; hard minimum min_sep_m (0.96 m), measured by check tools."""
        P = self.params; TT, fps, G = self.TT, self.fps, self.G
        self.dyn = True; self.T_raw = self.T.copy(); self.yaw_raw = self.yaw.copy()
        # group yaw changes: the drone farthest from the group axis moves at most yaw_tip_mps (2 m/s) from the turn (large groups turn less)
        tip = float(P.get("yaw_tip_mps", 2.0))
        for g in range(G):
            ids = np.nonzero(self.grp == g)[0]
            if len(ids) == 0: continue
            rg = float(np.sqrt((self.O[ids, :2] ** 2).sum(1)).max()); dy = self.yaw[:, g] - self.yaw[0, g]
            wmax = float(np.abs(np.gradient(dy)).max()) * fps
            if wmax * rg > tip: self.yaw[:, g] = self.yaw[0, g] + dy * (tip / (wmax * rg))
        base = self._base if getattr(self, "_base", None) is not None else self.T[:, 0]
        self.Vbar = ((base[-1] - base[0]) / (TT - 1)).astype(np.float32)                 # m / frame
        Dg = self.T - base[:, None]                                                       # (TT, G, 3)
        if self.pattern in ("split", "breakoff", "peeloff", "multi_breakoff", "split_merge", "cruise"):
            # flight envelope: group horizontal speed <= vmax_h_mps (12; ripples / drift / push add the rest), climb <= vz_up_mps (2.5), descent <= vz_dn_mps (1.2): scale each group's
            # relative track (its shape and timing stay, only its size shrinks) until base + relative velocity fits
            vb = np.gradient(base, axis=0) * fps; vh = float(P.get("vmax_h_mps", 12.0)); vu = float(P.get("vz_up_mps", 2.5)); vd = float(P.get("vz_dn_mps", 1.2))
            for g in range(G):
                dv = np.gradient(Dg[:, g], axis=0) * fps
                if np.abs(dv).max() < 1e-6: continue
                kz = 1.0; zz = dv[:, 2]
                if zz.max() > 1e-6: kz = min(kz, max(0.0, vu - max(vb[:, 2].max(), 0)) / zz.max())
                if zz.min() < -1e-6: kz = min(kz, max(0.0, vd + min(vb[:, 2].min(), 0)) / -zz.min())
                Dg[:, g, 2] *= kz; dv[:, 2] *= kz
                lo, hi = 0.0, 1.0
                if np.hypot(*(vb[:, :2] + dv[:, :2]).T).max() > vh:
                    for _ in range(30):
                        mid = 0.5 * (lo + hi)
                        if np.hypot(*(vb[:, :2] + mid * dv[:, :2]).T).max() > vh: hi = mid
                        else: lo = mid
                    Dg[:, g, :2] *= lo
            self.T = base[:, None] + Dg
        Y = np.concatenate([base, Dg.reshape(TT, -1), np.cos(self.yaw), np.sin(self.yaw)], 1)
        F = self._spring(Y, self.wbins, fps).astype(np.float32)
        self.BF = np.ascontiguousarray(F[:, :, :3]); self.DF = np.ascontiguousarray(F[:, :, 3:3 + 3 * G].reshape(len(self.wbins), TT, G, 3).transpose(0, 2, 1, 3))
        self.CF = np.ascontiguousarray(F[:, :, 3 + 3 * G:3 + 4 * G].transpose(0, 2, 1)); self.SF = np.ascontiguousarray(F[:, :, 3 + 4 * G:].transpose(0, 2, 1))
        # turn lag: front (direction of travel) first
        v = self.Vbar.astype(float); e = np.array([v @ self.ex, v @ self.ey, v @ self.ez])
        e = unit(e) if np.linalg.norm(e) > 1e-6 else np.array([1.0, 0.0, 0.0]); self.e_travel = e
        sl = self.L @ e; rk = np.argsort(np.argsort(-sl)) / max(1, self.N - 1)
        self.turn_lag_s = float(P.get("turn_lag_s", 1.0)); self.d_turn = (rk * self.turn_lag_s * fps).astype(np.float32)
        # event reaction waves
        self.d_ev = np.zeros(self.N, np.float32); self.C = np.ones((G, TT), np.float32); ramps = getattr(self, "_ramps", {})
        merge_like = self.pattern in ("split_merge", "converge", "enter")
        for g in range(G):
            ids = np.nonzero(self.grp == g)[0]
            dd = Dg[:, g] - Dg[0, g]; k = int(np.argmax(np.linalg.norm(dd, axis=1)))
            if len(ids) == 0 or np.linalg.norm(dd[k]) < 1e-3: continue
            dw = unit(dd[k]); dl = np.array([dw @ self.ex, dw @ self.ey, dw @ self.ez])
            s_ = self.L[ids] @ dl; r_ = np.argsort(np.argsort(-s_)) / max(1, len(ids) - 1)
            lag = float(P.get("merge_lag_s", 1.5)) if merge_like else float(P.get("ev_lag_s", rng.uniform(1.0, 1.5)))
            self.d_ev[ids] = r_ * lag * fps
            if g in ramps and not merge_like:
                fs, dur = ramps[g]; self.C[g] = 1.0   # the lag is kept (the group trails out); a timed catch-up would add up to ~lag x V / 3 s of speed
        # re-form children into rounded blobs (precomputed displacement R_k, weight r_g(t))
        self.R = np.zeros((self.N, 3), np.float32); self.rw_t = np.zeros((G, TT), np.float32)
        for g, (fs, dur_r) in getattr(self, "_reform", {}).items():
            ids = np.nonzero(self.grp == g)[0]
            if len(ids) < 200: continue
            q = self.L[ids] - self.L[ids].mean(0); sd = q.std(0) + 1e-6; qn = q / sd; r = np.linalg.norm(qn, axis=1) + 1e-9
            nb = 64; i_ = np.arange(nb) + 0.5; ph = np.arccos(1 - 2 * i_ / nb); th = math.pi * (1 + 5 ** 0.5) * i_
            Dn = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
            cs = (qn / r[:, None]) @ Dn.T; bi = np.argmax(cs, 1)
            rmax = np.array([np.percentile(r[bi == j], 97) if (bi == j).sum() >= 8 else np.nan for j in range(nb)])
            rmax = np.where(np.isnan(rmax), np.nanmedian(rmax), rmax); Rb = float(np.median(rmax))
            Rt = Rb * (1.0 + 0.3 * np.clip(_fourier(rng, 8, 2.5)(Dn), -1.5, 1.5))      # lumpy target outline (not a sphere)
            wsoft = np.exp(8.0 * (cs - 1.0)); ratio = (wsoft @ (Rt / rmax)) / wsoft.sum(1)
            ql = q * (0.35 * (ratio - 1.0))[:, None]
            self.R[ids] = (ql[:, :1] * self.ex + ql[:, 1:2] * self.ey + ql[:, 2:3] * self.ez).astype(np.float32)
            fs_r = fs + ramps[g][1] if g in ramps else fs                       # after the separation ramp: no bulging into the other side
            dur_r = max(dur_r, float(np.percentile(np.linalg.norm(self.R[ids], axis=1), 99)) * fps / 1.5)   # re-form speed <= ~1.5 m/s (big groups take longer)
            self.rw_t[g] = smoothstep((self.t - fs_r) / dur_r)

    def _lerp_idx(self, tau):
        """table index and fraction for time tau (frames); outside 0 .. TT-1 the tables are extrapolated linearly (no hold at the clip ends)."""
        i = np.clip(np.floor(tau), 0, self.TT - 2).astype(np.int64); return i, (tau - i).astype(np.float32)

    def _local_motion(self, t):
        tt = np.float32(t); ti = int(min(max(t, 0), self.TT - 1))
        X = self.O.astype(np.float32) + (self.rw_t[self.grp, ti][:, None] * self.R if self.R.any() else 0.0)
        ou = self.ou_a * np.cos(self.ou_w * tt + self.ou_p).sum(2)
        rp = np.zeros_like(X)
        for j in range(len(self.rk)):
            rp += np.sin(self.L32 @ self.rk[j] - np.float32(self.rw[j] * t - self.rp[j]))[:, None] * self.ra[j]
        loc = rp + ou                                            # in swarm-local (u, v, w) axes -> world axes
        return X + loc[:, :1] * self.ex.astype(np.float32) + loc[:, 1:2] * self.ey.astype(np.float32) + loc[:, 2:3] * self.ez.astype(np.float32)

    def _dyn_positions(self, t, push=True):
        b = self.wbin; g = self.grp; ti = int(min(max(t, 0), self.TT - 1))
        i, f = self._lerp_idx(float(t) - self.d_turn); f1 = f[:, None]
        base = self.BF[b, i] * (1 - f1) + self.BF[b, i + 1] * f1 + self.d_turn[:, None] * self.Vbar
        c = self.CF[b, g, i] * (1 - f) + self.CF[b, g, i + 1] * f; s = self.SF[b, g, i] * (1 - f) + self.SF[b, g, i + 1] * f
        j, h = self._lerp_idx(float(t) - self.d_ev * self.C[g, ti]); h1 = h[:, None]
        dl = self.DF[b, g, j] * (1 - h1) + self.DF[b, g, j + 1] * h1
        X = self._local_motion(t)
        P = (base + dl).astype(np.float64)
        P[:, 0] += c * X[:, 0] - s * X[:, 1]; P[:, 1] += s * X[:, 0] + c * X[:, 1]; P[:, 2] += X[:, 2]
        if push: P = self._push(P)
        return P

    def _push(self, P, passes=8):
        """separation: a fixed number of passes of a smooth pairwise push (C1 kernel, zero beyond push_r_m), so the pushed positions are a
        smooth function of the unpushed ones and therefore smooth in time (no frame-to-frame jumps)."""
        from scipy.spatial import cKDTree
        r0 = self.push_r; wk = 0.2
        for it in range(passes):
            pr = cKDTree(P).query_pairs(r0, output_type="ndarray")
            if len(pr) == 0: break
            d = P[pr[:, 1]] - P[pr[:, 0]]; n = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
            x = r0 - n; f = np.where(x < wk, x * x / (2 * wk), x - wk / 2)            # C1 at the push radius
            wsum = np.bincount(pr.ravel(), weights=np.repeat(f / r0, 2), minlength=len(P))          # smooth crowding measure
            m = (0.45 * f / n)[:, None] * d
            sc = (1.0 / (1.0 + 2.0 * wsum))[:, None]
            np.add.at(P, pr[:, 0], -m * sc[pr[:, 0]]); np.add.at(P, pr[:, 1], m * sc[pr[:, 1]])
        return P

    def drone_local(self, t, dyaw=0.0):
        """(N, 3) translate of every drone prim inside its group xform at time t (the renderer's per-drone pose; bucket offsets are zero):
        Rz(-(yaw_g + dyaw)) (P_k - T_g) with the lifted group track T."""
        if not self.motion: return rotz_apply(self.O, -dyaw) if dyaw else self.O.copy()
        P = self.positions_t(t); g = self.grp
        return rotz_apply(P - self.T[t][g], -(self.yaw[t][g] + dyaw))

    def drone_offset(self, t):
        """(N, 3) drone_local(t) - O (zeros without drone_motion)."""
        return self.drone_local(t) - self.O if self.motion else np.zeros((self.N, 3))

    def motion_info(self):
        if not self.motion: return dict(enabled=False)
        d = dict(enabled=True, model="spring_follow_v3", spring_w_rad_s=[0.6, 1.4], spring_w_bins=self.n_wbins, ou_sigma_m=self.ou_sigma, ou_tau_s=self.ou_tau,
                 ripple=self.ripple_info, turn_lag_s=self.turn_lag_s if self.dyn else None, push_r_m=self.push_r, min_sep_target_m=self.min_sep_hard)
        if self.dyn:
            d.update(ev_lag_s_max=round(float(self.d_ev.max()) / self.fps, 2), cruise_mps=round(float(np.linalg.norm(self.Vbar)) * self.fps, 2),
                     reform_groups=int((self.rw_t.max(1) > 0).sum()))
        return d

    # ---------------------------------------------------------------- helpers
    def cruise_track(self, speed=None, turn_deg=None, rng=None):
        """base track: params.speed_mps (default U(7, 8.5) m/s) with a slow speed surge (+-8 %, 6-12 s) and gentle heading swings
        (6-14 deg in the horizontal plane, 8-16 s; the formation itself does not rotate with them), centred on C0 at mid-clip."""
        cr = np.random.default_rng([self.seed, 6]); default = speed is None
        v0 = float(self.params.get("speed_mps", cr.uniform(7.0, 8.5) if default else speed))
        turn = math.radians(float(self.params.get("turn_deg", turn_deg if turn_deg is not None else 0.0)))
        dirn = self.ex * (1 if (rng is None or rng.random() < 0.5) else -1)
        t = self.t; fps = self.fps
        A = math.radians(cr.uniform(6, 14)) * (1.0 if default else 0.3); Pp = cr.uniform(8, 16) * fps; ph = cr.uniform(0, 2 * math.pi)
        Pv = cr.uniform(6, 12) * fps; pv = cr.uniform(0, 2 * math.pi); Pz = cr.uniform(7, 14) * fps; pz = cr.uniform(0, 2 * math.pi)
        psi = A * np.sin(2 * math.pi * t / Pp + ph); vv = v0 * (1 + 0.08 * np.sin(2 * math.pi * t / Pv + pv)) / fps
        side = np.cross(self.ez, dirn)
        vel = vv[:, None] * (np.cos(psi)[:, None] * dirn[None] + np.sin(psi)[:, None] * side[None]) + (vv * 0.04 * np.sin(2 * math.pi * t / Pz + pz))[:, None] * self.ez[None]
        pos = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (vel[1:] + vel[:-1]), 0)]); pos -= pos[self.TT // 2]
        T = self.C0[None] + pos
        yaw = turn * (t / self.TT)
        if self._base is None: self._base = T.copy()
        return T, yaw, dirn

    def leave2(self, fs, dur, V, Vtail):
        """(TT,) distance (m) covered by a group leaving at frame fs relative to the swarm: speed ramps 0 -> V m/s over dur frames
        (smoothstep), then eases to Vtail over 3 s and keeps it."""
        x = self.t - fs; v = np.where(x <= dur, V * smoothstep(x / dur), V + (Vtail - V) * smoothstep((x - dur) / (3.0 * self.fps)))
        v = np.where(x <= 0, 0.0, v)
        return np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]))]) / self.fps

    def _arrival(self, m, t0, dur):
        """entry over m metres: keep the arrival frame t0 + dur, but start earlier (possibly before frame 0) when the smoothstep entry would
        exceed arrive_mps (default 13 m/s peak)."""
        need = 1.5 * m / (float(self.params.get("arrive_mps", 13.0)) / self.fps)
        if need <= dur: return float(t0), float(dur)
        t1 = t0 + dur; return float(t1 - need), float(need)

    def _cut(self, X):
        """cut-line noise (m) for splitting the formation: smooth seeded noise, 40 m scale, 5-10 m amplitude, plus per-drone interleaving."""
        jr = np.random.default_rng([self.seed, 8])     # plus a per-drone interleaving band (~1.2 x amplitude): the seam is a soft density dip, not a crack
        return self._cut_amp * (np.clip(self._cut_fn(X), -2.5, 2.5) + 1.2 * jr.normal(size=len(X)))

    def _set(self, T_list, yaw_list):
        self.T = np.stack(T_list, 1); self.yaw = np.stack(yaw_list, 1)

    def _event(self, kind, start_frame, a_ids, b_ids=None, **kw):
        k = len(self.events); self.member_sets[f"ev{k}_a"] = np.asarray(a_ids, np.int32) + 1
        if b_ids is not None: self.member_sets[f"ev{k}_b"] = np.asarray(b_ids, np.int32) + 1
        self.events.append(dict(type=kind, start_frame=int(start_frame), n_a=int(len(a_ids)), n_b=None if b_ids is None else int(len(b_ids)),
                                members_key_a=f"ev{k}_a", members_key_b=None if b_ids is None else f"ev{k}_b", **kw))

    # ---------------------------------------------------------------- patterns
    def _cruise(self, rng):
        T, yaw, _ = self.cruise_track(rng=rng, turn_deg=float(rng.uniform(-8, 8)))
        self._set([T], [yaw])

    # ---------------------------------------------------------------- time profiles (in frames, so a clip of any length keeps the same event speeds)
    @staticmethod
    def _soft_ramp(x, w):
        """C1 ramp: 0 for x <= 0, x^2 / (2 w) up to x = w, then x - w / 2 (unit slope)."""
        x = np.asarray(x, float); return np.where(x <= 0, 0.0, np.where(x < w, x * x / (2 * w), x - w / 2))

    def leave(self, fs, dur, dist, drift=0.0):
        """(TT,) distance covered by a group that starts leaving at frame fs: dist after dur frames (smoothstep: starts and ends at rest, peak
        speed 1.5 x dist / dur), then it keeps moving at drift m/frame (blended in with a C1 ramp). No hold, no jump, any clip length."""
        x = self.t - fs
        return dist * smoothstep(x / dur) + drift * self._soft_ramp(x, 0.5 * dur)

    def _offscreen_offset(self, P0, side, step=10.0, shifts=None):
        """smallest offset along side (+15 m margin) that puts every point of P0 (a subsample) outside the frame; with shifts (list of
        3-vectors: how far the swarm's base track has moved at later frames) it stays outside the frame at all of those frames."""
        S = [np.zeros(3)] if shifts is None else [np.asarray(s, float) for s in shifts]; m = 0.0
        for m in np.arange(step, 6000.0, step):
            Q = np.concatenate([P0 + s + side * m for s in S]); uv, z = project(Q, self.cam, self.W, self.H)
            if not ((z > 0) & (uv[:, 0] > -20) & (uv[:, 0] < self.W + 20) & (uv[:, 1] > -20) & (uv[:, 1] < self.H + 20)).any(): break
        return float(m + 15.0)

    def _hold_shifts(self, T, t_end):
        ts = sorted(set(range(0, int(t_end) + 1, 5)) | {int(t_end)}); return [T[t] - T[0] for t in ts]

    # ---------------------------------------------------------------- patterns (events spread over the clip; durations in frames)
    def _split(self, rng):
        parts = int(self.params.get("parts", 2)); T, yaw, _ = self.cruise_track(rng=rng)
        a0 = math.radians(rng.uniform(-25, 25)); n = unit(math.cos(a0) * self.ex + math.sin(a0) * self.ey + rng.uniform(-0.15, 0.15) * self.ez)
        s = self.O @ n + self._cut(self.O)
        if parts == 2:
            thr = np.quantile(s, rng.uniform(0.4, 0.6)); self.grp = (s > thr).astype(np.int32)
        else:
            q = np.quantile(s, [1 / 3, 2 / 3]); self.grp = np.digitize(s, q).astype(np.int32)
        fs = int(round(rng.uniform(0.2, 0.4) * self.F)); width = 2 * self.ext[0]
        dur = rng.uniform(27, 53); V = rng.uniform(8.5, 12); prof = self.leave2(fs, dur, V, rng.uniform(0.15, 0.35) * V); Ts, Ys = [], []
        for g in range(parts): self._ramps[g] = (fs, dur); self._reform[g] = (fs, rng.uniform(30, 40))
        for g in range(parts):
            sign = (g - (parts - 1) / 2) / max(1e-9, (parts - 1) / 2)          # -1 .. +1
            up_k = rng.uniform(-0.1, 0.25)
            Ts.append(T + (prof * 0.5 * sign)[:, None] * n[None] + (prof * up_k)[:, None] * self.ez[None]); Ys.append(yaw)
        self._set(Ts, Ys)
        ids = [np.nonzero(self.grp == g)[0] for g in range(parts)]
        self._event("split", fs, ids[0], np.concatenate(ids[1:]), parts=parts, normal=[round(float(x), 4) for x in n])

    def _breakoff(self, rng):
        T, yaw, dirn = self.cruise_track(rng=rng)
        side = rng.choice([-1, 1]); d = unit(side * self.ex * rng.uniform(0.5, 1.0) + self.ez * rng.uniform(0.3, 0.8) + self.ey * rng.uniform(-0.3, 0.3))
        frac = rng.uniform(0.12, 0.25); s = self.O @ d + self._cut(self.O); thr = np.quantile(s, 1 - frac); chunk = s > thr
        self.grp = chunk.astype(np.int32); fs = int(round(rng.uniform(0.25, 0.45) * self.F))
        dur = rng.uniform(27, 53); V = rng.uniform(8.5, 12); prof = self.leave2(fs, dur, V, 0.3 * V)
        T1 = T + prof[:, None] * d[None]
        self._set([T, T1], [yaw, yaw + smoothstep((self.t - fs) / 45.0) * math.radians(rng.uniform(-20, 20))])
        for g in (0, 1): self._ramps[g] = (fs, dur); self._reform[g] = (fs, rng.uniform(30, 40))
        self._event("split", fs, np.nonzero(chunk)[0], np.nonzero(~chunk)[0], subtype="breakoff", fraction=round(float(chunk.mean()), 4), direction=[round(float(x), 4) for x in d])

    def _peeloff(self, rng):
        T, yaw, dirn = self.cruise_track(rng=rng)
        K = int(self.params.get("n_peels", 24)); sizes_pool = np.array([1, 1, 1, 2, 2, 3, 3, 5, 5, 8, 8, 13, 21, 34])
        sizes = rng.choice(sizes_pool, K); fss = np.linspace(0.08 * self.F, 0.85 * self.F, K) + rng.uniform(-0.01, 0.01, K) * self.F
        left = np.ones(self.N, bool); Ts, Ys = [T], [yaw]
        for j in range(K):
            ang = math.radians(rng.uniform(-60, 60)); sgn = rng.choice([-1, 1])
            n = unit(sgn * (math.cos(ang) * self.ex + math.sin(ang) * self.ey) + self.ez * rng.uniform(-0.1, 0.5))
            idx = np.nonzero(left)[0]; s = self.O[idx] @ n; k = int(min(sizes[j], len(idx) // 4))
            if k < 1: break
            pick = idx[np.argpartition(-s, k - 1)[:k]]; left[pick] = False
            fs = int(np.clip(round(fss[j]), 1, self.F - 4)); g = len(Ts); self.grp[pick] = g
            dur = rng.uniform(27, 40); V = rng.uniform(8.5, 11); prof = self.leave2(fs, dur, V, 0.4 * V); dist = float(prof[min(self.TT - 1, int(fs + dur))]); self._ramps[g] = (fs, dur)
            curve = unit(np.cross(n, self.ez) + 1e-9) * rng.uniform(-0.3, 0.3)
            Ts.append(T + prof[:, None] * n[None] + (dist * smoothstep((self.t - fs) / 25.0) ** 2)[:, None] * curve[None]); Ys.append(yaw)
            self._event("split", fs, pick, None, subtype="peel", peel_index=j + 1, size=int(k), direction=[round(float(x), 4) for x in n])
        # part_b of every peel event = the drones that stay in the main swarm to the end (stored once: "peel_main")
        main = np.nonzero(left)[0]; self.member_sets["peel_main"] = (main + 1).astype(np.int32)
        for e in self.events: e["members_key_b"] = "peel_main"; e["n_b"] = int(len(main))
        self._set(Ts, Ys)

    def _enter(self, rng):
        T, yaw, _ = self.cruise_track(rng=rng, speed=2.0)
        nst = int(self.params.get("streams", 3)); u = self.L[:, 0]
        q = np.quantile(u, np.linspace(0, 1, nst + 1)[1:-1]); self.grp = np.digitize(u, q).astype(np.int32)
        sides = [-self.ex, self.ex, self.ez][:nst] if nst <= 3 else [(-self.ex, self.ex, self.ez)[i % 3] for i in range(nst)]
        order = rng.permutation(nst); Ts, Ys = [], []
        for g in range(nst):
            ids = np.nonzero(self.grp == g)[0]; sub = ids[:: max(1, len(ids) // 3000)]
            side = sides[g]; t0 = (0.0, 0.25, 0.5, 0.12, 0.37)[order[g] % 5] * self.F; dur = 30.0; t1 = t0 + dur
            m = self._offscreen_offset(T[0][None] + self.O[sub], side, shifts=self._hold_shifts(T, min(t0, self.TT - 1)))   # stays outside the frame until t0
            t0, dur = self._arrival(m, t0, dur); t1 = t0 + dur
            e = smoothstep((self.t - t0) / dur)
            Ts.append(T + ((1 - e) * m)[:, None] * side[None]); Ys.append(yaw)
            self._event("enter", int(round(max(0.0, t0))), ids, None, side=["left", "right", "top"][[0, 1, 2][g % 3]], start_offset_m=round(m, 1), arrive_frame=int(round(t1)))
        self._set(Ts, Ys)

    def _approach(self, rng):
        eye = np.asarray(self.cam["eye"], float); fw = self.cam["fwd"]
        dmin = float(self.params.get("min_cam_dist_m", 30.0)); r = float(np.linalg.norm(self.O, axis=1).max())
        D0 = self.D * float(self.params.get("start_scale", 1.6)); D1 = max(self.D * float(self.params.get("end_scale", 0.35)), r + dmin)
        D0 = min(D0, D1 + float(self.params.get("approach_mps", 9.5)) * (self.TT - 1) / self.fps)   # closing speed <= 9.5 m/s (same end framing)
        e = self.t / (self.TT - 1)                                  # constant closing speed over the whole clip (no ease, so no slow ends)
        Dt = D0 + (D1 - D0) * e; T = eye[None] + fw[None] * Dt[:, None]
        T = T + self.ex[None] * (rng.uniform(-0.05, 0.05) * self.D * np.sin(self.t / self.TT * math.pi))[:, None]
        self._set([T], [np.zeros(self.TT)])
        self._event("approach", 1, np.arange(self.N), None, start_dist_m=round(D0, 1), end_dist_m=round(float(D1), 1), min_cam_dist_m=dmin)

    def _multi_breakoff(self, rng):
        """cascade: 3-5 chunks (8-16 % each) break off one after another in different directions (side, up, away), the rest cruises on."""
        T, yaw, _ = self.cruise_track(rng=rng)
        K = int(self.params.get("chunks", int(rng.integers(3, 6)))); left = np.ones(self.N, bool); Ts, Ys = [T], [yaw]
        base = rng.uniform(0, 2 * math.pi); fss = np.linspace(0.12, 0.75, K) * self.F
        for j in range(K):
            ang = base + 2 * math.pi * j / K + rng.uniform(-0.3, 0.3)
            d = unit(math.cos(ang) * self.ex + max(math.sin(ang), -0.15) * self.ez + rng.uniform(-0.4, 0.4) * self.ey)
            idx = np.nonzero(left)[0]; s_ = self.O[idx] @ d + self._cut(self.O[idx]); frac = rng.uniform(0.08, 0.16)
            k = int(frac * self.N); pick = idx[np.argpartition(-s_, k - 1)[:k]]; left[pick] = False; self.grp[pick] = len(Ts)
            fs = int(round(fss[j])); dur = rng.uniform(27, 53); V = rng.uniform(8.5, 12); prof = self.leave2(fs, dur, V, 0.3 * V)
            self._ramps[len(Ts)] = (fs, dur); self._reform[len(Ts)] = (fs, rng.uniform(30, 40))
            Ts.append(T + prof[:, None] * d[None]); Ys.append(yaw + smoothstep((self.t - fs) / 45.0) * math.radians(rng.uniform(-25, 25)))
            self._event("split", fs, pick, None, subtype="breakoff", chunk_index=j + 1, fraction=round(k / self.N, 4), direction=[round(float(x), 4) for x in d])
        main = np.nonzero(left)[0]; self.member_sets["breakoff_main"] = (main + 1).astype(np.int32); self._reform[0] = (int(round(fss[-1])), 40.0)
        for e in self.events: e["members_key_b"] = "breakoff_main"; e["n_b"] = int(len(main))
        self._set(Ts, Ys)

    def _converge(self, rng):
        """the swarm starts in 4-6 groups OUTSIDE the frame (left, right, top and the diagonals); they fly in one after another and join into one formation."""
        T, yaw, _ = self.cruise_track(rng=rng, speed=1.5)
        nst = int(self.params.get("streams", int(rng.integers(4, 7))))
        a = np.arctan2(self.L[:, 2], self.L[:, 0]); rot = rng.uniform(0, 2 * math.pi)
        self.grp = (np.floor(((a + rot) % (2 * math.pi)) / (2 * math.pi) * nst)).astype(np.int32)
        starts = np.linspace(0.0, 0.5, nst) * self.F + rng.uniform(0, 0.04, nst) * self.F; starts = starts[rng.permutation(nst)]
        Ts, Ys = [], []; joins = []
        for g in range(nst):
            ids = np.nonzero(self.grp == g)[0]; ac = (g + 0.5) / nst * 2 * math.pi - rot
            side = unit(math.cos(ac) * self.ex + max(math.sin(ac), 0.25) * self.ez + rng.uniform(-0.3, 0.3) * self.ey)
            t0 = float(starts[g]); t1 = t0 + rng.uniform(28, 40)
            sub = ids[:: max(1, len(ids) // 3000)]; m = self._offscreen_offset(T[0][None] + self.O[sub], side, shifts=self._hold_shifts(T, min(t0, self.TT - 1)))
            t0, dur_ = self._arrival(m, t0, max(1.0, t1 - t0)); t1 = t0 + dur_
            e = smoothstep((self.t - t0) / dur_)
            Ts.append(T + ((1 - e) * m)[:, None] * side[None]); Ys.append(yaw + (1 - e) * math.radians(rng.uniform(-30, 30)))
            self._event("enter", int(round(max(0.0, t0))), ids, None, subtype="converge", stream=g + 1, start_offset_m=round(m, 1), arrive_frame=int(round(t1)),
                        direction=[round(float(x), 4) for x in side])
            near = np.nonzero((1 - e) * m <= float(self.ext[0]))[0]            # first frame the stream is within one swarm half-width of its final place
            joins.append((int(near[0]) if len(near) else int(round(t1)), g, ids))
        self._set(Ts, Ys)
        joins.sort(key=lambda x: (x[0], x[1])); base = [joins[0][2]]
        for tj, g, ids in joins[1:]:                                           # scripted merges: each later stream joins the streams that arrived before it
            self._event("merge", max(1, tj), ids, np.concatenate(base), subtype="converge_join", stream=g + 1)
            base.append(ids)

    def _flyby(self, rng):
        """the swarm starts completely outside the frame, crosses the view at constant speed over the whole clip and leaves on the other side (a trailing group lags behind)."""
        dirn = self.ex * rng.choice([-1.0, 1.0]); tilt = rng.uniform(-0.12, 0.12); dirn = unit(dirn + tilt * self.ez)
        sub = np.arange(0, self.N, max(1, self.N // 3000)); P = self.C0[None] + self.O[sub]
        m0 = self._offscreen_offset(P, -dirn); m1 = self._offscreen_offset(P, dirn)
        s_ = self.O @ dirn; tail = s_ < np.quantile(s_, float(self.params.get("tail_frac", 0.2))); self.grp = tail.astype(np.int32)
        lag = rng.uniform(0.08, 0.15)
        Ts, Ys = [], []
        vf = min((m0 + m1) / ((self.TT - 1) / self.fps), float(self.params.get("flyby_mps", 9.5))) / self.fps   # m / frame, <= 9.5 m/s
        mid = 0.5 * (m1 - m0); lagm = lag * min(m0 + m1, vf * (self.TT - 1))
        for g, l in ((0, 0.0), (1, lagm)):
            Ts.append(self.C0[None] + (mid + vf * (self.t - (self.TT - 1) / 2) - l)[:, None] * dirn[None]); Ys.append(np.full(self.TT, math.radians(rng.uniform(-5, 5))))
        self._set(Ts, Ys)
        self._event("enter", 1, np.nonzero(~tail)[0], np.nonzero(tail)[0], subtype="flyby", start_offset_m=round(m0, 1), exit_offset_m=round(m1, 1), tail_lag=round(lag, 3))

    def _split_merge(self, rng):
        """split into 2 (or 3) groups that drift apart, then turn back and merge into one swarm; params.cycles (default 2) split-merge cycles spread over the clip."""
        parts = int(self.params.get("parts", 2)); T, yaw, _ = self.cruise_track(rng=rng)
        a0 = math.radians(rng.uniform(-30, 30)); n = unit(math.cos(a0) * self.ex + math.sin(a0) * self.ez)
        s_ = self.O @ n + self._cut(self.O); q = np.quantile(s_, np.linspace(0, 1, parts + 1)[1:-1]); self.grp = np.digitize(s_, q).astype(np.int32)
        cyc = int(self.params.get("cycles", 2)); lo, hi = 0.08 * self.F, 0.92 * self.F; L_ = (hi - lo) / cyc
        ids = [np.nonzero(self.grp == g)[0] for g in range(parts)]
        offs = [np.zeros((self.TT, 3)) for _ in range(parts)]
        for c in range(cyc):
            fs = int(round(lo + c * L_ + 0.02 * L_)); fe = int(round(lo + (c + 1) * L_ - 0.02 * L_))
            bump = np.sin(math.pi * np.clip((self.t - fs) / max(1, fe - fs), 0, 1)) ** 2
            sep = min(rng.uniform(9, 15) * (fe - fs) / (math.pi * self.fps), rng.uniform(0.8, 1.2) * 2 * self.ext[0], float(self.params.get("max_sep_frames", 0.7)) * 2 * self.D * math.tan(math.radians(self.cam["hfov"]) / 2))   # wide swarms: groups stay partly in view
            for g in range(parts):
                sign = (g - (parts - 1) / 2) / max(1e-9, (parts - 1) / 2)
                offs[g] += (bump * sep * 0.5 * sign)[:, None] * n[None] + (bump * sep * rng.uniform(-0.1, 0.2))[:, None] * self.ey[None]
            self._event("split", fs, ids[0], np.concatenate(ids[1:]), subtype="split_merge", parts=parts, cycle=c + 1, normal=[round(float(x), 4) for x in n])
            self._event("merge", fe, ids[0], np.concatenate(ids[1:]), subtype="split_merge", cycle=c + 1)
        self._set([T + offs[g] for g in range(parts)], [yaw] * parts)

    # ---------------------------------------------------------------- terrain / trees
    def _lift(self):
        """per group and frame: lift so every drone is >= tree top + 2 m (gen_fma_v2 keep-out map) and >= 3 m above the ground;
        the lift is smoothed in time (running max over +-6 frames, then a 9-frame box), like gen_fma_v2's APPROACH crown lift."""
        need = np.zeros((self.TT, self.G), np.float32)
        for t in range(self.TT):
            P = self.positions_t(t, lift=False)
            req = np.maximum(self.park.top_at(P), 3.0) - P[:, 2]
            np.maximum.at(need[t], self.grp, np.maximum(req, 0.0).astype(np.float32))
        sm = np.stack([need[max(0, i - 6): i + 7].max(0) for i in range(self.TT)])
        ker = np.ones(9) / 9.0; pad = np.pad(sm, ((4, 4), (0, 0)), mode="edge")
        sm = np.stack([np.convolve(pad[:, g], ker, mode="valid") for g in range(self.G)], 1)
        self.lift = np.maximum(sm, need)                     # never below the hard requirement
        if getattr(self, "dyn", False):                      # deforming swarm: one lift for all groups (per-group lifts would cut steps
            # into the formation where groups touch), rate-limited (climb <= 2.5 m/s, descent <= 1.2 m/s: starts climbing early enough)
            nd = need.max(1).astype(float); t_ = np.arange(self.TT); up = 2.5 / self.fps; dn = 1.2 / self.fps
            dt_ = t_[None, :] - t_[:, None]                  # [t, t'] = t' - t
            cone = np.where(dt_ >= 0, nd[None, :] - up * dt_, nd[None, :] + dn * dt_).max(1)
            pad = np.pad(cone, (4, 4), mode="edge"); cone = np.maximum(np.convolve(pad, np.ones(9) / 9.0, mode="valid"), cone)
            self.lift = np.repeat(cone[:, None].astype(np.float32), self.G, 1)
        self.T = self.T.copy(); self.T[..., 2] += self.lift

    # ---------------------------------------------------------------- evaluation
    def positions_t(self, t, lift=True):
        g = self.grp
        if getattr(self, "dyn", False):
            P = self._dyn_positions(t, push=lift)
            if lift and hasattr(self, "lift"): P[:, 2] += self.lift[min(max(t, 0), self.TT - 1)][g]
            return P
        T = self.T[t]; O = self.O
        P = T[g] + rotz_apply(O, self.yaw[t][g]) + self.J[t][g, self.bkt] if hasattr(self, "J") else T[g] + rotz_apply(O, self.yaw[t][g])
        return P

    def group_poses(self, t):
        """(G, 3) translation, (G,) yaw radians, (G, B, 3) bucket offsets for USD."""
        return self.T[t], self.yaw[t], self.J[t]

    def summary(self, every=10):
        out = []
        for t in list(range(1, self.F + 1, every)) + [self.F]:
            P = self.positions_t(t); uv, z = project(P, self.cam, self.W, self.H)
            inimg = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
            fx = self.W / 2 / math.tan(math.radians(self.cam["hfov"]) / 2); px = fx * self.span / np.maximum(z, 1e-3)
            clr = P[:, 2] - np.maximum(self.park.top_at(P), 3.0)
            out.append(dict(frame=t, in_image_frac=round(float(inimg.mean()), 3), span_px_median=round(float(np.median(px[inimg])), 2) if inimg.any() else None,
                            span_px_p95=round(float(np.percentile(px[inimg], 95)), 2) if inimg.any() else None,
                            min_cam_dist_m=round(float(np.linalg.norm(P - self.cam["eye"], axis=1).min()), 1), min_clearance_m=round(float(clr.min()), 2),
                            alt_median_m=round(float(np.median(P[:, 2])), 1)))
        return out
