"""Seeded, vectorised swarm patterns for the 60k validation set (pure numpy, no N x N tables, no Isaac).

Motion model (cheap to render at 60k): every drone k belongs to one rigid motion group g(k) and one jitter bucket b(k):
    P_k(t) = T[t, g] + Rz(yaw[t, g]) @ O_k + J[t, g, b]
T / yaw are the group trajectories, O_k the drone's fixed offset in its group, J a small per-bucket bob (8 buckets per group with
their own phases), so a frame only needs len(groups) x (1 + buckets) USD xform writes, not 60k.
Splits, break-offs and peel-offs are separate groups that leave the main swarm; peel-offs can be single drones.
Per-drone motion (default on, Plan._setup_drone_motion): every drone also moves on its own around its lattice slot, O_k -> O_k + D_k(t)
(independent wander + a slow coherent flow field), and J is then zero; the renderer writes each drone prim's translate per frame.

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
    shape: ellipsoid (semi-axes ~ aspect), sphere, sheet (thin wall facing the camera), column (long thin line), ring (torus standing
    in the u-w plane, facing the camera), vee (V / chevron in the u-w plane). Any N up to 1,000,000.
    Irregular shapes (IRREGULAR: blob, lobes, crescent, stream, pancake, core_halo, scatter) are seeded subsets of the same jittered grid,
    see _field(); plane ("uw" / "uv") only applies to them."""
    assert shape in SHAPES, shape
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
        self.shape = str(self.params.get("shape", "ellipsoid"))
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
        self.D = D; self.C0 = np.asarray(cam["eye"], float) + fw * D
        self.TT = F + 2; t = np.arange(self.TT, dtype=float); self.t = t
        self.grp = np.zeros(N, np.int32); self.G = 1
        self.span = rng.uniform(0.3, 1.0, N)                  # rotor-tip span (m), as gen_fma_v2
        self.yaw0 = rng.uniform(0, 360, N)
        getattr(self, "_" + pattern)(np.random.default_rng([self.seed, 2]))
        self.G = int(self.grp.max()) + 1
        brng = np.random.default_rng([self.seed, 3])
        self.bkt = brng.integers(0, N_BUCKETS, N).astype(np.int16)
        ph = brng.uniform(0, 2 * math.pi, (self.G, N_BUCKETS, 3)); w = 2 * math.pi * brng.uniform(0.25, 0.5, (self.G, N_BUCKETS, 3)) / fps
        amp = np.array([0.12, 0.12, 0.25])
        self.J = (amp[None, None, None] * np.sin(w[None] * t[:, None, None, None] + ph[None])).astype(np.float32)
        if self.motion: self.J[:] = 0.0          # per-drone motion replaces the per-bucket bob (buckets stay in the hierarchy, at rest)
        self._lift()

    # ---------------------------------------------------------------- per-drone motion
    def _setup_drone_motion(self, jit, rng):
        """Independent per-drone motion around each drone's lattice slot (params: drone_motion (default true), wander_m, flow_lip, flow_m).
        Offset of drone k at time t, swarm-local axes:  slot_k + wander_k(t) + flow(slot_k, t)
          wander_k(t): per axis r * (0.7 sin(w1 t + p1) + 0.3 sin(w2 t + p2)), own frequencies (0.08-0.3 Hz, 0.3-0.7 Hz) and phases per
                       drone and axis, so |wander|_inf <= r. Replaces the static +-0.2 spacing jitter (r defaults to 0.16 x spacing).
          flow(x, t):  6 travelling plane waves (wavelength ~1.2 x swarm size, 0.03-0.12 Hz) along random directions: slow coherent drift,
                       speed and heading changes that vary across the swarm. Amplitudes are set so the field is Lipschitz <= flow_lip
                       (inf-norm, default 0.08), which caps the amplitude at about flow_lip x wavelength / 11.
        Slots are on a grid with step s (= spacing) in the swarm-local axes, so for any two drones of one formation
          |x_i - x_j| >= |x_i - x_j|_inf >= s (1 - flow_lip) - 2 r = 1.2 m at the defaults (2 m spacing): the same 0.6 x spacing minimum as the
        static grid. Rigid group motion (T, yaw) does not change distances inside a group."""
        N, s = self.N, self.spacing
        self.r_w = float(self.params.get("wander_m", 0.16 * s)); self.flow_lip = float(self.params.get("flow_lip", 0.08))
        self.min_sep_bound = s * (1.0 - self.flow_lip) - 2.0 * self.r_w
        assert self.min_sep_bound >= 0.6 * s - 1e-6, f"wander_m / flow_lip too large: min separation bound {self.min_sep_bound:.3f} m < {0.6 * s:.3f} m"
        f2w = 2 * math.pi / self.fps
        self.jit = np.asarray(jit, np.float32); self.slot = (self.L - jit).astype(np.float64)
        self.w1 = (rng.uniform(0.08, 0.3, (N, 3)) * f2w).astype(np.float32); self.p1 = rng.uniform(0, 2 * math.pi, (N, 3)).astype(np.float32)
        self.w2 = (rng.uniform(0.3, 0.7, (N, 3)) * f2w).astype(np.float32); self.p2 = rng.uniform(0, 2 * math.pi, (N, 3)).astype(np.float32)
        nw = 6; lam0 = float(np.clip(1.2 * 2 * float(np.max(self.ext)), 40.0, 600.0))
        d = rng.normal(size=(nw, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); lam = lam0 * rng.uniform(0.7, 1.4, nw)
        self.fk = d * (2 * math.pi / lam)[:, None]                                    # wave vectors (1/m)
        a = rng.normal(size=(nw, 3)); self.fa = a / np.linalg.norm(a, axis=1, keepdims=True)   # displacement directions
        wgt = rng.uniform(0.5, 1.0, nw); wgt /= wgt.sum()
        self.fA = self.flow_lip * wgt / np.abs(self.fk).sum(1)                        # sum_i A_i |k_i|_1 = flow_lip
        cap = self.params.get("flow_m")
        if cap is not None: self.fA *= min(1.0, float(cap) / max(1e-9, self.fA.sum()))
        self.fw = rng.uniform(0.03, 0.12, nw) * f2w; self.fp = rng.uniform(0, 2 * math.pi, nw)

    def drone_offset(self, t):
        """(N, 3) per-drone displacement (world axes) added to O at time index t (zeros without drone_motion)."""
        if not self.motion: return np.zeros((self.N, 3))
        tt = np.float32(t)
        wl = self.r_w * (0.7 * np.sin(self.w1 * tt + self.p1) + 0.3 * np.sin(self.w2 * tt + self.p2))
        fl = np.sin(self.slot @ self.fk.T - self.fw * float(t) + self.fp) @ (self.fA[:, None] * self.fa)
        Dl = wl.astype(np.float64) - self.jit + fl
        return Dl[:, :1] * self.ex + Dl[:, 1:2] * self.ey + Dl[:, 2:3] * self.ez

    def drone_local(self, t, dyaw=0.0):
        """(N, 3) translate of every drone prim inside its group xform at time t (the renderer's per-drone pose): O + drone_offset,
        turned by -dyaw when the built hierarchy is rotated by dyaw (preview)."""
        return rotz_apply(self.O + self.drone_offset(t), -dyaw) if dyaw else self.O + self.drone_offset(t)

    def motion_info(self):
        if not self.motion: return dict(enabled=False)
        return dict(enabled=True, wander_m=round(self.r_w, 4), flow_lip=self.flow_lip, flow_amp_sum_m=round(float(self.fA.sum()), 3),
                    flow_wavelength_m=[round(float(2 * math.pi / np.linalg.norm(k)), 1) for k in self.fk], min_sep_bound_m=round(self.min_sep_bound, 4))

    # ---------------------------------------------------------------- helpers
    def cruise_track(self, speed=None, turn_deg=None, rng=None):
        sp = float(self.params.get("speed_mps", speed if speed is not None else 5.0)) / self.fps
        turn = math.radians(float(self.params.get("turn_deg", turn_deg if turn_deg is not None else 0.0)))
        dirn = self.ex * (1 if (rng is None or rng.random() < 0.5) else -1)
        tc = self.t - self.TT / 2
        T = self.C0[None] + dirn[None] * (sp * tc)[:, None]
        yaw = turn * (self.t / self.TT)
        return T, yaw, dirn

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
        s = self.O @ n
        if parts == 2:
            thr = np.quantile(s, rng.uniform(0.4, 0.6)); self.grp = (s > thr).astype(np.int32)
        else:
            q = np.quantile(s, [1 / 3, 2 / 3]); self.grp = np.digitize(s, q).astype(np.int32)
        fs = int(round(rng.uniform(0.2, 0.4) * self.F)); width = 2 * self.ext[0]
        sep = rng.uniform(0.6, 0.9) * width; drift = rng.uniform(0.002, 0.004) * sep; prof = self.leave(fs, 40.0, sep, drift); Ts, Ys = [], []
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
        frac = rng.uniform(0.12, 0.25); s = self.O @ d; thr = np.quantile(s, 1 - frac); chunk = s > thr
        self.grp = chunk.astype(np.int32); fs = int(round(rng.uniform(0.25, 0.45) * self.F))
        dist = rng.uniform(0.8, 1.1) * 2 * self.ext[0]; prof = self.leave(fs, 45.0, dist, 0.003 * dist)
        T1 = T + prof[:, None] * d[None]
        self._set([T, T1], [yaw, yaw + smoothstep((self.t - fs) / 45.0) * math.radians(rng.uniform(-20, 20))])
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
            dist = rng.uniform(25, 60); prof = self.leave(fs, 25.0, dist, 0.01 * dist)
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
            e = smoothstep((self.t - t0) / dur)
            Ts.append(T + ((1 - e) * m)[:, None] * side[None]); Ys.append(yaw)
            self._event("enter", int(round(t0)), ids, None, side=["left", "right", "top"][[0, 1, 2][g % 3]], start_offset_m=round(m, 1), arrive_frame=int(round(t1)))
        self._set(Ts, Ys)

    def _approach(self, rng):
        eye = np.asarray(self.cam["eye"], float); fw = self.cam["fwd"]
        dmin = float(self.params.get("min_cam_dist_m", 30.0)); r = float(np.linalg.norm(self.O, axis=1).max())
        D0 = self.D * float(self.params.get("start_scale", 1.6)); D1 = max(self.D * float(self.params.get("end_scale", 0.35)), r + dmin)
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
            idx = np.nonzero(left)[0]; s_ = self.O[idx] @ d; frac = rng.uniform(0.08, 0.16)
            k = int(frac * self.N); pick = idx[np.argpartition(-s_, k - 1)[:k]]; left[pick] = False; self.grp[pick] = len(Ts)
            fs = int(round(fss[j])); dist = rng.uniform(0.7, 1.2) * 2 * self.ext[0]; prof = self.leave(fs, 45.0, dist, 0.003 * dist)
            Ts.append(T + prof[:, None] * d[None]); Ys.append(yaw + smoothstep((self.t - fs) / 45.0) * math.radians(rng.uniform(-25, 25)))
            self._event("split", fs, pick, None, subtype="breakoff", chunk_index=j + 1, fraction=round(k / self.N, 4), direction=[round(float(x), 4) for x in d])
        main = np.nonzero(left)[0]; self.member_sets["breakoff_main"] = (main + 1).astype(np.int32)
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
            e = smoothstep((self.t - t0) / max(1.0, t1 - t0))
            Ts.append(T + ((1 - e) * m)[:, None] * side[None]); Ys.append(yaw + (1 - e) * math.radians(rng.uniform(-30, 30)))
            self._event("enter", int(round(t0)), ids, None, subtype="converge", stream=g + 1, start_offset_m=round(m, 1), arrive_frame=int(round(t1)),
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
        for g, l in ((0, 0.0), (1, lag)):
            u = np.clip((self.t / (self.TT - 1)) * (1 + lag) - l, 0, 1)
            Ts.append(self.C0[None] + ((-m0 + (m0 + m1) * u))[:, None] * dirn[None]); Ys.append(np.full(self.TT, math.radians(rng.uniform(-5, 5))))
        self._set(Ts, Ys)
        self._event("enter", 1, np.nonzero(~tail)[0], np.nonzero(tail)[0], subtype="flyby", start_offset_m=round(m0, 1), exit_offset_m=round(m1, 1), tail_lag=round(lag, 3))

    def _split_merge(self, rng):
        """split into 2 (or 3) groups that drift apart, then turn back and merge into one swarm; params.cycles (default 2) split-merge cycles spread over the clip."""
        parts = int(self.params.get("parts", 2)); T, yaw, _ = self.cruise_track(rng=rng)
        a0 = math.radians(rng.uniform(-30, 30)); n = unit(math.cos(a0) * self.ex + math.sin(a0) * self.ez)
        s_ = self.O @ n; q = np.quantile(s_, np.linspace(0, 1, parts + 1)[1:-1]); self.grp = np.digitize(s_, q).astype(np.int32)
        cyc = int(self.params.get("cycles", 2)); lo, hi = 0.08 * self.F, 0.92 * self.F; L_ = (hi - lo) / cyc
        ids = [np.nonzero(self.grp == g)[0] for g in range(parts)]
        offs = [np.zeros((self.TT, 3)) for _ in range(parts)]
        for c in range(cyc):
            fs = int(round(lo + c * L_ + 0.02 * L_)); fe = int(round(lo + (c + 1) * L_ - 0.02 * L_))
            bump = np.sin(math.pi * np.clip((self.t - fs) / max(1, fe - fs), 0, 1)) ** 2
            sep = min(rng.uniform(0.8, 1.2) * 2 * self.ext[0], float(self.params.get("max_sep_frames", 0.7)) * 2 * self.D * math.tan(math.radians(self.cam["hfov"]) / 2))   # wide swarms: groups stay partly in view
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
        self.T = self.T.copy(); self.T[..., 2] += self.lift

    # ---------------------------------------------------------------- evaluation
    def positions_t(self, t, lift=True):
        g = self.grp; T = self.T[t]; O = self.O + self.drone_offset(t) if self.motion else self.O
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
