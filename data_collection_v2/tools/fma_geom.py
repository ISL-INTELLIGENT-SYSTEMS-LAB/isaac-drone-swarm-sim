"""Camera geometry for fma_dataset_v1 (numpy only, no Isaac Sim needed).

Conventions (see README):
- World: Z up, metres. Pixel coordinates: OpenCV style, (0, 0) is the CENTRE of the top-left pixel.
- Replicator camera_params: cameraViewTransform V and cameraProjection P are row-vector 4x4 matrices:
  clip = [X, Y, Z, 1] @ V @ P ; ndc = clip[:2] / clip[3] ; u = (ndc_x + 1) / 2 * W - 0.5 ; v = (1 - ndc_y) / 2 * H - 0.5
- K, R, t below are OpenCV (camera looks along +z, y down): x_cam = R @ X_world + t ; [u, v, 1] ~ K @ x_cam.
- distance_to_image_plane depth == x_cam[2] (metres). Sky pixels have depth inf.
- Homographies map REFERENCE pixels -> MOVING pixels: p_mov ~ H @ p_ref."""
import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0])

def mats(cam):
    """cam: dict with 'cameraViewTransform' and 'cameraProjection' (16 floats each, row-major as written by Replicator)."""
    return np.asarray(cam["cameraViewTransform"], float).reshape(4, 4), np.asarray(cam["cameraProjection"], float).reshape(4, 4)

def project_vp(Xw, V, P, W, H):
    """Project world points (n,3) with Replicator's own matrices. Returns pixels (n,2) and depth (n,) along the optical axis."""
    Xh = np.concatenate([np.asarray(Xw, float), np.ones((len(Xw), 1))], 1)
    Xc = Xh @ V; clip = Xc @ P; ndc = clip[:, :2] / clip[:, 3:4]
    return np.stack([(ndc[:, 0] + 1) / 2 * W - 0.5, (1 - ndc[:, 1]) / 2 * H - 0.5], 1), -Xc[:, 2]

def K_from_P(P, W, H):
    return np.array([[W / 2 * P[0, 0], 0.0, W / 2 * (1 - P[2, 0]) - 0.5],
                     [0.0, H / 2 * P[1, 1], H / 2 * (1 + P[2, 1]) - 0.5],
                     [0.0, 0.0, 1.0]])

def Rt_from_V(V):
    """World -> OpenCV camera. V is row-vector, so the column-vector world->USD-camera matrix is V.T."""
    M = V.T; R_usd, t_usd = M[:3, :3], M[:3, 3]
    return FLIP @ R_usd, FLIP @ t_usd

def camera(cam, W, H):
    V, P = mats(cam); K = K_from_P(P, W, H); R, t = Rt_from_V(V)
    return {"K": K, "R": R, "t": t, "V": V, "P": P, "W": W, "H": H, "C": -R.T @ t}

def project(c, Xw):
    x = (c["R"] @ np.asarray(Xw, float).T).T + c["t"]; uv = (c["K"] @ x.T).T
    return uv[:, :2] / uv[:, 2:3], x[:, 2]

def fit_homography(p, q):
    """Normalized DLT, exact for noise-free points (same as cv2.findHomography(p, q, 0)). Returns H with H[2,2] = 1."""
    def norm(a):
        m = a.mean(0); s = np.sqrt(2) / max(np.mean(np.linalg.norm(a - m, axis=1)), 1e-12)
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    T1, T2 = norm(p), norm(q)
    ph = (T1 @ np.c_[p, np.ones(len(p))].T).T; qh = (T2 @ np.c_[q, np.ones(len(q))].T).T
    A = []
    for (x, y, w), (u, v, z) in zip(ph, qh):
        A.append([0, 0, 0, -z * x, -z * y, -z * w, v * x, v * y, v * w])
        A.append([z * x, z * y, z * w, 0, 0, 0, -u * x, -u * y, -u * w])
    Hn = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    Hm = np.linalg.inv(T2) @ Hn @ T1
    return Hm / Hm[2, 2]

def H_plane_projected(cref, cmov, z0=0.0, extent=400.0, n=21):
    """Method from the ground-truth notes: project a world grid on the plane z = z0 with Replicator's V/P (row vectors,
    v flip, -0.5 pixel-centre shift) into both cameras and fit the homography. Points behind either camera are dropped."""
    g = np.linspace(-extent, extent, n); X, Y = np.meshgrid(g, g)
    Cr = cref["C"]; Xw = np.stack([X.ravel() + Cr[0], Y.ravel() + Cr[1], np.full(X.size, z0)], 1)
    pr, dr = project_vp(Xw, cref["V"], cref["P"], cref["W"], cref["H"]); pm, dm = project_vp(Xw, cmov["V"], cmov["P"], cmov["W"], cmov["H"])
    ok = (dr > 0.1) & (dm > 0.1)
    return fit_homography(pr[ok], pm[ok])

def H_plane_analytic(cref, cmov, z0=0.0):
    """Same plane homography from K, R, t: H = K2 [r1 r2 r3*z0+t]_2 ([r1 r2 r3*z0+t]_1)^-1 K1^-1."""
    def G(c): R, t = c["R"], c["t"]; return c["K"] @ np.c_[R[:, 0], R[:, 1], R[:, 2] * z0 + t]
    Hm = G(cmov) @ np.linalg.inv(G(cref)); return Hm / Hm[2, 2]

def H_infinity(cref, cmov):
    """Homography of points at infinity (sky): H = K2 R2 R1^T K1^-1. Exact for EVERY pixel when the two cameras share a centre."""
    Hm = cmov["K"] @ cmov["R"] @ cref["R"].T @ np.linalg.inv(cref["K"]); return Hm / Hm[2, 2]

def apply_H(Hm, pts):
    ph = np.c_[pts, np.ones(len(pts))] @ Hm.T; return ph[:, :2] / ph[:, 2:3]

def correspondences(depth_ref, cref, cmov, depth_mov=None, rel_tol=0.01, abs_tol=0.05):
    """Dense ground-truth correspondences ref -> mov from depth and poses (works with parallax).
    Returns flow (H, W, 2) = pixel position in mov (NaN where invalid) and a uint8 code map:
      0 invalid / out of view, 1 visible finite-depth point, 2 sky (infinite depth, mapped with H_infinity), 3 occluded in mov."""
    Hh, Ww = depth_ref.shape; v, u = np.mgrid[0:Hh, 0:Ww].astype(np.float64)
    pix = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)
    d = depth_ref.astype(np.float64).ravel(); fin = np.isfinite(d) & (d > 0) & (d < 1e7)
    rays = np.linalg.inv(cref["K"]) @ pix
    out = np.full((u.size, 2), np.nan); code = np.zeros(u.size, np.uint8)
    # finite points
    xc = rays[:, fin] * d[fin]; Xw = cref["R"].T @ (xc - cref["t"][:, None])
    x2 = cmov["R"] @ Xw + cmov["t"][:, None]; z2 = x2[2]; uv2 = (cmov["K"] @ x2)[:2] / np.where(np.abs(z2) < 1e-9, 1e-9, z2)
    inb = (z2 > 0) & (uv2[0] > -0.5) & (uv2[0] < Ww - 0.5) & (uv2[1] > -0.5) & (uv2[1] < Hh - 0.5)
    idx = np.nonzero(fin)[0]; c = np.zeros(len(idx), np.uint8); c[inb] = 1
    if depth_mov is not None:
        ii = np.nonzero(inb)[0]; ui = np.clip(np.rint(uv2[0, ii]).astype(int), 0, Ww - 1); vi = np.clip(np.rint(uv2[1, ii]).astype(int), 0, Hh - 1)
        dm = depth_mov[vi, ui].astype(np.float64); occ = ~(np.abs(dm - z2[ii]) <= rel_tol * z2[ii] + abs_tol); c[ii[occ]] = 3
    code[idx] = c; m = c == 1; out[idx[m]] = uv2[:, m].T
    if depth_mov is not None: out[idx[c == 3]] = np.nan
    # sky
    sk = ~fin
    if sk.any():
        Hinf = H_infinity(cref, cmov); q = Hinf @ pix[:, sk]; ok = q[2] > 0; q = q[:2] / q[2]
        inb = ok & (q[0] > -0.5) & (q[0] < Ww - 0.5) & (q[1] > -0.5) & (q[1] < Hh - 0.5)
        si = np.nonzero(sk)[0]
        if depth_mov is not None:
            ii = np.nonzero(inb)[0]; ui = np.clip(np.rint(q[0, ii]).astype(int), 0, Ww - 1); vi = np.clip(np.rint(q[1, ii]).astype(int), 0, Hh - 1)
            blocked = np.isfinite(depth_mov[vi, ui]) & (depth_mov[vi, ui] < 1e7); inb[ii[blocked]] = False; code[si[ii[blocked]]] = 3
        code[si[inb]] = 2; out[si[inb]] = q[:, inb].T
    return out.reshape(Hh, Ww, 2).astype(np.float32), code.reshape(Hh, Ww)

def plane_mask(depth, c, z0=0.0, rel_tol=0.0005, abs_tol=0.02):
    """Pixels whose depth equals the depth of the plane z = z0 along that ray (i.e. the visible pixel IS the plane)."""
    Hh, Ww = depth.shape; v, u = np.mgrid[0:Hh, 0:Ww].astype(np.float64)
    rays = np.linalg.inv(c["K"]) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)   # camera coords with z = 1
    dw = c["R"].T @ rays; Cz = c["C"][2]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z0 - Cz) / dw[2]          # ray parameter; since rays have z_cam = 1, s is the plane depth
    s = s.reshape(Hh, Ww); d = depth.astype(np.float64)
    return np.isfinite(d) & (s > 0) & (np.abs(d - s) <= rel_tol * s + abs_tol)

def dbscan(pts, eps, min_pts):
    """Tiny DBSCAN (O(n^2), fine for a few hundred points). Returns labels, -1 = noise / straggler."""
    n = len(pts); lab = np.full(n, -1); 
    if n == 0: return lab
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2); nb = [np.nonzero(D[i] <= eps)[0] for i in range(n)]
    core = np.array([len(x) >= min_pts for x in nb]); cid = 0
    for i in range(n):
        if lab[i] != -1 or not core[i]: continue
        lab[i] = cid; st = list(nb[i])
        while st:
            j = st.pop()
            if lab[j] == -1:
                lab[j] = cid
                if core[j]: st.extend(nb[j])
        cid += 1
    return lab
