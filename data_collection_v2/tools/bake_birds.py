"""Bake the bird models used as distractors into small pose files: birds/<name>.npz (+ birds/<name>_albedo.png).

Each .npz holds K wing-beat poses of one model in the generator's local bird frame (+X forward, +Y left, +Z up,
origin at the body, wingspan 1 m; the generator scales it to the bird's real span) and the topology:
  P (K,V,3) float16 points, N (K,V,3) int8 normals (x127), F (T,3) int32 triangles, UV (V,2) float16, glide (int, the pose
  with the wings level and spread), hz_note, source, license.
At render time the generator blends two neighbouring poses per frame (wing-beat phase) and the glide pose (gliding / soaring),
so the wings really flap; nothing is skinned inside Isaac Sim.

Sources (downloaded by this script; the baked files are stored in git under birds/, with birds/NOTICE.md):
  small birds: GeoBirdModel v2.0.0 (GeoPressure), glTF with a 'Fly' wing-beat animation, CC BY 4.0 (attribution in NOTICE.md)
  crow:        tevy.dev 'hooded-crow' v1, glTF with a 'fly' wing-beat animation, CC0 1.0. Its textures are KTX2/Basis,
               which this script does not decode: the crow gets a plain near-black feather material (carrion / American crow look).
               The file uses meshopt compression: decoded first with gltf-transform (npx @gltf-transform/cli copy + dequantize).
  hawk:        no free animated hawk model was found (Poly Haven and NVIDIA have no birds; the CC0 hawks found are static poses),
               so the hawk is procedural (this script): broad tapered wings with slotted primaries, fanned tail, a feather texture,
               shoulder / wrist hinges, 16 poses.
usage: python tools/bake_birds.py [work_dir]       (needs numpy, pillow (webp); node / npx only for the crow)"""
import io, json, math, os, struct, subprocess, sys, urllib.request
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "birds")
WORK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "cache", "birds_src")
K = 16          # poses per wing beat
GEO = "https://cdn.jsdelivr.net/gh/GeoPressure/GeoBirdModel@v2.0.0/models/{}.glb"
SMALL = {"pipit": "Anthus_pratensis", "nightingale": "Luscinia_megarhynchos", "ouzel": "Turdus_torquatus"}   # meadow pipit, nightingale, ring ouzel
CROW = "https://tevy.dev/models/hooded-crow/v1/lod0.glb"

def get(url, dst):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True); req = urllib.request.Request(url, headers={"User-Agent": "fma-dataset"})
        open(dst, "wb").write(urllib.request.urlopen(req, timeout=120).read())
    return dst

# ---------------- minimal glTF reader + skinning ----------------
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
class GLB:
    def __init__(self, path):
        b = open(path, "rb").read(); L = struct.unpack("<I", b[12:16])[0]; self.j = json.loads(b[20:20 + L])
        o = 20 + L; self.bin = b[o + 8:o + 8 + struct.unpack("<I", b[o:o + 4])[0]] if o < len(b) else b""
    def acc(self, i):
        a = self.j["accessors"][i]; bv = self.j["bufferViews"][a["bufferView"]]; dt = np.dtype(CT[a["componentType"]]); n = NC[a["type"]]
        st = bv.get("byteStride", dt.itemsize * n); off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(self.bin, np.uint8, count=st * (a["count"] - 1) + dt.itemsize * n, offset=off)
        x = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * n), (st, 1)).copy().view(dt).reshape(a["count"], n)
        if a.get("normalized"): x = x.astype(np.float32) / float(np.iinfo(dt).max)
        return x.astype(np.float32) if dt != np.uint32 and a["type"] != "SCALAR" or dt == np.float32 else x
    def image(self, i):
        im = self.j["images"][i]; bv = self.j["bufferViews"][im["bufferView"]]; o = bv.get("byteOffset", 0)
        return Image.open(io.BytesIO(self.bin[o:o + bv["byteLength"]])).convert("RGB")

def qmat(q):
    x, y, z, w = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def trs(t, r, s):
    M = np.eye(4); M[:3, :3] = qmat(r) * np.asarray(s)[None]; M[:3, 3] = t; return M
def node_local(n):
    if "matrix" in n: return np.array(n["matrix"], float).reshape(4, 4).T
    return n.get("translation", [0, 0, 0]), n.get("rotation", [0, 0, 0, 1]), n.get("scale", [1, 1, 1])

def sample(g, anim, tt):
    """local TRS of every node at time tt (animation channels override the rest pose)."""
    loc = []
    for n in g.j["nodes"]:
        v = node_local(n); loc.append(list(v) if not isinstance(v, np.ndarray) else v)
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]; ti = g.acc(s["input"])[:, 0]; vo = g.acc(s["output"]); interp = s.get("interpolation", "LINEAR")
        if interp == "CUBICSPLINE": vo = vo.reshape(len(ti), 3, -1)[:, 1]
        tq = float(np.clip(tt, ti[0], ti[-1])); k = int(np.clip(np.searchsorted(ti, tq) - 1, 0, len(ti) - 2)) if len(ti) > 1 else 0
        a = 0.0 if len(ti) == 1 or interp == "STEP" else (tq - ti[k]) / max(ti[k + 1] - ti[k], 1e-9)
        v0, v1 = vo[k], vo[min(k + 1, len(vo) - 1)]; path = ch["target"]["path"]; nd = ch["target"]["node"]
        if isinstance(loc[nd], np.ndarray): continue
        if path == "rotation":
            if np.dot(v0, v1) < 0: v1 = -v1
            v = (1 - a) * v0 + a * v1; v = v / np.linalg.norm(v)
        else: v = (1 - a) * v0 + a * v1
        loc[nd][{"translation": 0, "rotation": 1, "scale": 2}[path]] = v
    par = {}
    for i, n in enumerate(g.j["nodes"]):
        for c in n.get("children", []): par[c] = i
    glob = [None] * len(loc)
    def G(i):
        if glob[i] is None:
            L = loc[i] if isinstance(loc[i], np.ndarray) else trs(*loc[i]); glob[i] = (G(par[i]) @ L) if i in par else L
        return glob[i]
    return [G(i) for i in range(len(loc))]

def skinned_poses(g, anim_name, n_pose):
    mesh_node = next(i for i, n in enumerate(g.j["nodes"]) if "mesh" in n and "skin" in n)
    sk = g.j["skins"][g.j["nodes"][mesh_node]["skin"]]; prim = g.j["meshes"][g.j["nodes"][mesh_node]["mesh"]]["primitives"][0]
    A = prim["attributes"]; X = g.acc(A["POSITION"]).astype(float); Nn = g.acc(A["NORMAL"]).astype(float); UV = g.acc(A["TEXCOORD_0"])
    Jt = g.acc(A["JOINTS_0"]).astype(int); Wt = g.acc(A["WEIGHTS_0"]).astype(float); Wt /= Wt.sum(1, keepdims=True) + 1e-12
    IB = g.acc(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1); Fc = g.acc(prim["indices"]).reshape(-1, 3).astype(np.int32)
    anim = next(a for a in g.j["animations"] if a.get("name", "").lower() == anim_name.lower())
    ti = np.concatenate([g.acc(s["input"])[:, 0] for s in anim["samplers"]]); t0, t1 = float(ti.min()), float(ti.max())
    names = [g.j["nodes"][j].get("name", "") for j in sk["joints"]]
    P, Nm, joints = [], [], []
    Xh = np.c_[X, np.ones(len(X))]
    for k in range(n_pose):
        Gm = sample(g, anim, t0 + (t1 - t0) * k / n_pose)
        JM = np.stack([Gm[j] @ IB[q] for q, j in enumerate(sk["joints"])])            # (J,4,4)
        M = np.einsum("vk,vkij->vij", Wt, JM[Jt])                                       # (V,4,4)
        P.append(np.einsum("vij,vj->vi", M, Xh)[:, :3]); n_ = np.einsum("vij,vj->vi", M[:, :3, :3], Nn); Nm.append(n_ / (np.linalg.norm(n_, axis=1, keepdims=True) + 1e-12))
        joints.append({nm: Gm[j][:3, 3].copy() for nm, j in zip(names, sk["joints"])})
    return np.array(P), np.array(Nm), Fc, UV, joints, prim

def to_bird_frame(P, Nm, joints, head, wl, wr, body, tail=None):
    """rotate / scale so +X = forward (tail -> body, or body -> head), +Y = left wing, +Z = up, origin at the body, wingspan 1 m (widest pose)."""
    J = joints[0]; fwd = (J[body] - J[tail]) if tail else (J[head] - J[body]); left = np.mean([j[wl] - j[wr] for j in joints], 0)
    fwd = fwd / np.linalg.norm(fwd); left = left - fwd * np.dot(left, fwd); left /= np.linalg.norm(left); up = np.cross(fwd, left)
    R = np.stack([fwd, left, up]); Q = np.einsum("ij,kvj->kvi", R, P - J[body][None, None]); Nr = np.einsum("ij,kvj->kvi", R, Nm)
    span = max(float(np.ptp(q[:, 1])) for q in Q); return Q / span, Nr, span

def glide_pose(Q):
    """the pose whose wings are most level and widest (tips near body height)."""
    sc = []
    for q in Q:
        tips = q[np.abs(q[:, 1]) > 0.4 * np.abs(q[:, 1]).max()]; sc.append(np.abs(tips[:, 2]).mean() - 0.5 * np.ptp(q[:, 1]))
    return int(np.argmin(sc))

def save(name, Q, Nr, Fc, UV, glide, albedo, meta):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), P=Q.astype(np.float16), N=np.round(Nr * 127).astype(np.int8), F=Fc.astype(np.int32),
                        UV=UV.astype(np.float16), glide=np.int32(glide), meta=json.dumps(meta))
    albedo.save(os.path.join(OUT, name + "_albedo.png"), optimize=True)
    print(name, "poses", Q.shape, "tris", len(Fc), "glide pose", glide, "extent", np.round(np.ptp(Q.reshape(-1, 3), 0), 3).tolist())

def bake_small():
    for nm, sp in SMALL.items():
        g = GLB(get(GEO.format(sp), os.path.join(WORK, sp + ".glb"))); P, Nm, Fc, UV, J, prim = skinned_poses(g, "Fly", K)
        Q, Nr, span = to_bird_frame(P, Nm, J, "head", "wing_out.L", "wing_out.R", "root")
        tex = g.j["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]; t_ = g.j["textures"][tex]
        src = t_.get("extensions", {}).get("EXT_texture_webp", {}).get("source", t_.get("source")); im = g.image(src); im = im.resize((512, 512), Image.LANCZOS)
        save(f"small_{nm}", Q, Nr, Fc, UV, glide_pose(Q), im, dict(source=GEO.format(sp), species=sp.replace("_", " "), license="CC-BY-4.0",
             attribution="GeoBirdModel: GeoPressure/GeoBirdModel, from huashu-bird-sticker illustrations by Huashu, CC BY 4.0", animation="Fly (1 s loop)"))

def bake_crow():
    src = get(CROW, os.path.join(WORK, "hooded_crow_lod0.glb")); dec = os.path.join(WORK, "hooded_crow_plain.glb")
    if not os.path.exists(dec):
        tmp = os.path.join(WORK, "hooded_crow_dec.glb")
        subprocess.run(["npx", "--yes", "@gltf-transform/cli@4", "copy", src, tmp], check=True)
        subprocess.run(["npx", "--yes", "@gltf-transform/cli@4", "dequantize", tmp, dec], check=True)
    g = GLB(dec); P, Nm, Fc, UV, J, prim = skinned_poses(g, "fly", K)
    Q, Nr, span = to_bird_frame(P, Nm, J, "head", "hand_L", "hand_R", "chest", tail="hips")   # level the body (the head is raised)
    # KTX2 / Basis texture not decoded here: plain feather black with a faint sheen variation
    rng = np.random.default_rng(3); a = (np.full((256, 256, 3), 16, np.float32) + rng.normal(0, 2.5, (256, 256, 1))).clip(0, 255).astype(np.uint8)
    save("crow", Q, Nr, Fc, UV, glide_pose(Q), Image.fromarray(a), dict(source="https://tevy.dev/models/hooded-crow (v1, lod0)", license="CC0-1.0",
         note="geometry and 'fly' animation from the model; plain near-black material (the model's KTX2 textures are not decoded)", animation="fly (0.4 s loop)"))

# ---------------- procedural hawk (buteo-like) ----------------
def hawk_mesh(sh_deg, wr_deg, tail_fan):
    """one pose: body + head + fanned tail + two wings (inner arm hinged at the shoulder, hand at the wrist, 5 slotted primaries).
    Unscaled metres for a ~1.2 m bird, later normalised to 1 m span. Returns verts, uvs, tris."""
    V, UVs, T = [], [], []
    def quad_strip(rows, u0, u1, vrow):   # rows: list of (n,3) arrays, same n; uv band [u0,u1] x vrow
        base = len(V); n = len(rows[0])
        for r, row in enumerate(rows):
            for c, p in enumerate(row): V.append(p); UVs.append((u0 + (u1 - u0) * c / (n - 1), vrow[0] + (vrow[1] - vrow[0]) * r / (len(rows) - 1)))
        for r in range(len(rows) - 1):
            for c in range(n - 1):
                a = base + r * n + c; T.extend([(a, a + 1, a + n + 1), (a, a + n + 1, a + n)])
    # body: ellipsoid of revolution along X (length 0.52 m incl. head), uv band v in [0, 0.25]
    xs = np.linspace(-0.2, 0.3, 14); ring = np.linspace(0, 2 * math.pi, 13)
    rad = lambda x: 0.075 * np.sqrt(np.clip(1 - ((x - 0.03) / 0.27) ** 2, 0.02, 1)) * (1 - 0.35 * (x > 0.17) * (x - 0.17) / 0.13)
    quad_strip([np.c_[np.full(13, x), rad(x) * np.cos(ring), 0.85 * rad(x) * np.sin(ring) + 0.01 * (x > 0.2)] for x in xs], 0.0, 0.25, (0.0, 0.25))
    # tail: fan from x=-0.17 to -0.42, half-width 0.05 -> 0.07 + 0.09 * fan; uv band 0.25-0.5
    tw = 0.07 + 0.09 * tail_fan; th = np.linspace(-1, 1, 7)
    quad_strip([np.c_[np.full(7, -0.17), 0.05 * th, np.zeros(7)], np.c_[-0.4 + 0.03 * (1 - th ** 2), tw * th, np.full(7, -0.005)]], 0.25, 0.5, (0.0, 0.25))
    for s in (1, -1):   # wings: chord profile along span, shoulder at y=0.04, wrist at 0.30, tip 0.60 (half span)
        sh, wr = math.radians(sh_deg), math.radians(wr_deg)       # + = wing up, same on both sides
        def place(y, x):
            # y along the span from the shoulder: arm rotated by sh at the shoulder, hand by sh + wr from the wrist (y = 0.26)
            if y <= 0.26: yy, zz = y * math.cos(sh), y * math.sin(sh)
            else: d = y - 0.26; yy, zz = 0.26 * math.cos(sh) + d * math.cos(sh + wr), 0.26 * math.sin(sh) + d * math.sin(sh + wr)
            return np.array([x, s * (0.04 + yy), zz + 0.02])
        ys = np.linspace(0, 0.5, 11); lead = lambda y: 0.12 - 0.05 * (y / 0.5) ** 2; trail = lambda y: -0.17 + 0.03 * (y / 0.5)
        rows = [np.array([place(y, lead(y) + (trail(y) - lead(y)) * c / 4) for c in range(5)]) for y in ys]
        rows = [np.array(r) for r in zip(*rows)]           # rows across chord, columns along span
        quad_strip(rows, 0.5, 0.95, (0.3, 0.7) if s > 0 else (0.7, 0.3))
        for f_ in range(5):   # slotted primaries ("fingers") from the hand tip, fanning
            y0 = 0.5; ang = math.radians(-12 + 9 * f_); L = 0.11 - 0.012 * abs(f_ - 1.5); w = 0.012
            x0 = lead(0.5) + (trail(0.5) - lead(0.5)) * (0.15 + 0.17 * f_)
            pts = [place(y0 + L * q * math.cos(ang), x0 + L * q * math.sin(ang) + dx) for q in (0, 1) for dx in (-w, w)]
            b = len(V); V.extend(pts); UVs.extend([(0.96, 0.1 * f_), (0.99, 0.1 * f_), (0.96, 0.1 * f_ + 0.08), (0.99, 0.1 * f_ + 0.08)]); T.extend([(b, b + 1, b + 3), (b, b + 3, b + 2)])
    return np.array(V, float), np.array(UVs, float), np.array(T, np.int32)

def vnormals(P, F):
    n = np.zeros_like(P); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for i in range(3): np.add.at(n, F[:, i], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

def bake_hawk():
    Q, Ns = [], []
    for k in range(K):
        ph = 2 * math.pi * k / K; sh = 6 + 38 * math.sin(ph); wr = -6 - 14 * max(0.0, -math.sin(ph)) + 8 * math.sin(ph)   # downstroke / upstroke with a folding hand
        if k == 0: sh, wr = 6.0, -2.0     # pose 0 = soaring: slight dihedral, hand level (glide pose)
        V, UV, F = hawk_mesh(sh, wr, 0.6 if k == 0 else 0.3); Q.append(V); Ns.append(vnormals(V, F))
    Q = np.array(Q); span = max(float(np.ptp(q[:, 1])) for q in Q); Q = Q / span
    # feather texture: body / tail band (u<0.5) warm brown, pale breast; wings brown with dark trailing band and dark primaries
    H_, W_ = 256, 256; u = np.linspace(0, 1, W_)[None, :, None]; v = np.linspace(0, 1, H_)[:, None, None]; rng = np.random.default_rng(7)
    base = np.array([0.36, 0.25, 0.15]) * (1 + 0.15 * rng.normal(0, 1, (H_, W_, 1)).clip(-2, 2))
    img = np.broadcast_to(base, (H_, W_, 3)).copy()
    img = np.where((u < 0.25) & (np.abs(v - 0.5) < 0.15), img * 0.6 + np.array([0.75, 0.68, 0.55]) * 0.4, img)   # pale underside
    img = np.where((u >= 0.25) & (u < 0.5) & (np.abs(np.sin(v * 40)) > 0.85), img * 0.55, img)                 # tail bars
    img = np.where(u > 0.82, img * 0.35, img); img = np.where((u >= 0.5) & ((np.abs(v - 0.3) < 0.04) | (np.abs(v - 0.7) < 0.04)), img * 0.5, img)
    save("hawk", Q, np.array(Ns), F, UV, 0, Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)),
         dict(source="procedural (tools/bake_birds.py)", license="generated, no third-party asset", animation="16 procedural wing-beat poses; pose 0 = soaring"))

if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True); bake_small(); bake_crow(); bake_hawk()
