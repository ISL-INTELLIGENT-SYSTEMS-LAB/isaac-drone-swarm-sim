"""Drone / distractor ids and the mask files (used by render_clip.py and every label tool, so they all read and write the same format).

Instance-segmentation id -> label id:
  drone prims      /Root/VS/g_GGGG/b_BB/d_NNNNNN/... -> drone id NNNNNN (1..N)
  distractor prims /Root/DX/<name>/...             -> distractor id 1..M via dx2id (own id space, own mask; never in the drone mask)
  anything else (trees, grass, ground, sky)        -> 0

Mask files (lossless):
  masks/<frame>.npz      key "ids", uint32 (H, W): 0 = background, k = drone k. Supports N up to MAX_DRONES (200k+ fine).
  masks_dx/<frame>.npz   key "ids", uint32 (H, W): 0 = background, j = distractor j (1..M).
  masks16/<frame>.png    optional 16-bit PNG copy of the drone mask, only written when N + M <= 65,535 (config "mask_png16")."""
import os, re
import numpy as np

MAX_DRONES = 1_000_000          # practical limit of the package (ids are uint32 in the masks)
MAX_ID_16 = 65535
MASK_DTYPE = "uint32"
MASK_FORMAT = "npz (numpy savez_compressed, key 'ids', uint32, lossless; 0 = background)"
RX_D = re.compile(r"/Root/VS/g_\d+/b_\d+/d_(\d+)")


def drone_name(k): return f"d_{k:06d}"


def drone_path(k, grp, bkt):
    """prim path of drone id k (1-based) as authored by render_clip.py"""
    return f"/Root/VS/g_{int(grp[k - 1]):04d}/b_{int(bkt[k - 1]):02d}/{drone_name(k)}/c/asset"


def build_luts(id_to_labels, rmax, dx2id):
    lut = np.zeros(rmax + 1, np.int64); lutd = np.zeros(rmax + 1, np.int64); bad = 0
    for key, pth in id_to_labels.items():
        kk = int(key)
        if kk > rmax: continue
        pth = str(pth)
        if pth.startswith("/Root/VS/"):
            m_ = RX_D.match(pth)
            if m_ is None: bad += 1; continue
            lut[kk] = int(m_.group(1))
        elif pth.startswith("/Root/DX/"):
            did = dx2id.get(pth.split("/")[3])
            if did is not None: lutd[kk] = did
    return lut, lutd, bad


def to_masks(seg, id_to_labels, dx2id, n_drones):
    """-> drone mask uint32, distractor mask uint32, drone mask int64, unmatched /Root/VS paths, max raw id"""
    seg = np.asarray(seg).astype(np.int64); rmax = int(seg.max()) if seg.size else 0
    lut, lutd, bad = build_luts(id_to_labels, rmax, dx2id); full = lut[seg]; fulld = lutd[seg]
    assert n_drones <= MAX_DRONES and int(full.max(initial=0)) <= n_drones and int(full.min(initial=0)) >= 0
    return full.astype(np.uint32), fulld.astype(np.uint32), full, bad, rmax


def save_mask(path, m):
    np.savez_compressed(path, ids=np.ascontiguousarray(m, dtype=np.uint32))


def load_mask(path):
    with np.load(path) as z:
        a = z["ids"]
    assert a.dtype == np.uint32 and a.ndim == 2, (path, a.dtype, a.shape)
    return a


def mask_path(clip, fo, kind="masks"): return os.path.join(clip, kind, f"{fo:06d}.npz")


def read(clip, fo, kind="masks"): return load_mask(mask_path(clip, fo, kind))


def png16_allowed(n_drones, n_distractors): return n_drones + n_distractors <= MAX_ID_16


def save_png16(path, m):
    from PIL import Image
    assert int(m.max(initial=0)) <= MAX_ID_16
    Image.fromarray(m.astype(np.uint16)).save(path, compress_level=6)
