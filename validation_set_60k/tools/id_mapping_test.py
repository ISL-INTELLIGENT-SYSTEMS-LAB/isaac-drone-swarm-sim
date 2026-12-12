"""Offline test of the drone-id logic at 60k-200k drones (no Isaac, no GPU; drones only, synthetic pixels).
A. LUT test: builds the real 60,000-drone hierarchy (group / bucket from the cruise__path_level plan), the prim path of every drone as
   render_clip.py authors it, a shuffled raw instance-segmentation id space like Replicator's (2 sub-meshes per drone + trees / ground /
   distractor prims, ~ 130k entries), a 1920x1080 segmentation image with every drone present, then runs idmap.to_masks (the code the
   renderer uses) and checks: every drone k -> id k with its exact pixel count, ids unique, max id = N, no overflow, uint32 .npz mask
   round trip exact, distractors only in their own mask, non-drone prims -> 0. Run with --n 60000 and --n 200000 (ids above 65,535).
   Also: the optional 16-bit PNG is only allowed when N + M <= 65,535, and ids above N are rejected.
B. --synthetic-clip DIR: writes a drones-only synthetic clip (60k drones of the cruise__path_level plan projected with the clip camera,
   discs painted far-to-near, flat sky + grey ground) in the renderer's file layout, then runs label_check, blur_check (ids > 1000) and the
   GT v2 builder on it, to test those tools at 60k. The pixels are synthetic, not rendered.
usage: python id_mapping_test.py [--n 60000] [--synthetic-clip DIR] [--frames 3] [--clip cruise__path_level]"""
import os, sys, json, time, argparse, subprocess, io
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import idmap as IDM, valset_spec as VSS
from park_geom import intrinsics, world_to_cam


def lut_test(N, grp, bkt, W=1920, H=1080, seed=7):
    rng = np.random.default_rng(seed); t0 = time.time()
    n_sub = 2; n_other = 3000; n_dx = 12
    R = N * n_sub + n_other + n_dx * 2; raw = rng.permutation(np.arange(1, R + 1) * 3 + 11)      # sparse, shuffled raw ids
    lab = {}; k_of_raw = {}; j = 0
    for k in range(1, N + 1):
        p = IDM.drone_path(k, grp, bkt)
        for s in ("body/mesh", "props/mesh"): lab[str(raw[j])] = f"{p}/{s}"; k_of_raw[int(raw[j])] = k; j += 1
    for i in range(n_other): lab[str(raw[j])] = f"/Root/Trees/inst/proto_{i % 52}/mesh_{i}"; j += 1
    dx2id = {}; dx_raw = {}
    for d in range(n_dx):
        dx2id[f"bird_{d:03d}"] = d + 1
        for s in ("body", "wing"): lab[str(raw[j])] = f"/Root/DX/bird_{d:03d}/{s}"; dx_raw[int(raw[j])] = d + 1; j += 1
    assert j == R
    # segmentation image: every drone gets 2..30 pixels (both of its sub-meshes), distractors a few, trees fill some background
    seg = np.zeros(H * W, np.int64); pos = 0; want = np.zeros(N + 1, np.int64)
    perm = rng.permutation(H * W); npx = rng.integers(2, max(3, min(31, (H * W - 260000) // N)), N)
    draw = np.array(sorted(k_of_raw.items()))                                   # (raw, k)
    by_k = {}
    for rid, k in draw: by_k.setdefault(int(k), []).append(int(rid))
    for k in range(1, N + 1):
        n = int(npx[k - 1]); ids = perm[pos:pos + n]; pos += n; r2 = by_k[k]; seg[ids] = np.where(np.arange(n) % 2 == 0, r2[0], r2[1]); want[k] = n
    dx_ids = list(dx_raw.items()); want_dx = np.zeros(n_dx + 1, np.int64)
    for rid, d in dx_ids: n = 5; seg[perm[pos:pos + n]] = rid; pos += n; want_dx[d] += n
    tree_raw = [int(r) for r, p in lab.items() if p.startswith("/Root/Trees")][:500]
    seg[perm[pos:pos + 200000]] = rng.choice(tree_raw, 200000); pos += 200000
    seg = seg.reshape(H, W)
    m16, md16, full, bad, rmax = IDM.to_masks(seg, lab, dx2id, N)
    cnt = np.bincount(m16.ravel().astype(np.int64), minlength=N + 1); cntd = np.bincount(md16.ravel().astype(np.int64), minlength=n_dx + 1)
    buf = io.BytesIO(); IDM.save_mask(buf, m16); mask_bytes = buf.tell(); buf.seek(0); back = IDM.load_mask(buf).astype(np.int64)
    res = dict(n_drones=N, idToLabels_entries=len(lab), raw_max_id=rmax, unmatched_vs_paths=bad, mask_dtype=str(m16.dtype), mask_npz_bytes=mask_bytes, max_id=int(m16.max()),
               all_drones_present=bool((cnt[1:] > 0).all()), unique_ids=int((cnt[1:] > 0).sum()), pixel_counts_exact=bool(np.array_equal(cnt[1:], want[1:])),
               background_px_exact=bool(cnt[0] == H * W - want.sum()), distractor_counts_exact=bool(np.array_equal(cntd[1:], want_dx[1:])),
               drone_and_distractor_overlap_px=int(((m16 > 0) & (md16 > 0)).sum()), uint32_roundtrip_exact=bool(np.array_equal(back, m16.astype(np.int64))),
               ids_ge_1000=int((cnt[1000:] > 0).sum()), ids_gt_65535=int((cnt[65536:] > 0).sum()), png16_allowed=IDM.png16_allowed(N, n_dx), seconds=round(time.time() - t0, 1))
    res["PASS"] = bool(res["all_drones_present"] and res["unique_ids"] == N and res["pixel_counts_exact"] and res["background_px_exact"] and res["distractor_counts_exact"]
                       and res["drone_and_distractor_overlap_px"] == 0 and res["uint32_roundtrip_exact"] and res["max_id"] == N and bad == 0)
    return res


def limit_test():
    N = 200000; grp = np.zeros(N, int); bkt = np.zeros(N, int); ks = (1, 1000, 65535, 65536, 65537, 131072, 199999, 200000)
    lab = {str(k + 100): IDM.drone_path(k, grp, bkt) + "/m" for k in ks}
    seg = np.array([[k + 100 for k in ks] + [0, 7]]); m32, md32, full, bad, _ = IDM.to_masks(seg, lab, {}, N)
    buf = io.BytesIO(); IDM.save_mask(buf, m32); buf.seek(0); back = IDM.load_mask(buf).astype(np.int64)
    ok_big = m32.tolist() == [list(ks) + [0, 0]] and back.tolist() == m32.astype(np.int64).tolist() and m32.dtype == np.uint32
    rej = IDM.png16_allowed(65535, 0) and not IDM.png16_allowed(65530, 6) and not IDM.png16_allowed(200000, 0)
    os.environ["VS_N"] = "200000"
    try: VSS.load_config(); cfg200k = True
    except AssertionError: cfg200k = False
    finally: os.environ.pop("VS_N", None)
    rej = rej and cfg200k
    try:
        bad_lab = {"5": IDM.drone_path(2, np.zeros(2, int), np.zeros(2, int))}; IDM.to_masks(np.array([[5]]), bad_lab, {}, 1); over = False
    except AssertionError: over = True
    return dict(ids_up_to_200000_map_and_roundtrip=bool(ok_big), png16_only_when_n_plus_m_le_65535_and_config_accepts_200k=bool(rej), id_above_n_rejected=over, PASS=bool(ok_big and rej and over))


def synthetic_clip(out, plan, cam, W, H, frames, cfg):
    """drones-only synthetic clip in the renderer's layout (pixels painted, not rendered)."""
    N = plan.N; K = intrinsics(cam["hfov"], W, H); R = world_to_cam(cam); C = np.asarray(cam["eye"], float)
    for d in ("hdr", "depth", "masks", "masks_dx", "drones", "frames"): os.makedirs(os.path.join(out, d), exist_ok=True)
    def proj(P):
        q = (P - C) @ R.T; z = q[:, 2]; zz = np.where(np.abs(z) < 1e-6, 1e-6, z); return np.c_[K[0, 0] * q[:, 0] / zz + K[0, 2], K[1, 1] * q[:, 1] / zz + K[1, 2]], z
    yy, xx = np.mgrid[0:H, 0:W]
    for fo in frames:
        P = plan.positions_t(fo); uv, z = proj(P); uvm, _ = proj(plan.positions_t(fo - 1)); uvp, _ = proj(plan.positions_t(fo + 1)); vel = (uvp - uvm) / 2
        rad = np.maximum(0.45 * K[0, 0] * plan.span / np.maximum(z, 1e-3) * 0.5, 0.5)
        m = np.zeros((H, W), np.uint32); dep = np.full((H, W), np.inf, np.float32); dep[H // 2 + 120:] = 60.0
        order = np.argsort(-z)
        for k in order:
            if z[k] <= 0: continue
            u, v, r = uv[k, 0], uv[k, 1], rad[k]
            x0, x1 = int(max(0, np.floor(u - r))), int(min(W - 1, np.ceil(u + r))); y0, y1 = int(max(0, np.floor(v - r))), int(min(H - 1, np.ceil(v + r)))
            if x0 > x1 or y0 > y1: continue
            sx, sy = xx[y0:y1 + 1, x0:x1 + 1], yy[y0:y1 + 1, x0:x1 + 1]; inside = (sx - u) ** 2 + (sy - v) ** 2 <= r * r
            m[y0:y1 + 1, x0:x1 + 1][inside] = k + 1; dep[y0:y1 + 1, x0:x1 + 1][inside] = z[k]
        hdr = np.empty((H, W, 3), np.float32); hdr[:] = (0.45, 0.6, 0.85); hdr[H // 2 + 120:] = (0.18, 0.2, 0.12); hdr[m > 0] = (0.03, 0.03, 0.035)
        np.save(os.path.join(out, "hdr", f"{fo:06d}.npy"), hdr.astype(np.float16)); np.savez_compressed(os.path.join(out, "depth", f"{fo:06d}.npz"), depth=dep)
        IDM.save_mask(IDM.mask_path(out, fo), m); IDM.save_mask(IDM.mask_path(out, fo, "masks_dx"), np.zeros((H, W), np.uint32))
        if IDM.png16_allowed(N, 0): os.makedirs(os.path.join(out, "masks16"), exist_ok=True); IDM.save_png16(os.path.join(out, "masks16", f"{fo:06d}.png"), m)
        cnt = np.bincount(m.ravel().astype(np.int64), minlength=N + 1)[1:]
        inimg = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ci = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1); cj = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1); dc = dep[cj, ci]; mc = m[cj, ci].astype(np.int64)
        covered = inimg & np.isfinite(dc) & (dc < z - np.maximum(0.5, 0.02 * z))
        occl = np.where(~inimg, -1, np.where(covered & (mc > 0) & (mc != np.arange(1, N + 1)), 2, np.where(covered, 1, 0))).astype(np.int8)
        np.savez_compressed(os.path.join(out, "drones", f"{fo:06d}.npz"), center_px=uv.astype(np.float32), depth_m=z.astype(np.float32), in_image=inimg, mask_px=cnt.astype(np.int32),
                            vel_px=vel.astype(np.float32), pos_w=P.astype(np.float32), occl=occl)
        json.dump(dict(frame=fo, camera=dict(K=K.tolist(), R=R.tolist(), t=(-R @ C).tolist()), n_drones=N, n_visible=int((cnt >= 4).sum()), n_ignore=int(((cnt >= 1) & (cnt <= 3)).sum()),
                       n_any_px=int((cnt > 0).sum()), distractors=[], synthetic=True), open(os.path.join(out, "frames", f"{fo:06d}.json"), "w"))
    np.savez_compressed(os.path.join(out, "drones_static.npz"), id=np.arange(1, N + 1, dtype=np.int32), span_m=plan.span.astype(np.float32), group=plan.grp, bucket=plan.bkt, **plan.member_sets)
    json.dump(dict(synthetic=True, resolution=[W, H], build=dict(n_drones=N), n_distractors=0, events=plan.events, fps=cfg["fps"], frames_total=plan.F, pattern=plan.pattern),
              open(os.path.join(out, "render_info.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60000); ap.add_argument("--synthetic-clip"); ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--clip", default="cruise__path_level")
    a = ap.parse_args(); os.environ["VS_N"] = str(a.n); cfg = VSS.load_config(); W, H = cfg["resolution"]
    clip = [c for c in VSS.clips(cfg) if c["clip_id"] == a.clip][0]; cams = VSS.cameras(cfg)
    cfg["frames"] = max(a.frames, 3); t0 = time.time(); plan = VSS.make_plan(cfg, clip, cams); t_plan = time.time() - t0
    rep = dict(plan=dict(n=plan.N, groups=plan.G, buckets=int(plan.bkt.max()) + 1, seconds=round(t_plan, 1)))
    rep["lut"] = lut_test(a.n, plan.grp, plan.bkt, W, H); print("LUT", json.dumps(rep["lut"]), flush=True)
    rep["limit"] = limit_test(); print("LIMIT", json.dumps(rep["limit"]), flush=True)
    if a.synthetic_clip:
        out = a.synthetic_clip; t0 = time.time(); synthetic_clip(out, plan, cams[clip["camera"]], W, H, list(range(1, a.frames + 1)), cfg); rep["synthetic_write_s"] = round(time.time() - t0, 1)
        t0 = time.time(); rc = subprocess.call([sys.executable, os.path.join(HERE, "label_check.py"), out]); rep["label_check"] = dict(exit=rc, seconds=round(time.time() - t0, 1),
                                                                                                                                  result=json.load(open(os.path.join(out, "label_check.json")))["PASS"])
        bf = 2 if a.frames <= 3 else a.frames // 2        # a mid-clip frame: converge / flyby clips have no drone in view in the first frames
        t0 = time.time(); rc = subprocess.call([sys.executable, os.path.join(HERE, "blur_check.py"), out, str(bf), "--out", os.path.join(out, "blur_check_2.json")])
        rep["blur_check"] = dict(exit=rc, seconds=round(time.time() - t0, 1), **{k: v for k, v in json.load(open(os.path.join(out, "blur_check_2.json"))).items() if k != "stats"})
        t0 = time.time(); rc = subprocess.call([sys.executable, os.path.join(HERE, "build_gt_v2_valset.py"), out]); rep["gt_v2"] = dict(exit=rc, seconds=round(time.time() - t0, 1))
    rep["PASS"] = bool(rep["lut"]["PASS"] and rep["limit"]["PASS"] and (not a.synthetic_clip or (rep["label_check"]["result"] and rep["blur_check"]["PASS"] and rep["gt_v2"]["exit"] == 0)))
    print("ID_MAPPING_TEST", "PASS" if rep["PASS"] else "FAIL"); json.dump(rep, open(os.path.join(a.synthetic_clip or ".", "id_mapping_test.json"), "w"), indent=1)
    sys.exit(0 if rep["PASS"] else 1)


if __name__ == "__main__":
    main()
