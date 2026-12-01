# Running data collection v2 on the lab GPU machines (Vector), headless Linux

No GUI is needed anywhere: every command below runs over SSH. Items marked **(check)** have not been tried on the Vector machines yet;
confirm them on the first run. Everything else was run on the Windows PC (same code, `QUALITY=preview`) or is plain shell.

## Quick start: the two presets

After the one-time setup (section 1), from `data_collection_v2/`:

```bash
# test video: horizon_split_medium_05 (clear sky, few distractors), camera 0, 150 frames, QUALITY=max
./tools/run_preset.sh test_video
#   -> out/test_video/horizon_split_medium_05_cam0.mp4      the rendered video
#      out/test_video/horizon_split_medium_05_cam0_gt.mp4   same frames with the GT drawn (drone boxes, cluster polygons + ids, split event)
#      out/test_video/horizon_split_medium_05/              full GT: masks, masks_all, gt.txt, gt_distractors.txt, clusters_gt.jsonl, cluster_lineage.json, ...

# small dataset: 9 horizon_split sequences (sparse / medium / dense, varied sky, weather and camera rigs), 4 cameras each,
# train 6 / val 1 / test 2 by sequence, full individual + cluster GT
nohup ./tools/run_preset.sh small > logs/small.out 2>&1 &
#   -> out/small/<seq_id>/..., out/small/splits.json, out/small/summary.json, out/small/checks/validation.json
```

The same through the Isaac Sim container (section 4): `./tools/run_docker.sh test_video`, `./tools/run_docker.sh small`.

Both presets render **distractors** (birds: small flocks and tree-line birds 5-50 m above the ground, an occasional soaring hawk up to
150 m, always 15 m or more from every drone; helicopters 150-300 m, small planes 300-1,500 m, at realistic
speeds and distances so the aircraft look small; `few` or `many` per sequence) with their own labels: `masks_all/`
(ids 1001+ bird, 2001+ plane, 3001+ helicopter), `gt/gt_distractors.txt`, and `distractors` in `frames.jsonl`. Distractors are never in
`masks/`, `gt/gt.txt` or any cluster: cluster polygons, members and lineage are built from drones only (GT_FORMAT.md).

| preset | sequences | cameras | frames | split |
|---|---|---|---|---|
| `test_video` | horizon_split_medium_05 | cam0 | 150 | (test clip) |
| `small` | train: horizon_split_sparse_00 (clear, no overlay), medium_00 (dusk, fog), dense_00 (overcast), sparse_01 (cloudy, haze), medium_01 (overcast, light rain), dense_02 (clear); val: medium_04 (dusk, haze); test: medium_05 (clear), dense_05 (overcast, heavy rain) | 4 | 150 | 6 / 1 / 2 |
| `full` | all 72 (54 view-family sequences of 60 frames + 18 horizon_split of 150) | 4 | 60 / 150 | 4 / 1 / 1 per group |

Options for any preset: `OUT=<dir>`, `QUALITY=preview` (fast check render), `SEQ_IDS=<id,id,...>`, `NCAM=1..4`, `FRAMES_SPLIT=<n>`,
`SKY_OVERRIDE=clear|cloudy|overcast|dusk` and `OVERLAY_OVERRIDE=none|haze|fog|rain_light|rain_heavy` (replace the scheduled sky / weather,
for check renders; recorded in meta.json `sky_overlay_override`). The bird models are in git (`birds/`, no download step).
Presets are resumable: run the same command again and finished sequences (`meta.json`) are skipped.

## 1. One-time setup (copy-paste)

```bash
git clone -b data-collection-v2 <repo-url> isaac-drone-swarm-sim && cd isaac-drone-swarm-sim/data_collection_v2
export PY=<isaac-sim folder>/python.sh               # (check) the Isaac Sim 6.2 standalone python; see "Isaac Sim python" below
$PY -m pip install --user opencv-python-headless imageio-ffmpeg   # cv2 for make_park / validate; ffmpeg binary for the mp4s
./tools/fetch_assets.sh                              # ~1.2 GB: NVIDIA trees / grass / shrubs, Poly Haven models, 4k PBR ground scans; builds the ground masks
mkdir -p logs out
```

- `ds_tools/common.py` (drone kit) is found one folder up; otherwise `export REPO_TOOLS=/path/to/ds_tools`.
- Sky HDRIs and the drone models are streamed from NVIDIA's public content server at render time, so the machine needs outbound HTTPS **(check)**.
- Isaac Sim python: the standalone install runs scripts with `./python.sh path/to/script.py` from its root folder (Isaac Sim 6.2
  docs, "Python Environment Installation"). A pip install of `isaacsim` works too: then `PY=python` inside that environment **(check)**.
- `fetch_assets.sh` downloads the 4k ground scans by default (used by `QUALITY=max`); `GROUND_RES=2k ./tools/fetch_assets.sh` gets the 2k
  set used by the previews. The generator falls back to whichever set exists.

## 2. Verify (about 15-30 minutes)

```bash
nvidia-smi                                                         # GPU visible, driver loaded
QUALITY=preview OUT=out/check ./tools/run_preset.sh test_video      # fast renderer: checks the install, assets, GT and mp4 path
QUALITY=max FRAMES_SPLIT=10 OUT=out/check_max ./tools/run_preset.sh test_video   # path tracing on 10 frames (check, see below)
```

What to look at:
1. `logs/preset_test_video.log`: `render {...}` line shows the profile (`PathTracing` with 128 spp for max), `ground: PBR material ... 4k`,
   `grass clumps`, `trees rendered 5240 of 5240`, and `DONE ... sec ... vram peak <MB>` (seconds and GPU memory for the sequence).
2. `out/check/checks/validation.json`: `cluster_gt.problems` all 0, `cluster_gt.scripted_check` status `ok`; `distractor_separation`
   all 0 (distractors never in drone labels); `ids` / `projection` as in earlier runs.
3. Open `out/check/horizon_split_medium_05_cam0_gt.mp4`: one cluster polygon comes in over the far tree line, then splits into two
   (new ids, `split C1 -> C2,C3` shown on the split frame), drone boxes in white.
4. `out/check_max/...cam0.mp4`: path-traced frames are noise-free (denoiser on) and the shadows are soft. **(check)**: the path-tracing
   settings (`/rtx/rendermode` PathTracing, `/rtx/pathtracing/spp`, `totalSpp`, `maxBounces`, `optixDenoiser`) are the documented Kit RTX
   settings but have not been rendered on this scene yet; if frames look noisy raise `PT_SPP` (e.g. 32) or `RT`, if a frame takes too long
   lower them. Time per frame and memory at max quality are unknown until this run.

## 3. Full run

```bash
nohup ./tools/run_preset.sh full > logs/run_all.out 2>&1 &         # all 72 sequences -> data/, QUALITY=max, single pass
PASSES=split nohup ./tools/run_preset.sh full > logs/run_all.out 2>&1 &   # if a single pass runs out of GPU memory (rgb pass + masks pass)
```

Keep runs alive after logging out with `nohup` (above), `tmux` or `screen` **(check that one exists)**. Run one Isaac process per GPU at a
time. On a machine with several GPUs, run one chunk per GPU: `CUDA_VISIBLE_DEVICES=1 START=36 END=72 OUT=data ./tools/run_all.sh` **(check)**.

## 4. Docker instead of the local install (optional)

`tools/run_docker.sh` runs the same presets in NVIDIA's Isaac Sim container `nvcr.io/nvidia/isaac-sim:6.2.0` (the tag in the Isaac Sim 6.2
container installation guide). Needs the NVIDIA container toolkit (check with `docker run --rm --gpus all ubuntu nvidia-smi`).

```bash
docker pull nvcr.io/nvidia/isaac-sim:6.2.0           # (check) whether this machine needs `docker login nvcr.io` first
./tools/run_docker.sh test_video
./tools/run_docker.sh small
./tools/run_docker.sh                                # no argument: tools/run_all.sh (full run, START / END / PASSES as above)
```

**(check)** NVIDIA's guide runs the container as user 1234:1234; this script runs it as your own user (`-u $(id -u):$(id -g)`, HOME=/tmp)
so the output files stay yours. If Isaac Sim fails to start for permissions, drop the `-u` option and `chown` the output afterwards.
Caches are kept in `~/.cache/isaac-docker` between runs.

## 5. Check and copy back

```bash
$PY tools/make_index.py data && $PY tools/validate.py data checks --frames 0,30,-1
du -sh data                                  # about 150-200 MB per 60-frame sequence, 400-500 MB per horizon_split sequence (check)
```

Copy `data/` (or `out/small/`) with `rsync -a --partial` or an SFTP client. Do not copy `cache/` (USD stage cache) or `logs/`.

## Settings

| variable | default (QUALITY=max / preview) | meaning |
|---|---|---|
| `QUALITY` | `max` | profile; `preview` only for check images on a small GPU (README "Quality profiles") |
| `RENDERER` | `PathTracing` / `RayTracedLighting` | Isaac Sim renderer |
| `RT` | `8` / `4` | subframes per frame (path tracing: accumulation steps) |
| `PT_SPP`, `PT_BOUNCES`, `PT_DENOISE` | `16`, `6`, `1` | path-tracing samples per subframe, bounces, OptiX denoiser |
| `GROUND_RES` | `4k` / `2k` | ground scan resolution |
| `GRASS_PROFILE`, `GRASS_MAX` | `max` 1,500,000 / `preview` 450,000 | grass distance bands (max: denser, to 450 m) and clump cap |
| `GRASS` | `1` | 3D grass and undergrowth (`0`: ground material only) |
| `MASK_PASS` | `same` | `same` / `rgb` / `masks` (gen_fma_v2.py header); `run_all.sh` sets it from `PASSES` |
| `TREE_CULL` | `none` (`frustum` in the masks pass) | render only the trees that can appear in a camera |
| `GROUND_MAT` | `pbr` | `pbr`: six scanned PBR layers; `preview`: the old single colour texture |
| `SEQ_IDS`, `SEQ_START`, `SEQ_END` | all 72 | which sequences |
| `NCAM` | `4` | cameras per sequence (the first NCAM of the same rig) |
| `FRAMES`, `FRAMES_SPLIT` | `60`, `150` | frames per view-family / horizon_split sequence |
| `SEED`, `CAM_H_MIN`, `CAM_H_MAX`, `FOREST_ISO`, `FOREST_AMBIENT`, `FOREST_GI` | see `DATA_COLLECTION.md` | |
