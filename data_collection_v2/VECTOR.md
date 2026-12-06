# Running data collection v2 on the lab GPU machines (Vector), headless Linux

No GUI is needed anywhere: every command below runs over SSH. Items marked **(check)** have not been tried on the Vector machines yet;
confirm them on the first run. Everything else was run on the Windows PC (same code, `QUALITY=preview`) or is plain shell.

## Copy-paste (after the one-time setup in section 1)

From `data_collection_v2/`. `PY` is Isaac Sim's `python.sh` (section 1). Outputs land under `out/` unless you set `OUT=`.

```bash
# 0. what you can run (no Isaac needed): weather, swarm patterns, camera rigs, all 72 sequences
./tools/run_preset.sh list
#    PATTERN=through_trees CAMS=trees ./tools/run_preset.sh list    # the same, filtered

# 1. varied test (field + in-trees cameras, several weathers and swarm patterns, distractors on)
#    4 sequences, 2 cameras, 40 frames (80 for horizon_split), QUALITY=max
#    -> out/test_video/<seq>/...                  full GT (masks, masks_all, gt.txt, gt_distractors.txt, clusters, lineage)
#       out/test_video/videos/<seq>_cam0.mp4    rendered video (videos/ folder)
#       out/test_video/videos/<seq>_cam0_gt.mp4 same frames with the GT drawn
#       out/test_video/checks/validation.json
./tools/run_preset.sh test_video

# 2. small dataset (11 sequences, 4 cameras, full length, train 7 / val 2 / test 2, distractors on)
#    -> out/small/<seq>/..., out/small/splits.json, out/small/summary.json, out/small/checks/validation.json
#       out/small/videos/<seq>_cam<k>.mp4 and <seq>_cam<k>_gt.mp4
nohup ./tools/run_preset.sh small > logs/small.out 2>&1 &

# 3. pick weather, pattern and camera rig yourself (first matching sequence, or ALL=1 for every match)
#    -> out/run/<seq>/...  and  out/run/videos/<seq>_cam0.mp4  (plus _gt.mp4)
WEATHER=fog PATTERN=horizon_split CAMS=field ./tools/run_preset.sh run
WEATHER=clear,fog PATTERN=through_trees CAMS=trees ./tools/run_preset.sh run
PATTERN=groups CAMS=mixed ALL=1 DENSITY=medium ./tools/run_preset.sh run
WEATHER=overcast,rain_heavy SEQ_IDS=horizon_medium_00 ./tools/run_preset.sh run

# 4. single still camera batches: ONE ground-level camera per sequence, a different viewpoint in each (README table)
#    weather (12), treeline (12: over the canopy, hidden by the crowns part of the time), orbit (12: approach and circle the camera)
#    -> out/sc/<seq>/cam0/...  and  out/sc/videos/<seq>_cam0.mp4 (plus _gt.mp4)
./tools/run_preset.sh sc_list
SEQ_IDS=sc_orbit_00 ./tools/run_preset.sh sc                       # one sequence
nohup ./tools/run_preset.sh sc_test > logs/sc_test.out 2>&1 &       # sc_weather_00, sc_treeline_00, sc_orbit_00 at 100 frames
BATCH=treeline nohup ./tools/run_preset.sh sc > logs/sc_treeline.out 2>&1 &   # a whole batch (BATCH=weather|treeline|orbit)
nohup ./tools/run_preset.sh sc > logs/sc.out 2>&1 &                 # all 36

# fast check of the install (preview renderer, same test)
QUALITY=preview OUT=out/check ./tools/run_preset.sh test_video
```

The same through the Isaac Sim container (section 4): `./tools/run_docker.sh test_video`, `./tools/run_docker.sh small`,
`./tools/run_docker.sh run`, `./tools/run_docker.sh list`.

**Videos.** Every preset (`test_video`, `small`, `run`, `full`, `sc`, `sc_test`) ends by writing the videos of every finished sequence into a `videos/` folder
inside its output folder: `<OUT>/videos/<seq>_cam<k>.mp4` (rendered frames) and `<OUT>/videos/<seq>_cam<k>_gt.mp4` (the same frames with the
ground truth drawn: per-drone boxes, cluster polygons and ids, lineage events), one pair per camera. Set `VIDEOS=0` to skip this step.
To write them afterwards: `$PY tools/make_videos.py <OUT>`. It needs ffmpeg (installed with `imageio-ffmpeg`, section 1).

Distractors (birds: small flocks and tree-line birds 5-50 m above the ground, an occasional soaring hawk up to 150 m,
always 15 m or more from every drone; helicopters 150-300 m, small planes 300-1,500 m) are on in `test_video`, `small`
and `run` (`few` or `many`). They have their own labels: `masks_all/` (ids 1001+ bird, 2001+ plane, 3001+ helicopter),
`gt/gt_distractors.txt`, and `distractors` in `frames.jsonl`. They are never in `masks/`, `gt/gt.txt` or any cluster
(GT_FORMAT.md). Set `DISTRACTORS=none` to turn them off.

### Varied test (`test_video`) — 4 sequences, 2 cameras, 40 or 80 frames

| sequence | split | pattern | cameras | sky | overlay | density |
|---|---|---|---|---|---|---|
| horizon_split_medium_05 | (clip) | horizon_split | field (across the field, pitch 1-12 deg) | clear | none | medium |
| horizon_medium_01 | (clip) | out_of | field (facing the forest, pitch 1-25 deg) | cloudy | fog | medium |
| canopy_medium_00 | (clip) | through_trees | in the trees, looking out (pitch -5 to 20 deg) | dusk | none | medium |
| up_medium_01 | (clip) | out_of | field, looking up (pitch 15-60 deg) | overcast | fog | medium |

### Small dataset (`small`) — 11 sequences, 4 cameras, 60 or 150 frames, train 7 / val 2 / test 2

| sequence | split | pattern | cameras | sky | overlay | density |
|---|---|---|---|---|---|---|
| horizon_split_sparse_00 | train | horizon_split | field | clear | none | sparse |
| horizon_medium_00 | train | along | field | clear | none | medium |
| horizon_medium_01 | train | out_of | field | cloudy | fog | medium |
| horizon_dense_01 | train | through_trees | field (facing drones coming out of the trees) | overcast | rain_heavy | dense |
| up_sparse_00 | train | groups | field, looking up | clear | none | sparse |
| canopy_medium_00 | train | through_trees | in the trees, looking out | dusk | none | medium |
| canopy_medium_01 | train | groups | in the trees, looking up through the canopy | clear | fog | medium |
| horizon_split_medium_04 | val | horizon_split | field | dusk | haze | medium |
| canopy_medium_04 | val | through_trees | in the trees, looking out | dusk | none | medium |
| horizon_split_medium_05 | test | horizon_split | field | clear | none | medium |
| canopy_sparse_05 | test | through_trees | in the trees, looking out | dusk | rain_heavy | sparse |

`full` is all 72 sequences (54 view-family of 60 frames + 18 horizon_split of 150), 4 cameras.

Options: `OUT=<dir>`, `QUALITY=preview`, `SEQ_IDS=<id,id,...>`, `NCAM=1..4`, `FRAMES`, `FRAMES_SPLIT`,
`WEATHER=clear|cloudy|overcast|dusk|none|haze|fog|rain|rain_light|rain_heavy` or a pair `WEATHER=clear,fog`,
`OVERLAY=...`, `PATTERN=horizon_split|through_trees|along|out_of|groups`, `CAMS=field|trees|mixed`,
`VIEW=up|horizon|canopy`, `DENSITY=sparse|medium|dense`, `DISTRACTORS=on|few|many|none`, `ALL=1`.
`SKY_OVERRIDE` / `OVERLAY_OVERRIDE` still work (same as `WEATHER`). Overrides are recorded in `meta.json`.
The bird models are in git (`birds/`, no download step). Presets are resumable: run the same command again
and finished sequences (`meta.json`) are skipped.

What the options mean (also printed by `./tools/run_preset.sh list`):

- **Weather.** Sky (HDRI + sun): `clear`, `cloudy`, `overcast`, `dusk`. Overlay (on `rgb` only, not `rgb_clean`, depth or masks):
  `none`, `haze`, `fog`, `rain_light`, `rain_heavy`.
- **Patterns.** `horizon_split`: a swarm comes in over the far horizon, approaches, then splits in two.
  `through_trees`: drones fly out of the forest between the trunks, below the crowns.
  `along`: drones move along the forest edge. `out_of`: drones start above the canopy and fly out over the field.
  `groups`: a volume in front of the cameras; groups may split, merge, or stay.
- **Cameras.** Every camera is a static 1-2 m tripod. `field`: in the open field (up, horizon, and horizon_split views;
  headings and pitches vary — up looks 15-60 deg up, horizon 1-25 deg, horizon_split 1-12 deg across the field).
  `trees`: in forest clearings, at least 2.5 m from leaves and trunks (canopy views; looking 5-30 deg up toward the tree line / out through gaps, or out toward the field at -5 to +20 deg).
  Each sequence has four cameras: cam0 reference, cam1 the same tripod rotated (different heading and pitch),
  cam2 a short baseline, cam3 a wide baseline (in canopy: another spot in the same or a neighbouring clearing).

### Single still camera batches (`sc`, `sc_test`) — one camera per sequence, 60 / 150 / 240 frames

36 sequences defined in `sequences/sc_weather.json`, `sc_treeline.json` and `sc_orbit.json` (full table with every sky, overlay,
viewpoint and drone count: README, "Single still camera batches"). Each has exactly one still tripod camera (`cam0`); the
viewpoint differs across sequences (field facing the tree line, beside the dirt path, forest edge looking out, forest clearing,
looking up, oblique). `NCAM` is forced to 1 for them; they cannot share a run with the 4-camera presets. Pick with `SEQ_IDS=`
(comma list) or `BATCH=` / `CAM_VIEW=` / `PATTERN=` / `DENSITY=`; `FRAMES_SC=` shortens every clip (sc_test uses 100);
`WEATHER=`, `DISTRACTORS=` and `N_DRONES=` work as for the other presets. Through the container: `SEQ_IDS=sc_orbit_00 ./tools/run_docker.sh sc`.
Check the designs without Isaac Sim: `$PY tools/check_sc.py` (prints every sequence's drone count, tripod height, time in view).

## 1. One-time setup (copy-paste)

```bash
git clone -b data-collection-v2 <repo-url> isaac-drone-swarm-sim && cd isaac-drone-swarm-sim/data_collection_v2
export PY=<isaac-sim folder>/python.sh               # (check) the Isaac Sim 6.2 standalone python; see "Isaac Sim python" below
$PY -m pip install --user opencv-python-headless imageio-ffmpeg   # cv2 for make_park / validate; ffmpeg binary for the mp4s
./tools/fetch_assets.sh                              # ~1.2 GB: NVIDIA trees / grass / shrubs, Poly Haven models, 4k PBR ground scans; builds the ground masks
mkdir -p logs out
```

- Export `PY` in this same terminal; `fetch_assets.sh` uses plain `python` if it is unset, and that interpreter has no `pxr`.
- A successful `import isaacsim` does not mean `pxr` is available. Some Isaac Sim Pythons only load `pxr` after `SimulationApp`
  starts. If a direct `pxr` import fails, `fetch_assets.sh` starts a headless Isaac Sim and runs the USD fetch scripts in that
  process (Kit startup text is normal; `running fetch_vegetation.py` can sit for a while).
- If fetch still fails with `No module named 'pxr'`, use the copy-paste fallback in README.md ("Clone and run on a Linux cluster",
  step 4).
- `data_collection_v1/ds_tools/common.py` (drone kit) is found automatically; otherwise `export REPO_TOOLS=/path/to/ds_tools`.
- Sky HDRIs and the drone models are streamed from NVIDIA's public content server at render time, so the machine needs outbound HTTPS **(check)**.
- Isaac Sim python: the standalone install runs scripts with `./python.sh path/to/script.py` from its root folder (Isaac Sim 6.2
  docs, "Python Environment Installation"). A pip install of `isaacsim` works too: then `PY=python` inside that environment **(check)**.
- Already set up before the tree update? Pull, then run `./tools/fetch_assets.sh` again: it keeps the files you have and downloads the
  new tree species (Yellow_Pine, Red_Cedar, Shumard / Scarlet oak, Sycamore, ashes). `make_park.py` rebuilds the same layout as the
  committed `assets/park/park_layout.json` and the same ground masks.
- `fetch_assets.sh` downloads the 4k ground scans by default (used by `QUALITY=max`); `GROUND_RES=2k ./tools/fetch_assets.sh` gets the 2k
  set used by the previews. The generator falls back to whichever set exists.

## 2. Verify (about 15-30 minutes)

```bash
nvidia-smi                                                         # GPU visible, driver loaded
QUALITY=preview OUT=out/check ./tools/run_preset.sh test_video      # fast renderer: checks the install, assets, GT and mp4 path
QUALITY=max FRAMES=8 FRAMES_SPLIT=8 OUT=out/check_max ./tools/run_preset.sh test_video   # path tracing on a few frames (check, see below)
```

What to look at:
1. `logs/preset_test_video.log`: `render {...}` line shows the profile (`PathTracing` with 128 spp for max), `ground: PBR material ... 4k`,
   `grass clumps`, `trees rendered 5224 of 5224`, `tree prototypes 52 species 13 leaf tints 4`, and `DONE ... sec ... vram peak <MB>` (seconds and GPU memory for the sequence).
2. `out/check/checks/validation.json`: `cluster_gt.problems` all 0; `distractor_separation` all 0 (distractors never in drone labels);
   `ids` / `projection` as in earlier runs. For the horizon_split clip, `cluster_gt.scripted_check` status `ok`.
3. Open `out/check/videos/horizon_split_medium_05_cam0_gt.mp4`: one cluster polygon comes in over the far tree line, then splits into two
   (new ids, `split C1 -> C2,C3` shown on the split frame), drone boxes in white. The other three clips show a field camera in fog,
   an in-trees camera looking out at dusk, and a field camera looking up under overcast + fog.
4. `out/check_max/videos/...cam0.mp4`: path-traced frames are noise-free (denoiser on) and the shadows are soft. **(check)**: the path-tracing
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
./tools/run_docker.sh run                            # same WEATHER / PATTERN / CAMS as above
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

Copy `data/` (or `out/small/` or `out/test_video/`) with `rsync -a --partial` or an SFTP client. Do not copy `cache/` (USD stage cache) or `logs/`.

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
| `TREE_TINTS` | `4` | leaf tint variants per species (1 = one prototype per species, less GPU memory) |
| `FOLIAGE_CLEAR_M` | `2.5` | in-trees tripods: minimum distance from the lens to any leaves / trunk |
| `SKY_OPEN_MIN` | `0.12` | canopy views (not through_trees): min fraction of cam0 rays that leave the crowns (sky / far gaps) |
| `GROUND_MAT` | `pbr` | `pbr`: six scanned PBR layers; `preview`: the old single colour texture |
| `SEQ_IDS`, `SEQ_START`, `SEQ_END` | all 72 | which sequences |
| `PATTERN`, `CAMS`, `VIEW`, `DENSITY` | (unset) | select sequences (`./tools/run_preset.sh list`) |
| `WEATHER`, `OVERLAY`, `SKY_OVERRIDE`, `OVERLAY_OVERRIDE` | scheduled | replace the scheduled sky / overlay |
| `DISTRACTORS` | scheduled (`on` in test_video / small / run) | `on` / `few` / `many` / `none` |
| `NCAM` | `4` | cameras per sequence (the first NCAM of the same rig) |
| `FRAMES`, `FRAMES_SPLIT` | `60`, `150` | frames per view-family / horizon_split sequence (`test_video` uses 40 / 80) |
| `N_DRONES` | (unset) | exact drone count for every rendered sequence, 1-999. Unset keeps the density ranges (sparse 1-10, medium 11-50, dense 51-150). 999 is the limit of this build because drone instance ids are 1-999 and distractors use 1001+. Not yet tried on the Vector above 150 |
| `SEED`, `CAM_H_MIN`, `CAM_H_MAX`, `FOREST_ISO`, `FOREST_AMBIENT`, `FOREST_GI` | see `DATA_COLLECTION.md` | |

## Lighting and materials (path tracing)

QUALITY=max renders with the path tracer, which behaves differently from the real-time renderer used for the preview check images:

- **Poly Haven plants**: their shipped materials (UsdPreviewSurface + MaterialX, 16-bit alpha maps; some MaterialX only) render as
  RTX's red error material under path tracing (red blades in the meadow, red leaves on the forest floor). `tools/grass.py` rebinds every
  Poly Haven prototype to an OmniPBR copy of the same diffuse map, with the alpha map packed into an 8-bit RGBA file
  (`assets/ph_models/<id>/textures/omnipbr/`, written on first use). `PH_MATERIAL=native` restores the shipped materials.
  `MEADOW_DRY` (0.6, was 0.85) sets how much of the dryness map becomes dry-tint clumps.
- **Sky**: every sky HDRI carries its own sun (67-88 % of its light) at a random dome rotation, on top of the scene's sun, so scenes had two
  suns and a sky darker than the sunlit ground. Run once per machine (downloads the 9 HDRIs, about 230 MB, writes about 300 MB):

      python3 tools/fetch_skies.py          # -> assets/skies/<Category>/<name>_nosun.hdr + skies.json

  With those files present the dome uses them (sun removed, scaled to a sky irradiance of 1 per unit dome intensity). `SKY_LOCAL=0`: the
  original S3 HDRIs.
  The dusk list used `kloppenheim_02`, which is a night HDRI (stars, street lights); it is replaced by `mealie_road` (golden hour, 7 deg sun).
  The list keeps its length, so the per-sequence random draws do not change.
- **Exposure**: `EXPOSURE=metered` (default) sets the film ISO from the ground irradiance of the sequence (sun intensity x sin elevation +
  dome intensity x sky irradiance per unit): ISO x (`E_REF` / irradiance) ^ `METER_GAMMA` (1750 = ISO 100 in the field; 0.75 keeps dusk
  and overcast a little darker than noon). Field ISO 50-1600; forest sequences `FOREST_ISO` (800) x the same factor, never below 800,
  up to 12800, so dusk in the trees is no longer black. `EXPOSURE=fixed`: the old fixed ISO.
- **Forest fill under path tracing**: the real-time renderer's ambient fill and indirect-diffuse switches do nothing in path tracing, so
  in-trees sequences there had no fill at all. Forest sequences get `FOREST_FILL` (0.05) x ground irradiance from two shadowless distant
  lights (60 % straight down, 40 % along cam0's view axis); `FOREST_FILL=0` turns it off.

`meta.json` `lighting` records `sky_sun_removed`, `sky_irradiance_per_unit` and `exposure` (`mode`, `film_iso`, `ground_irradiance`,
`fill_fraction`, `fill_intensity`). **(check)** on a new Isaac release: a 1-frame in-trees render (`canopy_medium_00`) should show trunks,
leaves and drones; if the fill lights still cast shadows (light hits only the canopy top), raise `FOREST_ISO` instead.
