# fma_dataset_v2

Synthetic drone sequences from Isaac Sim 6.2 + Replicator in a forest-field scene (a dense forest edge opening onto a large open grass field, mostly sky views), with
distractors (birds, small planes, helicopters) and weather variation. Same ground-truth channels and conventions as fma_dataset_v1,
plus distractor labels kept apart from the drone labels.

## Clone and run on a Linux cluster

For a teammate starting from a fresh terminal on the Vector (Linux cluster). Isaac Sim 6.2 is already on the cluster; nothing here
installs it. Every path is relative to the repository root, or is found by a command below.

### 1. Clone and check out the branch

```bash
git clone https://github.com/ISL-INTELLIGENT-SYSTEMS-LAB/isaac-drone-swarm-sim.git
cd isaac-drone-swarm-sim
git checkout data-collection-v2
cd data_collection_v2
```

Already cloned? Update instead: `git fetch origin && git checkout data-collection-v2 && git pull`.

### 2. Find Isaac Sim on the Vector

There are two ways to run it: a standalone Isaac Sim install on the machine (its `python.sh`), or NVIDIA's Isaac Sim container
`nvcr.io/nvidia/isaac-sim:6.2.0` through `./tools/run_docker.sh`. The repository does not record a module name or a Spack package
for the Vector, so the commands below look for one instead of assuming it.

```bash
nvidia-smi                                                                      # a GPU is visible and the driver is loaded

type module >/dev/null 2>&1 && module avail 2>&1 | grep -i -E 'isaac|omniverse'   # environment modules, if this shell has them
command -v spack >/dev/null 2>&1 && spack find -p 2>/dev/null | grep -i isaac     # Spack, if it is installed

for d in /opt /usr/local /shared /apps /software; do                             # standalone install: python.sh in a shared folder
  [ -d "$d" ] && find "$d" -maxdepth 5 -type f -name python.sh 2>/dev/null
done

docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -i isaac    # Isaac Sim container already on the machine
```

- **Standalone install found:** load the module first if one was listed (`module load <name>`), then in this same terminal:
  ```bash
  export PY=<the python.sh you found>
  ```
  `PY` lasts only for this terminal. If you open a new one, export it again before `fetch_assets.sh` or any `"$PY"` command.
- **Only the container is available:** skip `PY`. In every command below, replace `./tools/run_preset.sh` with `./tools/run_docker.sh`.
  If the image is not listed yet: `docker pull nvcr.io/nvidia/isaac-sim:6.2.0` (see VECTOR.md, "Docker instead of the local install").
- **Nothing found:** ask the lab which shared Isaac Sim 6.2 install or container the Vector uses. Do not install Isaac Sim yourself.

### 3. Check that the Isaac Sim Python works

```bash
"$PY" -c "import isaacsim; print('isaacsim import ok')"
"$PY" -m pip install --user opencv-python-headless imageio-ffmpeg    # OpenCV for the asset and validation scripts, ffmpeg for the mp4 videos
```

`PY` has to be set in this same terminal (`export PY=...` from step 2). If it is unset, later commands use plain `python`, which is
not the Isaac Sim one.

The pip line adds two helper packages to the Isaac Sim Python; it does not install Isaac Sim. If the import fails, that `python.sh`
is not the Isaac Sim one: go back to step 2. A successful `isaacsim` import does not mean `pxr` is already available: some Isaac Sim
Pythons only load `pxr` after Isaac Sim itself starts (the fetch script in step 4 handles that). The container route needs no check
here; `run_docker.sh` installs the two helpers itself.

### 4. Fetch the scene assets

Trees, grass, plant models and ground scans are downloaded, not stored in git (about 1.2 GB). The script keeps files already there.
From `data_collection_v2/`, with `PY` still set in this terminal:

```bash
./tools/fetch_assets.sh
mkdir -p logs out
```

If `pxr` is not importable yet, the script starts a headless Isaac Sim and runs the USD downloads in that same process. Kit startup
text is normal (`viewPickingId` / `VtArray` warnings included). `running fetch_vegetation.py` can sit for a while (about 1.2 GB).
The vegetation step worked if you see a line like `N files, 0 failed`.

If fetch still fails with `No module named 'pxr'` (for example an older copy of the script), run the downloads after starting
Isaac Sim yourself:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
"$PY" - <<'PY'
import os, sys, runpy
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
here = os.path.abspath("tools")
try:
    def run(script, args=()):
        path = os.path.join(here, script)
        old = sys.argv
        sys.argv = [path, *args]
        print("running", script, flush=True)
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        finally:
            sys.argv = old
    run("fetch_vegetation.py")
    run("fetch_polyhaven_models.py")
    run("fetch_ground_textures.py", ["4k"])
finally:
    app.close()
PY
mkdir -p assets/polyhaven
for id in aerial_grass_rock grass_ground leafy_grass park_dirt; do
  dst="assets/polyhaven/${id}_2k.jpg"
  [ -f "$dst" ] || curl -sf -o "$dst" "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/$id/${id}_diff_2k.jpg"
done
"$PY" tools/make_park.py assets/polyhaven assets/park 8192
mkdir -p logs out
```

Container route: run the same fetch once with the container's Python, from `data_collection_v2/` (a GPU is needed if the
container also loads `pxr` only after Isaac Sim starts):
```bash
docker run --rm --gpus all -v "$PWD/..":/work -w /work/data_collection_v2 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e OMNI_KIT_ACCEPT_EULA=YES --entrypoint bash nvcr.io/nvidia/isaac-sim:6.2.0 \
  -c '/isaac-sim/python.sh -m pip install -q opencv-python-headless; PY=/isaac-sim/python.sh ./tools/fetch_assets.sh'
```

### 5. Smoke test: `test_video` with one camera

The older sequences use a 4-camera rig. `NCAM=1` renders only cam0, one still ground-level camera.

```bash
NCAM=1 ./tools/run_preset.sh test_video          # standalone install
NCAM=1 ./tools/run_docker.sh test_video          # container route
```

This renders 4 short sequences (40 frames, 80 for horizon_split). Check:
- `logs/preset_test_video.log` ends without `render failed`.
- `out/test_video/<seq>/` holds the rendered frames and ground truth.
- `out/test_video/videos/<seq>_cam0.mp4` and `out/test_video/videos/<seq>_cam0_gt.mp4` are the videos (plain, and with ground truth drawn).

### 6. Other presets

```bash
NCAM=1 nohup ./tools/run_preset.sh small > logs/small.out 2>&1 &   # 11 sequences, train 7 / val 2 / test 2
NCAM=1 WEATHER=fog PATTERN=horizon_split ./tools/run_preset.sh run  # pick your own (PATTERN= CAMS= WEATHER= VIEW= DENSITY= SEQ_IDS=, ALL=1 for every match)
NCAM=1 nohup ./tools/run_preset.sh full > logs/full.out 2>&1 &     # all 72 older sequences
```

The single still camera batches already use one camera per sequence (`NCAM` is forced to 1):

```bash
./tools/run_preset.sh sc_list                                       # list the 36 sequences
SEQ_IDS=sc_orbit_00 ./tools/run_preset.sh sc                        # one sequence
nohup ./tools/run_preset.sh sc_test > logs/sc_test.out 2>&1 &       # sc_weather_00, sc_treeline_00, sc_orbit_00 at 100 frames
BATCH=treeline nohup ./tools/run_preset.sh sc > logs/sc_treeline.out 2>&1 &   # one batch (BATCH=weather|treeline|orbit)
```

`./tools/run_preset.sh list` lists the older 72 sequences with their weather, pattern and camera rig. Presets are resumable: run the
same command again and finished sequences are skipped. More options: [VECTOR.md](VECTOR.md).

### Where things are

- Sequence definitions: the single still camera batches are in `data_collection_v2/sequences/` (`sc_weather.json`, `sc_treeline.json`, `sc_orbit.json`). The older 72 sequences are defined in code in `data_collection_v2/tools/fma_catalog.py`.
- Rendered data: each preset writes to its own output folder under `data_collection_v2/`: `out/test_video/`, `out/small/`, `out/run/`, `out/sc/`, `out/sc_test/`, and `data/` for `full`. `OUT=<dir>` changes it.
- Videos: every preset ends by writing a `videos/` folder inside its output folder, with one pair per camera:
  - `<output>/videos/<seq>_cam<k>.mp4`: the rendered frames
  - `<output>/videos/<seq>_cam<k>_gt.mp4`: the same frames with the ground truth drawn (per-drone boxes, cluster polygons and ids, lineage events)

  For example `data_collection_v2/out/test_video/videos/horizon_medium_01_cam0.mp4`. `VIDEOS=0` skips this step.

## What is in a sequence

72 sequences: 54 of the three view families below (60 frames each) and 18 of the headline scenario `horizon_split` (150 frames each).
A static rig of 4 pinhole cameras (no lens distortion) watching the same drones at 10 fps, 1280 x 720.
Every camera is stationary for the whole sequence (no camera motion) and stands on the ground on a tripod, 1-2 m above the local ground
(`CAM_H_MIN` / `CAM_H_MAX`). There are no raised or aerial cameras.
Every camera folder is also a normal single-camera clip.

| camera | role |
|---|---|
| cam0 | reference |
| cam1 | same centre as cam0, rotated (pair 0-1 is rotation only: one homography is exact for every pixel) |
| cam2 | short baseline from cam0, looks at the drones (parallax) |
| cam3 | wide baseline around the drones (canopy views: another spot in the forest) |

Headline scenario `horizon_split` (seq_id `horizon_split_<density>_<k>`, sequences 54-71): a swarm (at least 6 drones) enters over the
horizon, 480-620 m away and 40-70 m up (about 4-8 deg elevation, above the far tree line of the field), flies at the cameras at 22-30 m/s
descending gently, then at the scripted frame (38-50 % of the clip, 1.5 s smooth ramp) splits by lateral position into two groups
(35-65 % / rest) that diverge sideways at 8-13 m/s (one climbing, one descending a little). Tripod cameras 40-160 m out in the field face
across it (away from the forest). Always with distractors (few or many). `meta.json` `events` holds the `horizon_split` event (split frame,
group a / b ids, speeds); cluster ground truth with lineage is in `cam*/clusters_gt.jsonl` and `cam*/cluster_lineage.json` (GT_FORMAT.md).

Three view families:
- Scene (`forest_field_v4`): mixed forest on the +x side modelled on North Carolina Piedmont forest edges (TREES.md, `tools/trees_nc.py`):
  5,224 real NVIDIA tree models of 13 species (Yellow_Pine for the southern pines, Red_Cedar, Black / Red / Shumard / Scarlet oak, Red and Sugar
  maple, American beech, Sycamore, White / Red ash, Fraxinus), pine-dominated and hardwood stands, irregular spacing with clumps, sparse
  patches and canopy gaps, per-tree height / crown width / lean and 4 leaf tints, summer foliage, a layered edge (cedars, young pines, small
  hardwoods in front of the canopy), 9 open-grown trees along the sides of the field; wavy edge line at x = 20-70 m) and a short wild meadow on the -x side (about 430 m deep, dense tree lines at its far end and sides). The meadow is dense,
  continuous 3D grass right up to the tree line: ankle to shin height (about 0.1-0.45 m, uneven tops), NVIDIA short-grass patches and
  Poly Haven grass clumps, green and dry blades following a dryness map, wind sway every frame. No
  shrubs or tall grass in the open field: only a thin undergrowth band at the tree line (privet just inside it, a few switchgrass clumps).
  The ground is a PBR material blending six CC0 Poly Haven scans (albedo, normal, roughness, height; tools/ground_mdl.py): meadow soil,
  dry thatch, weedy dirt, a worn trail scan for the dirt path, and leaf litter / needles on the forest floor, each sampled twice with a
  noise switch so the tiles do not repeat, blended by height maps so the transitions are soft and irregular.
  The field grass fades out 5-15 m into the forest; the forest floor has ferns, moss, litter clusters, dry branches, shrubs, saplings,
  logs, stumps and rocks. A dirt path crosses the field and continues ~260 m into the forest (trees cleared along it); along the path the
  grass thins and shortens over about 1.2 m onto weedy shoulders.
  Flat-horizon skies only (no mountains behind the forest). Grass and undergrowth are scene objects (not labelled; they occlude like trees).
- `edge_mode` (meta.json): up views `none`, `along` (swarm flies along the tree line, in front of it) or `out_of` (swarm comes out over the
  canopy into the field); horizon views also `through_trees`; canopy views `none` or `through_trees`.
  `through_trees`: drones start 8-15 m inside the forest at 1.2-4.7 m and fly out to the field at 3-5 m/s between the trunks, below the crowns
  (trunk keep-out 0.6 m + 3 % of the tree height, conifers 0.6 m + 15 %, altitude capped below broadleaf crowns; `events` reports the
  minimum keep-out margin and any drone-frames touching a tree). Canopy `through_trees` cameras stand in the trees and look out
  towards the field (level to 20 deg up); undergrowth keeps a clear cone between every camera and the drone volume.
- `up`: tripod cameras in the field looking up 15-60 deg at drones against the sky, often with the forest canopy at the bottom of the frame.
- `horizon`: tripod cameras in the field, 45-220 m from the forest edge, looking level to oblique (1-25 deg); forest edge and field in the frame.
- `canopy`: tripod cameras in forest clearings 10-36 m behind the edge (at least 2.5 m from any leaves or trunk), looking 5-30 deg up
  toward the tree line or out through gaps (drones in the sky above the crowns / in the gaps; cam0 keeps a little open sky,
  `SKY_OPEN_MIN` 0.12), or (`through_trees`) looking out towards the field at drones flying between the trunks.
  cam2 / cam3 stand elsewhere in the same or a neighbouring clearing. Headings vary (most toward the field, some into the forest).
- Occlusion: per drone and frame `centre_occluded`, `occluded_by` (drone id, distractor id or 0 = scene), `occluded_by_scene`,
  `under_canopy` (below the crown top of a tree it is under); per frame `n_in_image`, `n_occluded_by_scene`; summary in meta.json `occlusion`.
- Alignment / homography cases (no down views any more): pair cam0-cam1 shares one position, so `H_infinity` is exact for every pixel;
  for the other pairs use the depth-based dense correspondences (`fma_geom.correspondences`). `H_ground_plane` is still written but at
  ground-level viewpoints it only covers the few grazing ground pixels (use the plane mask).

Drone counts: `sparse` 1-10 (one crossing pair), `medium` 11-50 and `dense` 51-150 (groups, often a scripted split or merge). To render a sequence with a set count, for example a few hundred drones, set `N_DRONES=<count>` (1-999; drone instance ids are 1-999, distractors use 1001+).
Field cameras are placed so that no tree blocks the line of sight from a camera to the drone volume; forest cameras keep clear of trunks
and foliage (`FOLIAGE_CLEAR_M`, 2.5 m) and record `foliage_clear_m` per camera and `camera_placement` in meta.json.

### Distractors

| class | class_id | ids | model | motion |
|---|---|---|---|---|
| drone | 1 | 1..N | Isaac Sim drone assets | scripted paths, groups, splits / merges |
| bird | 2 | 1001+ | textured bird meshes with real wing-beat poses (birds/, see birds/NOTICE.md): small birds (meadow pipit, nightingale, ring ouzel; 0.22-0.42 m span, 11-15 Hz), crow (0.85-1.0 m span, 0.45-0.5 m long, 3-4.5 Hz), hawk (procedural, 1.1-1.3 m span, soars) | three behaviours: small flocks crossing the field (5-50 m above the ground, 8-15 m/s), birds flying along the tree tops 1.5-8 m over the crowns, an occasional hawk circling slowly at 40-150 m (6-10 m/s). Small birds flap in bursts (bounding flight), crows flap steadily, hawks mostly glide. Every bird stays at least 15 m (3D) from every drone in every frame and above the tree crowns |
| plane | 3 | 2001+ | procedural small civil high-wing plane (about 11 m span) with spinning propeller | 300-1,500 m above the ground, 50-75 m/s, straight or a gentle bank (at most 3 deg/s); placed in camera 0's view at up to 8 km slant range (typically 2-20 px) |
| helicopter | 4 | 3001+ | procedural light civil helicopter (about 10.6 m rotor) with spinning main and tail rotor | 150-300 m above the ground, 30-60 m/s (15 %: slow / hovering 0-5 m/s), straight or a gentle turn; up to 2.5 km slant range (typically 5-50 px) |

Each sequence has a distractor level: `none`, `few` or `many`.
Distractors never appear in the drone labels:
- `masks/` holds drone ids only (distractor pixels are 0 there), `masks_all/` holds drones and distractors.
- `gt/gt.txt` and `clusters.jsonl` are drones only; distractors are in `gt/gt_distractors.txt` (class column = class_id) and in the
  `distractors` lists of frames.jsonl / poses.jsonl / meta.json (planes and helicopters also carry `altitude_agl_m`, `slant_range_m`,
  `speed_mps` in meta.json). Cluster ground truth (clusters_gt.jsonl, cluster_lineage.json) is built from drones only.

### Weather and lighting

Every sequence has a sky category and an overlay, logged in `meta.json` -> `lighting` and `weather`:
- sky: `clear`, `cloudy`, `overcast` (weak sun, strong dome), `dusk` (sun 2-10 deg, warm). Sun azimuth and elevation are random within the category.
- overlay: `none`, `haze` (visibility 0.7-2.5 km), `fog` (140-420 m), `rain_light`, `rain_heavy` (streaks plus reduced visibility).

Fog / haze and rain are added to the rendered image after rendering: fog uses the rendered depth
(`I = I0 * t + A * (1 - t)`, `t = exp(-3.912 * range / visibility)`, sky pixels use a fixed transmission); rain adds new streaks every frame.
`rgb/` has the overlay, `rgb_clean/` is the same render without it. Depth, masks and all labels are the same for both.

Forest sequences (every camera inside the forest) use a forest exposure: film ISO 800 instead of 100, an unshadowed ambient sky fill
(0.5) and indirect diffuse GI. Without it the realtime renderer leaves the forest floor nearly black. Logged in `lighting.exposure`.

## Folder layout

```
data/<seq_id>/                     seq_id = <view>_<density>_<k>, e.g. horizon_dense_03, or horizon_split_<density>_<k>
  meta.json                        cameras, drones, distractors, id scheme, events, lighting, weather, split
  poses.jsonl                      per frame: 3D pose of every drone and every distractor
  pairs.json                       per ordered camera pair: H_ground_plane, H_infinity, relation, measured overlap
  cam<i>/rgb/000001.jpg            RGB with the weather overlay
  cam<i>/rgb_clean/000001.jpg      RGB without the overlay
  cam<i>/depth/000001.npz          key "depth": float32 distance_to_image_plane in metres (inf = sky)
  cam<i>/masks/000001.png          uint16, drone id (0 = anything else)
  cam<i>/masks_all/000001.png      uint16, drone ids 1..N and distractor ids (1001+ bird, 2001+ plane, 3001+ helicopter)
  cam<i>/frames.jsonl              per frame: camera_params, K, R, t; per drone centre_px, depth_m, in_image, span_px, mask_px,
                                   bbox_tight, centre_occluded / occluded_by (drone id, distractor id, or 0 = tree / scene);
                                   per distractor the same box fields plus class
  cam<i>/gt/gt.txt                 MOT format, drones only: frame,id,x,y,w,h,1,1,1 (visibility column is not measured)
  cam<i>/gt/gt_distractors.txt     MOT format, distractors: frame,id,x,y,w,h,1,class_id,1
  cam<i>/clusters.jsonl            per frame: raw clusters of projected drone centres (DBSCAN, 40 px at 1080p, >= 3 drones; not tracked, v2 format)
  cam<i>/clusters_gt.jsonl         per frame: tracked clusters: cluster_id, polygon_px, centroid_px, area_px, bbox_px, member_ids, count (GT_FORMAT.md)
  cam<i>/cluster_lineage.json      cluster lives and events birth / split / merge / regroup / death with frames; check against the scripted events
  cam<i>/gt/gt_clusters.txt        MOT format, clusters: frame,cluster_id,x,y,w,h,1,1,1 (box of the cluster polygon)
  cam<i>/seqinfo.ini               MOT-style sequence info
splits.json, summary.json          train / val / test by sequence (never by frame); one summary row per sequence
assets/                            park layout and ground texture, tree assets, asset list (assets/ASSETS.md)
tools/                             generator and helpers
checks/                            validation.json and preview images
```

Ids are the same in every camera and frame of a sequence.

## Single still camera batches (sequences/sc_*.json)

36 extra sequences in three batches, each with **one still ground-level tripod camera** (1-2 m, `cam0` only): the viewpoint changes
from sequence to sequence, never inside one. The scene is unchanged (dense forest opening onto the open field, dirt path, short wild
meadow grass). The 72 sequences above keep their ids, seeds and 4-camera rigs. Definitions: `sequences/sc_weather.json`,
`sequences/sc_treeline.json`, `sequences/sc_orbit.json` (seed = SEED + `seed_offset`); listing: `./tools/run_preset.sh sc_list`.

- **weather** (60 frames): every sky (clear, cloudy, overcast, dusk) and overlay (none, haze, fog, rain_light, rain_heavy) spread over
  the groups / along / out_of patterns and all six viewpoints.
- **treeline** (150 frames): drones over the forest canopy at the tree line. `cross`: along the tree line 15-60 m behind the edge;
  `emerge`: from 60-110 m inside the forest out over the tree line and down to 15-25 m over the field. Altitude follows the crowns
  (tree top + 2 m + 0.5-5 m), so the crowns between the tripod and the drones hide them part of the time; hidden drones stay in the
  ground truth (`centre_occluded`, `occluded_by: 0`, `occluded_by_scene` in `frames.jsonl`; `meta.json` `occlusion`).
- **orbit** (240 frames): drones approach the camera from 70-120 m out, join a 16-32 m circle around the tripod at 9-20 m above the
  ground and circle it (about one full turn, 6-16 m/s). The circle is in the open field clear of every crown; drones stay 10 m or more
  from the lens. The camera does not move, so the drones leave and re-enter the frame.

Viewpoints (`cam_view`): `field_edge` (open field 40-160 m out, facing the tree line, pitch 2-10 deg), `path` (beside the dirt path,
looking along it toward the forest, pitch 2-10 deg), `edge_out` (4-12 m in front of the tree line, looking out over the field, pitch
3-14 deg), `clearing` (forest clearing, looking toward the tree line / up through gaps), `sky_up` (open field, looking up 35-65 deg;
orbit 28-45 deg), `oblique` (open field, heading 35-70 deg off the forest normal, pitch 3-14 deg).

| sequence | batch | pattern | camera viewpoint (one still tripod) | sky | overlay | density (drones*) | frames | split |
|---|---|---|---|---|---|---|---|---|
| sc_weather_00 | weather | groups | field_edge: field, facing the tree line | clear | none | medium (45) | 60 | train |
| sc_weather_01 | weather | along | oblique: field, oblique across field and tree line | clear | haze | medium (33) | 60 | train |
| sc_weather_02 | weather | out_of | path: beside the dirt path, looking along it | cloudy | none | medium (44) | 60 | train |
| sc_weather_03 | weather | groups | edge_out: forest edge, looking out over the field | cloudy | fog | sparse (8) | 60 | train |
| sc_weather_04 | weather | along | field_edge: field, facing the tree line | overcast | rain_light | dense (84) | 60 | train |
| sc_weather_05 | weather | groups | sky_up: field, looking up | overcast | rain_heavy | medium (15) | 60 | train |
| sc_weather_06 | weather | groups | clearing: in the trees (clearing), looking up / out | dusk | none | medium (50) | 60 | train |
| sc_weather_07 | weather | along | path: beside the dirt path, looking along it | dusk | haze | sparse (5) | 60 | train |
| sc_weather_08 | weather | groups | oblique: field, oblique across field and tree line | cloudy | rain_light | dense (135) | 60 | val |
| sc_weather_09 | weather | groups | clearing: in the trees (clearing), looking up / out | overcast | fog | sparse (3) | 60 | val |
| sc_weather_10 | weather | groups | sky_up: field, looking up | clear | fog | sparse (9) | 60 | test |
| sc_weather_11 | weather | out_of | field_edge: field, facing the tree line | dusk | fog | medium (24) | 60 | test |
| sc_treeline_00 | treeline | treeline/cross | field_edge: field, facing the tree line | clear | none | medium (26) | 150 | train |
| sc_treeline_01 | treeline | treeline/emerge | path: beside the dirt path, looking along it | cloudy | none | medium (20) | 150 | train |
| sc_treeline_02 | treeline | treeline/cross | oblique: field, oblique across field and tree line | overcast | haze | sparse (5) | 150 | train |
| sc_treeline_03 | treeline | treeline/cross | clearing: in the trees (clearing), looking up / out | clear | none | sparse (7) | 150 | train |
| sc_treeline_04 | treeline | treeline/emerge | field_edge: field, facing the tree line | dusk | none | medium (29) | 150 | train |
| sc_treeline_05 | treeline | treeline/cross | path: beside the dirt path, looking along it | overcast | rain_light | dense (88) | 150 | train |
| sc_treeline_06 | treeline | treeline/emerge | oblique: field, oblique across field and tree line | cloudy | fog | medium (17) | 150 | train |
| sc_treeline_07 | treeline | treeline/cross | field_edge: field, facing the tree line | overcast | rain_heavy | sparse (6) | 150 | train |
| sc_treeline_08 | treeline | treeline/cross | clearing: in the trees (clearing), looking up / out | cloudy | haze | medium (16) | 150 | val |
| sc_treeline_09 | treeline | treeline/emerge | field_edge: field, facing the tree line | clear | haze | dense (81) | 150 | val |
| sc_treeline_10 | treeline | treeline/cross | oblique: field, oblique across field and tree line | dusk | fog | medium (32) | 150 | test |
| sc_treeline_11 | treeline | treeline/emerge | path: beside the dirt path, looking along it | overcast | rain_light | sparse (5) | 150 | test |
| sc_orbit_00 | orbit | orbit | field_edge: field, facing the tree line | clear | none | medium (12) | 240 | train |
| sc_orbit_01 | orbit | orbit | path: beside the dirt path, looking along it | cloudy | none | sparse (10) | 240 | train |
| sc_orbit_02 | orbit | orbit | oblique: field, oblique across field and tree line | overcast | haze | medium (28) | 240 | train |
| sc_orbit_03 | orbit | orbit | sky_up: field, looking up | clear | none | medium (29) | 240 | train |
| sc_orbit_04 | orbit | orbit | field_edge: field, facing the tree line | dusk | none | sparse (10) | 240 | train |
| sc_orbit_05 | orbit | orbit | path: beside the dirt path, looking along it | overcast | rain_light | medium (15) | 240 | train |
| sc_orbit_06 | orbit | orbit | oblique: field, oblique across field and tree line | cloudy | fog | dense (63) | 240 | train |
| sc_orbit_07 | orbit | orbit | sky_up: field, looking up | overcast | rain_heavy | sparse (2) | 240 | train |
| sc_orbit_08 | orbit | orbit | field_edge: field, facing the tree line | cloudy | haze | medium (44) | 240 | val |
| sc_orbit_09 | orbit | orbit | path: beside the dirt path, looking along it | dusk | haze | dense (100) | 240 | val |
| sc_orbit_10 | orbit | orbit | oblique: field, oblique across field and tree line | clear | fog | medium (12) | 240 | test |
| sc_orbit_11 | orbit | orbit | sky_up: field, looking up | dusk | none | medium (34) | 240 | test |

\* drone count drawn from the density range at the default `SEED` (20261201); `N_DRONES=` overrides it.

Run (from `data_collection_v2/`, see VECTOR.md): `SEQ_IDS=sc_orbit_00 ./tools/run_preset.sh sc` (one sequence),
`./tools/run_preset.sh sc_test` (sc_weather_00, sc_treeline_00, sc_orbit_00 at 100 frames), `BATCH=treeline ./tools/run_preset.sh sc`
(a whole batch), `./tools/run_preset.sh sc` (all 36). The generator forces `NCAM=1` for these and refuses to mix them with the
4-camera sequences in one run. Output per sequence: `cam0/` only (same files and GT as any camera: rgb, rgb_clean, depth, masks,
masks_all, frames.jsonl, gt/gt.txt, gt/gt_distractors.txt, clusters_gt.jsonl, cluster_lineage.json, gt/gt_clusters.txt), `poses.jsonl`,
`meta.json` (`n_cameras: 1`, `cam_view`, `batch`, `single_cam: true`), `pairs.json` with no pairs. Videos: `<OUT>/videos/<seq>_cam0.mp4`
and `<seq>_cam0_gt.mp4`. Offline design check (no Isaac Sim): `python tools/check_sc.py` (camera placement, crown clearance, spacing,
time in view, orbit distance to the lens, treeline line-of-sight estimate).

## Interim cluster ID rule (split)

On a split (one parent cluster becoming *k* child pieces), the larger child by drone / member count inherits the parent's `cluster_id`. The other piece or pieces get new ids from the camera's monotonic counter (ids are never reused). If two or more children are tied for the largest count, the parent id goes to the tied piece whose centroid is closest to the parent's centroid in the previous frame; if still tied, the lowest child index in that frame is used. The parent's life record continues (no `end_frame` at the split); the split event records `kept_id`. A merge or regroup still ends the parent ids and issues a new id for each child.

Both the cluster GT (`cam*/clusters_gt.jsonl`, `cluster_lineage.json`, `gt/gt_clusters.txt`) and the individual-drone GT (`cam*/gt/gt.txt`, `frames.jsonl` boxes, masks) are always exported for every frame, regardless of cluster size. `SWITCH_COUNT` (20) in `tools/cluster_gt.py` is reserved for the training/detection pipeline and is not used by the GT export.

Interim rule, to be confirmed with Dr. B at Monday's meeting.

## Conventions

Same as v1:
- World: Z up, metres. Pixels: OpenCV style, (0, 0) is the centre of the top-left pixel.
- Replicator matrices are row-vector: `clip = [X Y Z 1] @ V @ P`.
- `K`, `R`, `t` are OpenCV: `x_cam = R @ X + t`, `[u v 1] ~ K @ x_cam`. Depth = `x_cam[2]`.
- Homographies map reference pixels to moving pixels, `p_mov ~ H @ p_ref`, `H[2][2] = 1`.
  `H_ground_plane` is exact on lawn pixels (z = 0); `H_infinity = K2 R2 R1^T K1^-1` is exact on sky pixels and, for cam0-cam1, on every pixel.
- `fma_geom.plane_mask(depth, cam)` gives the pixels that are on the lawn plane; `fma_geom.correspondences` gives dense
  correspondences for any pair from depth and poses (works with trees and parallax).

## Tools

| file | use |
|---|---|
| `tools/gen_fma_v2.py` | renders sequences (Isaac Sim python; reuses `common.py` from the drone kit, read only) |
| `tools/distractors.py` | builds the bird / plane / helicopter models and plans their motion |
| `tools/bake_birds.py` | downloads the bird models and bakes their wing-beat poses into birds/*.npz (already in git; only to re-bake) |
| `tools/weather.py` | fog / haze / rain overlays |
| `tools/make_park.py` | makes the forest-field layout (forest edge, dirt path, edge shrubs; trees from `trees_nc.py`), the ground masks, the fallback ground texture and the meadow maps |
| `tools/trees_nc.py` | tree layout (NC Piedmont-style species mix, stands, clearings, field trees, per-tree variation); `python tools/trees_nc.py assets/park/park_layout.json` rewrites only the trees (TREES.md) |
| `tools/ground_mdl.py` | the PBR ground material (MDL): six scanned layers, anti-repetition, height blending |
| `tools/fetch_ground_textures.py` | downloads the CC0 ground scans (2k default, 4k option) |
| `tools/grass.py` | meadow grass and wildflowers (wind sway), forest-floor undergrowth, edge shrubs, clearance cone |
| `tools/fetch_vegetation.py`, `tools/fetch_polyhaven_models.py` | download the NVIDIA vegetation and Poly Haven plant models (follow every USD / MDL dependency) |
| `tools/preview_v3.py` | scene previews from the dataset tripod cameras (run inside gen_fma_v2.py, `SHOW_SCRIPT=preview_v3.py`) |
| `tools/run_all.sh`, `tools/run_docker.sh`, `VECTOR.md` | Linux / Docker run on the lab GPU machine (headless) |
| `tools/showcase.py`, `tools/showcase_stills.py` | clean stills of the scene, each drone model, each distractor and the weather settings |
| `tools/run_all.ps1` | runs the generator in chunks; resumable |
| `tools/make_index.py` | writes splits.json and summary.json |
| `tools/postprocess.py` | writes pairs.json, clusters.jsonl and (via cluster_gt.py) the tracked cluster GT for a sequence (run automatically) |
| `tools/cluster_gt.py` | tracked cluster ground truth: polygons, ids, lineage, check against the scripted split / merge (GT_FORMAT.md) |
| `tools/preview_clusters.py`, `tools/make_video.py` | GT overlay images (boxes, cluster polygons, ids) and mp4 videos (plain and with GT) |
| `tools/run_preset.sh` | one-command presets: `list`, `test_video` (varied weather / patterns / field+trees cameras), `small`, `full`, `run` (VECTOR.md) |
| `tools/fma_catalog.py` | lists weather, swarm patterns, camera rigs and the 72 sequences (no Isaac needed) |
| `tools/fma_geom.py` | camera maths: K/R/t, homographies, dense correspondences, plane mask, DBSCAN |
| `tools/validate.py` | checks a data folder (including that distractors never reach drone labels) and writes previews |
| `tools/previews_v2.py` | park views, distractor overlay and weather grid previews |

## Quality profiles

`QUALITY=max` is the default and is meant for the Vector machines (Linux, large GPUs): RTX path tracing (sun + sky light with multi-bounce
GI and soft shadows; 16 samples per subframe x 8 subframes = 128 spp per frame, 6 bounces, denoiser), 4k PBR ground scans, meadow grass in
denser bands out to 450 m (up to 1.5 M clumps), every tree (5,224, 13 species x 4 leaf tints, real NVIDIA models, no stand-ins), no culling.
`QUALITY=preview` lowers settings only so a 12 GB GPU can render check images: RTX real-time renderer (RayTracedLighting), 4 subframes
(16 for stills), 2k ground scans, lighter grass bands to 260 m (up to 450 k clumps). Every setting can be overridden on its own
(`RENDERER`, `RT`, `PT_SPP`, `PT_BOUNCES`, `PT_DENOISE`, `GROUND_RES`, `GRASS_PROFILE`, `GRASS_MAX`). meta.json `render` records what was used.

## Running

See [Clone and run on a Linux cluster](#clone-and-run-on-a-linux-cluster) at the top, and [VECTOR.md](VECTOR.md) for all options.

## Assets and licences

See `assets/ASSETS.md` for the full list with links.

| asset | source | licence |
|---|---|---|
| Drone models (cf2x, Isaac Quadcopter, ARL-Robot-1) | NVIDIA Isaac Sim 6.2 content server | NVIDIA Isaac Sim asset terms |
| Trees: Yellow_Pine, Red_Cedar, Black_Oak, Red_Oak, Shumard_Oak, Scarlet_Oak, Red_Maple, Sugar_Maple, American_Beech, Sycamore, White_Ash, Red_Ash, Fraxinus (+ Douglas_Fir, Eastern_Hemlock for older layouts) (assets/trees) | NVIDIA Omniverse content server, Assets/Vegetation/Trees | NVIDIA Omniverse / Isaac Sim asset terms; check them before redistributing the files |
| Grass, shrubs, fern, leaf litter, rocks: Grass_Short_A/B/C, Fountain_Grass_Short, Prairie_Dropseed, Switchgrass, Lupin, Privet, Rhododendron, Japanese_Painted_Fern, fallcluster1, oakfall1, maplefall1, rock_small_01/04/07 (assets/grass) | NVIDIA Omniverse content server, Assets/Vegetation/{Shrub,Plant_Tropical,Debris,Rocks} | NVIDIA Omniverse / Isaac Sim asset terms |
| Meadow and forest-floor models: grass_medium_01/02, dandelion_01, shrub_sorrel_01, weed_plant_02, nettle_plant, fern_02, moss_01, dead_tree_trunk, tree_stump_01, dry_branches_medium_01, shrub_02, shrub_03, fir_sapling, pine_sapling_small (assets/ph_models; dandelion_01, shrub_sorrel_01 and weed_plant_02 are downloaded but not placed: their leaves render black) | Poly Haven (polyhaven.com/models) | CC0 |
| PBR ground scans: sparse_grass, withered_grass, brown_mud_leaves_01, forest_ground_04, forest_leaves_02, forest_leaves_04 (assets/ground) | Poly Haven (polyhaven.com/textures) | CC0 |
| Ground texture photos (fallback texture only): aerial_grass_rock, grass_ground, leafy_grass, park_dirt | Poly Haven | CC0 |
| Sky HDRIs (Poly Haven files hosted on the NVIDIA content server) | Poly Haven | CC0 |
| Small birds: meadow pipit, nightingale, ring ouzel (birds/small_*) | GeoBirdModel v2.0.0 (github.com/GeoPressure/GeoBirdModel), baked by tools/bake_birds.py | CC BY 4.0, attribution in birds/NOTICE.md |
| Crow (birds/crow*) | tevy.dev hooded-crow v1 (geometry and wing-beat animation; plain black material) | CC0 1.0 |
| Hawk, planes, helicopters | procedural, made by `tools/bake_birds.py` / `tools/distractors.py` | made for this dataset, no restrictions |

No CC BY-NC / ND assets are used. Sketchfab, Quaternius and Kenney models were not used (they need an account or a manual download).
If you publish the dataset or the repository, keep birds/NOTICE.md with it (CC BY 4.0 attribution for the small-bird models).

## Limits

- The path-tracing profile (QUALITY=max) has not been rendered on the 12 GB PC (every preview so far used QUALITY=preview); check one
  frame on the Vector first (VECTOR.md step 2).
- Cluster splits are detected when the groups are a 10 m gap (or 40 px at 1080p) apart, so the split in clusters_gt comes 1-2.5 s after
  the scripted start of the divergence (both frames are in cluster_lineage.json `scripted_check`).
- Static rigs: the cameras do not move within a sequence. No motion blur, no sensor noise. RGB is JPEG quality 95.
- Planes and helicopters are simple primitive shapes; at their distances they are a few to a few dozen pixels. The hawk is procedural
  (no free animated hawk model was found); the crow has the right shape and wing beat but a plain black material (its textures are KTX2,
  not decoded). Birds do not perch (no folded-wing pose); tree-line birds fly over the crowns. At 10 fps a small bird's 11-15 Hz wing
  beat is sampled about once per beat, so the wing pose looks random from frame to frame (as a real 10 fps camera would see it).
- Fog, haze and rain are image overlays, not rendered volumes; rain streaks are not in depth or masks.
- Trees, grass and the HDRI horizon are not on the ground plane: use the plane mask before using H_ground_plane.
- Grass and undergrowth are placed per sequence only where a camera can see them (frusta, distance bands); a camera of another sequence at
  the same spot would see different clumps. Beyond 260 m the meadow is the PBR ground only (no 3D blades).
- The ground is a flat plane (z = 0); unevenness is only in the normal maps and the grass heights, not in the geometry.
- The full scene with instance segmentation needs more than 12 GB of GPU memory: on smaller GPUs use the split passes (`MASK_PASS`, see
  DATA_COLLECTION.md); masks are identical, the masks pass only drops trees outside every camera frustum.
- Forest lighting: the ambient fill is not shadowed, so shade under the canopy is flatter than in a real forest.
- Red_Oak ships autumn (red) foliage: `SUMMER_LEAVES=1` rebinds it to green oak leaf materials and textures. The NVIDIA library has no
  sweetgum, tulip poplar or true loblolly / longleaf pine; Yellow_Pine and the oaks / maples stand in (TREES.md). Sycamore (browner leaves)
  grows only inside the forest and White_Ash (yellow-turning leaves) is rare (about 1-2 % of the trees).
- through_trees drones keep clear of trunks except a few frames in the densest rigs (meta `events`: `drone_frames_touching_a_tree`).
- Drone and distractor motion is scripted, not flight physics. Clusters are per frame and not linked over time.


</cursor_untrusted_data_1337>