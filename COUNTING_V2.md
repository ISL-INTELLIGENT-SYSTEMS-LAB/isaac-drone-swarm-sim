# Counting v2

Counting v2 is a sequence dataset for training a drone detector that also has to reject birds, helicopters, and desert ground clutter.

## Scene and assets

- Isaac Machinima Squad Desert stage
- Ground cover scattered on the terrain (rocks, dry shrubs, dead trunks, dry-tinted grass, saplings) plus a sparse distant tree line; density is randomized from bare to cluttered, with a clear patch (~5 m) around the camera tripod
- Optional desert plants (quiver trees, dry shrubs, a boulder) and desert / open-horizon sky HDRIs from Poly Haven, licence CC0 1.0, fetched by `data_collection_v2/tools/fetch_desert_models.py` (sources listed in `data_collection_v2/tools/DESERT_SOURCES.md`)

## Drones

- Model mix `isaac`: cf2x, quad, and ARL (no ghost)
- Size uses `common.mesh_bounds`, which measures real geometry instead of stale USD bounding extents, so all three models render at their intended 0.3–1.0 m wingspan

## Camera

- One static ground-tripod camera per sequence, about 1.3 m high, looking up and out so ground cover and the horizon are in frame
- 1280×720; no moving or multi-camera views

## Distance bands

Sequences cycle evenly through three slant-range bands from the camera:

- close: about 10–40 m
- mid: 40–150 m
- far: 150–500+ m

## Distractors and labels

- Birds (small songbirds, crow, hawk, including flocks) and helicopters
- Birds stay at least 15 m from any drone
- Classes: drone, bird, helicopter (persistent IDs: drones 1..N, birds 1001+, helicopters 3001+)
- Any object whose tight box is under 4 px on the longest side is tagged `ignore` (GT v2 rule)

## Sequences

The generator writes frame-ordered sequences at 10 fps. A sequence is finished when `seqs/<seq>/meta.json` exists, so a run can be resumed with the same command.

## Launch

From the repository root. Isaac Sim Python and the desert height map come from `DRONE_SCENE_ROOT` (default: `../drone-scene-sim` next to this repo). Output is written under `<DRONE_SCENE_ROOT>\datasets\...`, never over existing counting v1 data.

```powershell
# optional: fetch the Poly Haven desert models and sky HDRIs (CC0)
python data_collection_v2/tools/fetch_desert_models.py

# preview stills (one close, mid, and far frame, with GT overlays) before a full run
.\data_collection_v1\ds_tools\run_counting_v2.ps1 -Preview -Seqs 3 -Frames 1 -Out datasets\counting_v2_preview

# full run (resumable; re-run the same command to continue)
.\data_collection_v1\ds_tools\run_counting_v2.ps1 -Seqs 300 -Frames 30 -Out datasets\counting_v2
```

## Dataset from the finished run

Written to `<DRONE_SCENE_ROOT>\datasets\counting_v2`:

- 300 sequences × 30 frames (10 fps)
- Distance bands: 100 close, 100 mid, 100 far
- Drones: 9,297 placed, 7,462 visible, 4,934 ≥4 px
- Birds: 3,498 placed, 2,384 visible
- Helicopters present in 119 sequences
