# Data collection v2: how to run

Generates fma_dataset_v2-style data (forest-field scene: dense forest edge opening onto an open grass field; drones, birds / planes / helicopters as distractors, weather overlays) with
Isaac Sim 6.2. Dataset format and conventions: `README.md`. Asset list and licences: `assets/ASSETS.md`.

## Needs

- Windows PC with Isaac Sim 6.2 in a Python environment (the run scripts default to `A:\ISL-Research\isaac-drone-swarm-sim\env\python.exe`; pass `-Python` to change it).
- The drone kit `data_collection_v1/ds_tools/common.py` from this repository (found automatically; or set `REPO_TOOLS`).
- About 150 MB of disk per 60-frame sequence (the 54 60-frame sequences are about 8 GB, the 18 150-frame horizon_split sequences about 7 GB more), plus about 650 MB of downloaded assets (trees, grass, plants).
- GPU memory: the scene (all real trees, grass) needs about 7.5 GB without segmentation; a single pass with instance segmentation needs
  more than 12 GB (fits a 24 GB GPU). On 12 GB use `run_all.ps1 -Passes split` (default).
- Quality: the default `QUALITY=max` (path tracing, 4k ground, dense grass to 450 m) is for the Vector machines. On a 12 GB PC set
  `$env:QUALITY='preview'` first (RTX real-time, 2k ground, lighter grass); see README "Quality profiles".
- Running on the lab Linux GPU machine: see `VECTOR.md` (`tools/run_all.sh`, `tools/run_docker.sh`).
- Keep a few GB free on the system drive: Isaac Sim caches downloaded sky images there.

## Steps

```powershell
cd data_collection_v2
.\tools\fetch_assets.ps1                              # trees, grass, plants, Poly Haven textures; builds assets\park\park_ground.jpg + meadow_maps.npz
.\tools\run_all.ps1 -Frames 8 -Out smoke -End 9      # short test: one sequence per view x density
python tools\validate.py smoke checks_smoke --previews horizon_medium_00
python tools\previews_v2.py smoke checks_smoke
.\tools\run_all.ps1                                   # all 72 sequences -> data\ (resumable: finished sequences are skipped)
python tools\make_index.py data                       # splits.json, summary.json (run_all does this at the end)
python tools\validate.py data checks --frames 0,30,-1
python tools\previews_v2.py data checks
python tools\showcase.py showcase                    # clean stills: scene, each drone model, each distractor, 8 weather settings (one Isaac process; GPU)
# scene previews from the dataset's own tripod cameras (field to edge, dirt path, canopy up, in the trees looking out, drones through the trees,
# grass sway clip, one PREVIEW ONLY overview):
$env:FMA_SHOWCASE="1"; $env:NCAM="1"; $env:SHOW_W="1280"; $env:SHOW_H="720"; $env:SHOW_SCRIPT="preview_v3.py"; $env:SHOW_OUT="showcase\forest_v3"; python tools\gen_fma_v2.py
python tools\pick_showcase.py data showcase_picked    # or: stills picked from rendered data (no GPU)
```

Useful settings (environment variables): `FRAMES` (60), `SEED` (20261201), `RT` (Replicator subframes, 4), `SEQ_START` / `SEQ_END`,
`LIGHT_SCALE` (1.0), `CAM_H_MIN` / `CAM_H_MAX` (tripod height above the ground, 1.0 / 2.0 m), `GRASS` (1), `GRASS_MAX` (450000),
`SUMMER_LEAVES` (1: tries green leaves on Red_Oak / Red_Maple; see README limits), `FOREST_ISO` / `FOREST_AMBIENT` / `FOREST_GI`
(800 / 0.5 / 1: forest-camera exposure), `GROUND_MAT` (`pbr` | `preview`: PBR scan blend or the old single texture), `GROUND_RES`
(`2k` | `4k`: ground scan resolution; 4k needs `fetch_assets -GroundRes 4k`), `MASK_PASS` (`same` | `rgb` | `masks`) and `TREE_CULL` (`none` | `frustum`).
`run_all.ps1` sets the first ones from its parameters (`-Passes single|split`).

Memory fallback (`-Passes split`): pass 1 (`MASK_PASS=rgb`) renders rgb, rgb_clean and depth with every tree and no segmentation into
`data/<seq>_rgbpass/`; pass 2 (`MASK_PASS=masks`) re-runs the same sequence (same seeds: same cameras, drones, distractors, grass) with
only the trees inside the camera frusta (exact for masks: a tree outside every frustum cannot cover a pixel), writes masks, masks_all,
frames.jsonl, gt, poses and meta, runs postprocess and renames the folder to `data/<seq>/`.

## What to check after a run

- `checks\validation.json`: `files_ok` true, `distractor_separation` all zeros (no distractor in any drone label),
  `mask_values_outside_1..N` 0, `bbox_vs_mask_mismatch` 0.
- `checks\*.png`: park views, distractor class overlay, weather grid, homography warp checks.

Cameras: every camera is stationary for the whole sequence and on a ground tripod (1-2 m), in the field or inside the forest.
View families are `up`, `horizon` (level to oblique) and `canopy` (up through the forest canopy). The earlier aerial `down` views were dropped;
alignment cases use the rotation-only pair cam0-cam1 (same position, exact homography) and the depth-based correspondences for the other pairs.
Overview images made by the showcase script from a high viewpoint are previews only, not dataset cameras.

Single still camera batches (`sequences/sc_*.json`, 36 sequences: sky / weather variants, drones over the tree line hidden by the crowns
part of the time, drones approaching and circling the camera): exactly one still tripod camera per sequence, a different viewpoint
in each (field facing the tree line, beside the dirt path, forest edge looking out, forest clearing, looking up, oblique). Render them with
`SEQ_IDS=sc_... ` (the generator forces `NCAM=1`; on Linux `./tools/run_preset.sh sc`); list them with `python tools\fma_catalog.py list --set sc`.

Note: the v3 forest-field scene has so far only been rendered as previews (`showcase/forest_v3`); run the short smoke test first.
