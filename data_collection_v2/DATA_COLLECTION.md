# Data collection v2: how to run

Generates fma_dataset_v2-style data (forest-field scene: dense forest edge opening onto an open grass field; drones, birds / planes / helicopters as distractors, weather overlays) with
Isaac Sim 6.2. Dataset format and conventions: `README.md`. Asset list and licences: `assets/ASSETS.md`.

## Needs

- Windows PC with Isaac Sim 6.2 in a Python environment (the run scripts default to `A:\ISL-Research\isaac-drone-swarm-sim\env\python.exe`; pass `-Python` to change it).
- The drone kit `ds_tools/common.py` from this repository (found automatically one folder up; or set `REPO_TOOLS`).
- About 150 MB of disk per 60-frame sequence (54 sequences are about 8 GB), plus about 100 MB of downloaded tree assets.
- Keep a few GB free on the system drive: Isaac Sim caches downloaded sky images there.

## Steps

```powershell
cd data_collection_v2
.\tools\fetch_assets.ps1                              # trees + Poly Haven textures, then builds assets\park\park_ground.jpg
.\tools\run_all.ps1 -Frames 8 -Out smoke -End 9      # short test: one sequence per view x density
python tools\validate.py smoke checks_smoke --previews horizon_medium_00
python tools\previews_v2.py smoke checks_smoke
.\tools\run_all.ps1                                   # all 54 sequences -> data\ (resumable: finished sequences are skipped)
python tools\make_index.py data                       # splits.json, summary.json (run_all does this at the end)
python tools\validate.py data checks --frames 0,30,-1
python tools\previews_v2.py data checks
python tools\showcase.py showcase                    # clean stills: scene, each drone model, each distractor, 8 weather settings (one Isaac process; GPU)
python tools\pick_showcase.py data showcase_picked    # or: stills picked from rendered data (no GPU)
```

Useful settings (environment variables): `FRAMES` (60), `SEED` (20261201), `RT` (Replicator subframes, 4), `SEQ_START` / `SEQ_END`,
`LIGHT_SCALE` (1.0), `NV_RADIUS` (120 m: trees this close to a camera use the NVIDIA models, the rest are proxies), `NV_MAX` (200). `run_all.ps1` sets the first ones from its parameters.

## What to check after a run

- `checks\validation.json`: `files_ok` true, `distractor_separation` all zeros (no distractor in any drone label),
  `mask_values_outside_1..N` 0, `bbox_vs_mask_mismatch` 0.
- `checks\*.png`: park views, distractor class overlay, weather grid, homography warp checks.

Note: the forest-field version of the scene has not been rendered yet; run the short smoke test first.
