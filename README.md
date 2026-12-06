# isaac-drone-swarm-sim

Synthetic drone-swarm data from Isaac Sim, and a swarm detector / tracker trained and tested on it.

| Folder | What it is |
|---|---|
| [`data_collection_v1/`](data_collection_v1/README.md) | The original desert-scene generator kit (swarm boxes, counting, tracking, re-ID). Moved here unchanged; run its commands from inside `data_collection_v1/`. |
| [`data_collection_v2/`](data_collection_v2/README.md) | Park / forest scene with one static ground tripod camera per sequence, scripted splits and merges, cluster GT. |
| [`swarm_detection/`](swarm_detection/README.md) | Swarm detection and tracking: D5 occupancy / density U-Net, E3 cluster extraction, T2 cluster tracker. |

## Swarm detection pipeline

Per-drone detection does not scale to swarms of hundreds or more drones, so the pipeline works on maps instead of boxes:

```
RGB frame (1280x720)
  -> D5 U-Net (ResNet34 encoder): occupancy map + density map         ~43-45 ms
  -> E3: threshold + link nearby pixels -> clusters (outline, count)   ~9-12 ms
  -> T2: tracker -> persistent cluster ids, split / merge events        <1 ms
  -> output: clusters with ids, split / merge events, drone count
```

- **D5** predicts, for every pixel, the probability that it is a drone (occupancy) and a density whose sum over the image is the drone count.
- **E3** (`strict` preset) keeps pixels with occupancy >= 0.6, links pixels within ~20 px, and drops blobs below 160 px or with weak density (this removes the tree-top false positives). `strict_peel` also keeps small blobs (>= 30 px) within 80 px of a large cluster.
- **T2** matches clusters frame to frame (Kalman prediction + Hungarian matching on outline overlap), turns a new cluster that breaks off a tracked one into a **split** (largest part keeps the id), turns two tracks that run into one cluster into a **merge** (new id), and waits 2 frames before confirming either, so ids do not flicker. Small peel-off tracks are shown only after they persist and move, so static blobs such as tree tops never become tracks.

## Results

Six rendered test sequences (single static tripod camera, 300 drones, 120 frames at 10 fps, 1280x720). "Before" is the previous output: E3 `strict` with per-frame labels (C1, C2, ... renumbered every frame). All numbers are from real runs on an RTX 3060 (full tables: [`swarm_detection/results/`](swarm_detection/results/)).

| Sequence | Cluster F1 (before / T2 / T2+peel) | ID switches (before / T2 / T2+peel) | Scripted splits/merges found: GT oracle / before / T2+peel | T2+peel split/merge events matched to the script | Count ratio raw -> calibrated (mean abs error) | Pipeline FPS |
|---|---|---|---|---|---|---|
| demo_path_clear_split | 0.835 / 0.844 / 0.842 | 0 / 0 / 0 | 5 / 1 / 4 of 5 | 3 of 5 | 1.15 -> 1.00 (71 -> 50) | 17.6 |
| vipl19_lowup_split3 | 0.990 / 0.990 / 0.985 | 20 / 0 / 4 | 3 / 3 / 3 of 3 | 3 of 3 | 1.24 -> 1.08 (73 -> 31) | 18.2 |
| vipl19_oblique_splitmerge | 0.976 / 0.973 / 0.975 | 12 / 2 / 1 | 3 / 3 / 3 of 3 | 3 of 3 | 1.19 -> 1.03 (54 -> 17) | 18.9 |
| vipl19_far_a_splitmerge | 0.991 / 0.994 / 0.994 | 0 / 1 / 1 | 4 / 2 / 2 of 4 | 2 of 4 | 1.51 -> 1.31 (94 -> 58) | 19.4 |
| vipl19_field_b_split5 | 0.968 / 0.964 / 0.964 | 64 / 2 / 2 | 5 / 5 / 5 of 5 | 5 of 5 | 1.06 -> 0.92 (30 -> 30) | 19.0 |
| vipl19_orig_drastic_split | 0.942 / 0.943 / 0.943 | 71 / 1 / 1 | 2 / 2 / 2 of 2 | 2 of 2 | 1.27 -> 1.10 (89 -> 52) | 18.6 |

- **Ids:** with T2 the cluster ids stay the same across frames: 167 id switches before vs 6 with T2 over the five sequences that have more than one cluster.
- **Peel-offs (demo):** with the small-blob gate, 4 of the 5 scripted peel-offs (1-8 drones) show up as separate clusters instead of 1; T2 emits split events for 3 of them (frames 73, 99, 108; GT oracle 63, 99, 108).
- **Cost of the peel gate:** it also shows some moving non-drone blobs near the swarm (the ones checked were birds): 22 on `lowup` (ids 0 -> 4 switches) and 9 on `orig_drastic` (one false peel-off split at frame 47). The motion check keeps static tree-top blobs out.
- **Count:** one scale (0.869) fitted on the odd frames of the demo sequence lowers the count error on 5 of 6 sequences; `field_b` is unchanged and `far_a` still overcounts (1.31). The overcount is already in training (+64 drones per frame on the counting_v1 validation set), so the real fix is in the density head.
- **Far view:** with drones about 1 px wide (`far_a`), 2 of 4 events are missed.
- **Speed:** 17.6-19.4 FPS end to end (U-Net 42.6-45.1 ms, E3 8.5-11.7 ms, T2 0.2-0.9 ms per frame).

Split / merge timing (frame numbers):

| Sequence | Event | Scripted | GT oracle | Before | T2+peel event (start / confirmed) |
|---|---|---|---|---|---|
| demo_path_clear_split | split (8 drones) | 46 | 63 | 73 | 73 / 74 |
| demo_path_clear_split | split (1 drone) | 58 | 64 | not found | not found |
| demo_path_clear_split | split (5 drones) | 75 | 102 | not found | not found (shown as separate, no event) |
| demo_path_clear_split | split (1 drone) | 90 | 99 | not found | 99 / 100 |
| demo_path_clear_split | split (3 drones) | 103 | 108 | not found | 108 / 109 |
| vipl19_lowup_split3 | split (90) | 26 | 34 | 35 | 35 / 36 |
| vipl19_lowup_split3 | split (70) | 46 | 56 | 57 | 57 / 58 |
| vipl19_lowup_split3 | split (35) | 71 | 90 | 92 | 92 / 93 |
| vipl19_oblique_splitmerge | split (140) | 21 | 28 | 29 | 29 / 30 |
| vipl19_oblique_splitmerge | split (40) | 41 | 52 | 62 | 62 / 63 |
| vipl19_oblique_splitmerge | merge (140) | 101 | 96 | 96 | 94 / 95 |
| vipl19_far_a_splitmerge | split (90) | 23 | 39 | 44 | 44 / 45 |
| vipl19_far_a_splitmerge | split (80) | 41 | 89 | not found | not found |
| vipl19_far_a_splitmerge | split (40) | 73 | 99 | not found | not found |
| vipl19_far_a_splitmerge | merge (90) | 106 | 101 | 101 | 89 / 90 |
| vipl19_field_b_split5 | split (80) | 16 | 31 | 34 | 34 / 35 |
| vipl19_field_b_split5 | split (60) | 36 | 47 | 49 | 49 / 50 |
| vipl19_field_b_split5 | split (40) | 56 | 61 | 64 | 64 / 65 |
| vipl19_field_b_split5 | split (35) | 76 | 88 | 91 | 91 / 92 |
| vipl19_field_b_split5 | split (30) | 91 | 96 | 99 | 99 / 100 |
| vipl19_orig_drastic_split | split (100) | 49 | 53 | 55 | 55 / 56 |
| vipl19_orig_drastic_split | split (100) | 57 | 61 | 62 | 62 / 63 |

The scripted frame is when the 3D motion starts; the GT oracle is when the visible drones first separate (or join) in the image. Merges appear in the image before the scripted 3D merge, so T2 merge events can come before the oracle (which cannot report earlier than scripted - 5).

## Pictures and videos

Left: before (per-frame labels). Right: T2 ids and events.

**Drastic split** (`vipl19_orig_drastic_split`, frame 70)
![drastic split](swarm_detection/media/sbs_vipl19_orig_drastic_split_f070.jpg)

**Split then merge** (`vipl19_oblique_splitmerge`, frames 70 and 100)
![split](swarm_detection/media/sbs_vipl19_oblique_splitmerge_f070.jpg)
![merge](swarm_detection/media/sbs_vipl19_oblique_splitmerge_f100.jpg)

**Small peel-offs** (`demo_path_clear_split`, frame 110)
![peel-offs](swarm_detection/media/sbs_demo_path_clear_split_f110.jpg)

**Five splits** (`vipl19_field_b_split5`, frame 100)
![five splits](swarm_detection/media/sbs_vipl19_field_b_split5_f100.jpg)

Tracker videos (GIFs are 640 px; full-size MP4s linked below):

| Drastic split | Split + merge | Peel-offs |
|---|---|---|
| ![](swarm_detection/media/tracker_vipl19_orig_drastic_split.gif) | ![](swarm_detection/media/tracker_vipl19_oblique_splitmerge.gif) | ![](swarm_detection/media/tracker_demo_path_clear_split.gif) |

MP4 (1280x720): [drastic split](swarm_detection/media/tracker_vipl19_orig_drastic_split.mp4) ·
[split + merge](swarm_detection/media/tracker_vipl19_oblique_splitmerge.mp4) ·
[peel-offs](swarm_detection/media/tracker_demo_path_clear_split.mp4) ·
[five splits](swarm_detection/media/tracker_vipl19_field_b_split5.mp4) ·
[low camera, looking up](swarm_detection/media/tracker_vipl19_lowup_split3.mp4) ·
[far view](swarm_detection/media/tracker_vipl19_far_a_splitmerge.mp4)

## How to run

See [`swarm_detection/README.md`](swarm_detection/README.md). In short:

```bash
pip install -r swarm_detection/requirements.txt
cd swarm_detection
python infer.py   --seq-dir <render>/<seq> --ckpt <path>/unet_d5_best.pt --out <maps>/<seq>/maps_unet.npz
python run_eval.py --render-root <render> --maps-root <maps> --out <out> --seqs <seq1>,<seq2> --peel-json results/sweep_peel.json
python overlay.py --seq-dir <render>/<seq> --maps <maps>/<seq>/maps_unet.npz --out-dir <dir> --count-scale 0.869 --gif
```

## Notes

- The E3 presets and the small peel-off settings were picked on the odd frames of `demo_path_clear_split` only, so the demo numbers are not a held-out test; the five `vipl19_*` sequences were not used for tuning. Tracker settings are defaults (not tuned). Treat all results as exploratory: these are synthetic sequences from one scene.
- The U-Net checkpoint (`unet_d5_best.pt`, 93 MB) and the rendered sequences are not in the repo; ask the lead for them.
