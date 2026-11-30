# fma_dataset_v2

Synthetic drone sequences from Isaac Sim 6.2 + Replicator in a forest-field scene (a dense forest edge opening onto a large open grass field, mostly sky views), with
distractors (birds, small planes, helicopters) and weather variation. Same ground-truth channels and conventions as fma_dataset_v1,
plus distractor labels kept apart from the drone labels.

## What is in a sequence

A static rig of 4 pinhole cameras (no lens distortion) watching the same drones for 60 frames at 10 fps, 1280 x 720.
Every camera folder is also a normal single-camera clip.

| camera | role |
|---|---|
| cam0 | reference |
| cam1 | same centre as cam0, rotated (pair 0-1 is rotation only: one homography is exact for every pixel) |
| cam2 | short baseline from cam0, looks at the drones (parallax) |
| cam3 | wide baseline around the drones (down views also zoom in) |

Three view families:
- Scene: dense forest on the +x side (layered edge: tall canopy plus small trees in front, wavy edge line at x = 20-70 m), open grass field
  on the -x side (about 430 m deep, thin tree lines at its far end and sides). Cameras stand in the field; up / horizon views mostly face the forest edge.
  `edge_mode` (meta.json) for up / horizon views: `none`, `along` (swarm flies along the tree line, in front of it) or `out_of` (swarm comes out over the canopy into the field).
- `up`: cameras 1.5-12 m above the field looking up at drones against the sky, often with the forest canopy at the bottom of the frame.
- `horizon`: cameras 1.5-6 m above the field, 45-220 m from the forest edge, looking nearly level; forest edge and field in the frame.
- `down`: cameras above the open field looking down 52-80 deg (ground target at least 95 m from the forest edge); drones between the cameras and the field.
  The lawn is the plane z = 0, so the ground homography is exact on lawn pixels (trees are not on the plane; use the plane mask).

Drone counts: `sparse` 1-10 (one crossing pair), `medium` 11-50 and `dense` 51-150 (groups, often a scripted split or merge).
Cameras are placed so that no tree blocks the line of sight from a camera to the drone volume.

### Distractors

| class | class_id | ids | model | motion |
|---|---|---|---|---|
| drone | 1 | 1..N | Isaac Sim drone assets | scripted paths, groups, splits / merges |
| bird | 2 | 1001+ | procedural (body, head, tail, two-part flapping wings); types small_bird, pigeon, crow, gull, hawk with matching size, colour, flap rate | singles and flocks (3-12, loose cloud or V), flapping with gliding spells, hawks may circle |
| plane | 3 | 2001+ | procedural small civil high-wing plane (about 11 m span) with spinning propeller | 35-62 m/s, 180-850 m away, gentle turns |
| helicopter | 4 | 3001+ | procedural light civil helicopter (about 10.6 m rotor) with spinning main and tail rotor | hover or 10-35 m/s, 90-520 m away |

Each sequence has a distractor level: `none`, `few` or `many`. Down views get birds only (planes and helicopters would be above the cameras).
Distractors never appear in the drone labels:
- `masks/` holds drone ids only (distractor pixels are 0 there), `masks_all/` holds drones and distractors.
- `gt/gt.txt` and `clusters.jsonl` are drones only; distractors are in `gt/gt_distractors.txt` (class column = class_id) and in the
  `distractors` lists of frames.jsonl / poses.jsonl / meta.json.

### Weather and lighting

Every sequence has a sky category and an overlay, logged in `meta.json` -> `lighting` and `weather`:
- sky: `clear`, `cloudy`, `overcast` (weak sun, strong dome), `dusk` (sun 2-10 deg, warm). Sun azimuth and elevation are random within the category.
- overlay: `none`, `haze` (visibility 0.7-2.5 km), `fog` (140-420 m), `rain_light`, `rain_heavy` (streaks plus reduced visibility).

Fog / haze and rain are added to the rendered image after rendering: fog uses the rendered depth
(`I = I0 * t + A * (1 - t)`, `t = exp(-3.912 * range / visibility)`, sky pixels use a fixed transmission); rain adds new streaks every frame.
`rgb/` has the overlay, `rgb_clean/` is the same render without it. Depth, masks and all labels are the same for both.

## Folder layout

```
data/<seq_id>/                     seq_id = <view>_<density>_<k>, e.g. horizon_dense_03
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
  cam<i>/clusters.jsonl            per frame: clusters of projected drone centres (DBSCAN, 40 px at 1080p scaled to 720p, >= 3 drones)
  cam<i>/seqinfo.ini               MOT-style sequence info
splits.json, summary.json          train / val / test by sequence (never by frame); one summary row per sequence
assets/                            park layout and ground texture, tree assets, asset list (assets/ASSETS.md)
tools/                             generator and helpers
checks/                            validation.json and preview images
```

Ids are the same in every camera and frame of a sequence.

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
| `tools/weather.py` | fog / haze / rain overlays |
| `tools/make_park.py` | makes the forest-field layout (tree positions, forest edge, track) and the ground texture |
| `tools/showcase.py`, `tools/showcase_stills.py` | clean stills of the scene, each drone model, each distractor and the weather settings |
| `tools/run_all.ps1` | runs the generator in chunks; resumable |
| `tools/make_index.py` | writes splits.json and summary.json |
| `tools/postprocess.py` | writes pairs.json and clusters.jsonl for a sequence (run automatically) |
| `tools/fma_geom.py` | camera maths: K/R/t, homographies, dense correspondences, plane mask, DBSCAN |
| `tools/validate.py` | checks a data folder (including that distractors never reach drone labels) and writes previews |
| `tools/previews_v2.py` | park views, distractor overlay and weather grid previews |

## Running

```powershell
cd A:\ISL-Research\fma_dataset_v2
.\tools\run_all.ps1                                  # all 54 sequences -> data\ (skips finished ones)
.\tools\run_all.ps1 -Frames 8 -Out smoke -End 9      # quick test
python tools\validate.py data checks --previews horizon_medium_00
python tools\previews_v2.py data checks
```

## Assets and licences

See `assets/ASSETS.md` for the full list with links.

| asset | source | licence |
|---|---|---|
| Drone models (cf2x, Isaac Quadcopter, ARL-Robot-1) | NVIDIA Isaac Sim 6.2 content server | NVIDIA Isaac Sim asset terms |
| Trees: Black_Oak, Red_Oak, Red_Maple, Douglas_Fir (USD, MDL, textures; local copies in assets/trees) | NVIDIA Omniverse content server, Assets/Vegetation/Trees | NVIDIA Omniverse / Isaac Sim asset terms; check them before redistributing the tree files |
| Proxy trees (far tree lines) | primitives made by the generator | made for this dataset, no restrictions |
| Ground texture photos: aerial_grass_rock, grass_ground, leafy_grass, park_dirt | Poly Haven | CC0 |
| Sky HDRIs (Poly Haven files hosted on the NVIDIA content server) | Poly Haven | CC0 |
| Birds, planes, helicopters | primitives made by `tools/distractors.py` | made for this dataset, no restrictions |

No CC BY-NC / ND assets are used. Sketchfab, Quaternius and Kenney models were not used (they need an account or a manual download);
the distractors are procedural instead.

## Limits

- Static rigs: the cameras do not move within a sequence. No motion blur, no sensor noise. RGB is JPEG quality 95.
- Distractor models are simple primitive shapes; at typical distances they are a few to a few dozen pixels, up close they look simple.
- Fog, haze and rain are image overlays, not rendered volumes; rain streaks are not in depth or masks.
- Trees and the HDRI horizon are not on the ground plane: use the plane mask before using H_ground_plane.
- Drone and distractor motion is scripted, not flight physics. Clusters are per frame and not linked over time.
