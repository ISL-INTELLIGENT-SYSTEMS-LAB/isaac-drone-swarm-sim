# fma_dataset_v2

Synthetic drone sequences from Isaac Sim 6.2 + Replicator in a forest-field scene (a dense forest edge opening onto a large open grass field, mostly sky views), with
distractors (birds, small planes, helicopters) and weather variation. Same ground-truth channels and conventions as fma_dataset_v1,
plus distractor labels kept apart from the drone labels.

## What is in a sequence

A static rig of 4 pinhole cameras (no lens distortion) watching the same drones for 60 frames at 10 fps, 1280 x 720.
Every camera is stationary for the whole sequence (no camera motion) and stands on the ground on a tripod, 1-2 m above the local ground
(`CAM_H_MIN` / `CAM_H_MAX`). There are no raised or aerial cameras.
Every camera folder is also a normal single-camera clip.

| camera | role |
|---|---|
| cam0 | reference |
| cam1 | same centre as cam0, rotated (pair 0-1 is rotation only: one homography is exact for every pixel) |
| cam2 | short baseline from cam0, looks at the drones (parallax) |
| cam3 | wide baseline around the drones (canopy views: another spot in the forest) |

Three view families:
- Scene (`forest_field_v3`): dense forest on the +x side (5,240 real NVIDIA tree models of 7 species: Black_Oak, Red_Oak, Sugar_Maple,
  American_Beech, Eastern_Hemlock, Douglas_Fir, a few Red_Maple; summer foliage; layered edge with small trees in front, wavy edge line at
  x = 20-70 m) and an unmown meadow on the -x side (about 430 m deep, dense tree lines at its far end and sides). The meadow is 3D grass
  right up to the tree line (several NVIDIA and Poly Haven grasses, short and tall, 0.2-0.8 m, noise clumping, bare dirt patches, green /
  yellow / dry tints, wildflowers and weeds, wind sway every frame), taller in the strip in front of the edge, with shrubs at the edge.
  The field grass fades out 5-15 m into the forest; the forest floor is leaf litter and moss with ferns, litter clusters, dry branches,
  shrubs, saplings, logs, stumps and rocks. A dirt path crosses the field and continues ~260 m into the forest (trees cleared along it).
  Flat-horizon skies only (no mountains behind the forest). Grass and undergrowth are scene objects (not labelled; they occlude like trees).
- `edge_mode` (meta.json): up views `none`, `along` (swarm flies along the tree line, in front of it) or `out_of` (swarm comes out over the
  canopy into the field); horizon views also `through_trees`; canopy views `none` or `through_trees`.
  `through_trees`: drones start 8-15 m inside the forest at 1.2-4.7 m and fly out to the field at 3-5 m/s between the trunks, below the crowns
  (trunk keep-out 0.6 m + 3 % of the tree height, conifers 0.6 m + 15 %, altitude capped below broadleaf crowns; `events` reports the
  minimum keep-out margin and any drone-frames touching a tree). Canopy `through_trees` cameras stand in the trees and look out
  towards the field (level to 20 deg up); undergrowth keeps a clear cone between every camera and the drone volume.
- `up`: tripod cameras in the field looking up 15-60 deg at drones against the sky, often with the forest canopy at the bottom of the frame.
- `horizon`: tripod cameras in the field, 45-220 m from the forest edge, looking level to oblique (1-25 deg); forest edge and field in the frame.
- `canopy`: tripod cameras inside the forest (6-40 m behind the edge) looking up 40-85 deg through the canopy (drones above the trees,
  seen through gaps and leaves), or (`through_trees`) looking out towards the field at drones flying between the trunks.
- Occlusion: per drone and frame `centre_occluded`, `occluded_by` (drone id, distractor id or 0 = scene), `occluded_by_scene`,
  `under_canopy` (below the crown top of a tree it is under); per frame `n_in_image`, `n_occluded_by_scene`; summary in meta.json `occlusion`.
- Alignment / homography cases (no down views any more): pair cam0-cam1 shares one position, so `H_infinity` is exact for every pixel;
  for the other pairs use the depth-based dense correspondences (`fma_geom.correspondences`). `H_ground_plane` is still written but at
  ground-level viewpoints it only covers the few grazing ground pixels (use the plane mask).

Drone counts: `sparse` 1-10 (one crossing pair), `medium` 11-50 and `dense` 51-150 (groups, often a scripted split or merge).
Field cameras are placed so that no tree blocks the line of sight from a camera to the drone volume; forest cameras only keep clear of trunks
(and of the lower crowns of conifers).

### Distractors

| class | class_id | ids | model | motion |
|---|---|---|---|---|
| drone | 1 | 1..N | Isaac Sim drone assets | scripted paths, groups, splits / merges |
| bird | 2 | 1001+ | procedural (body, head, tail, two-part flapping wings); types small_bird, pigeon, crow, gull, hawk with matching size, colour, flap rate | singles and flocks (3-12, loose cloud or V), flapping with gliding spells, hawks may circle |
| plane | 3 | 2001+ | procedural small civil high-wing plane (about 11 m span) with spinning propeller | 35-62 m/s, 180-850 m away, gentle turns |
| helicopter | 4 | 3001+ | procedural light civil helicopter (about 10.6 m rotor) with spinning main and tail rotor | hover or 10-35 m/s, 90-520 m away |

Each sequence has a distractor level: `none`, `few` or `many`.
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

Forest sequences (every camera inside the forest) use a forest exposure: film ISO 800 instead of 100, an unshadowed ambient sky fill
(0.5) and indirect diffuse GI. Without it the realtime renderer leaves the forest floor nearly black. Logged in `lighting.exposure`.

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
| `tools/make_park.py` | makes the forest-field layout (tree positions, forest edge, dirt path, edge shrubs), the ground texture and the meadow maps |
| `tools/grass.py` | meadow grass and wildflowers (wind sway), forest-floor undergrowth, edge shrubs, clearance cone |
| `tools/fetch_vegetation.py`, `tools/fetch_polyhaven_models.py` | download the NVIDIA vegetation and Poly Haven plant models (follow every USD / MDL dependency) |
| `tools/preview_v3.py` | scene previews from the dataset tripod cameras (run inside gen_fma_v2.py, `SHOW_SCRIPT=preview_v3.py`) |
| `tools/run_all.sh`, `tools/run_docker.sh`, `VECTOR.md` | Linux / Docker run on the lab GPU machine |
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
| Trees: Black_Oak, Red_Oak, Red_Maple, Douglas_Fir, American_Beech, Sugar_Maple, Eastern_Hemlock (assets/trees) | NVIDIA Omniverse content server, Assets/Vegetation/Trees | NVIDIA Omniverse / Isaac Sim asset terms; check them before redistributing the files |
| Grass, shrubs, fern, leaf litter, rocks: Grass_Short_A/B/C, Fountain_Grass_Short, Prairie_Dropseed, Switchgrass, Lupin, Privet, Rhododendron, Japanese_Painted_Fern, fallcluster1, oakfall1, maplefall1, rock_small_01/04/07 (assets/grass) | NVIDIA Omniverse content server, Assets/Vegetation/{Shrub,Plant_Tropical,Debris,Rocks} | NVIDIA Omniverse / Isaac Sim asset terms |
| Meadow and forest-floor models: grass_medium_01/02, dandelion_01, shrub_sorrel_01, weed_plant_02, nettle_plant, fern_02, moss_01, dead_tree_trunk, tree_stump_01, dry_branches_medium_01, shrub_02, shrub_03, fir_sapling, pine_sapling_small (assets/ph_models) | Poly Haven (polyhaven.com/models) | CC0 |
| Ground texture photos: aerial_grass_rock, grass_ground, leafy_grass, park_dirt | Poly Haven | CC0 |
| Sky HDRIs (Poly Haven files hosted on the NVIDIA content server) | Poly Haven | CC0 |
| Birds, planes, helicopters | primitives made by `tools/distractors.py` | made for this dataset, no restrictions |

No CC BY-NC / ND assets are used. Sketchfab, Quaternius and Kenney models were not used (they need an account or a manual download);
the distractors are procedural instead.

## Limits

- Static rigs: the cameras do not move within a sequence. No motion blur, no sensor noise. RGB is JPEG quality 95.
- Distractor models are simple primitive shapes; at typical distances they are a few to a few dozen pixels, up close they look simple.
- Fog, haze and rain are image overlays, not rendered volumes; rain streaks are not in depth or masks.
- Trees, grass and the HDRI horizon are not on the ground plane: use the plane mask before using H_ground_plane.
- Grass and undergrowth are placed per sequence only where a camera can see them (frusta, distance bands); a camera of another sequence at
  the same spot would see different clumps. Beyond 260 m the meadow is the ground texture only.
- The full scene with instance segmentation needs more than 12 GB of GPU memory: on smaller GPUs use the split passes (`MASK_PASS`, see
  DATA_COLLECTION.md); masks are identical, the masks pass only drops trees outside every camera frustum.
- Forest lighting: the ambient fill is not shadowed, so shade under the canopy is flatter than in a real forest.
- Red_Oak ships autumn (red) foliage; the green-leaf swap (`SUMMER_LEAVES`) does not change it in the render, so Red_Oak is kept rare (1.5 %
  of the trees, none on the forest edge) and a few red crowns remain in the forest.
- through_trees drones keep clear of trunks except a few frames in the densest rigs (meta `events`: `drone_frames_touching_a_tree`).
- Drone and distractor motion is scripted, not flight physics. Clusters are per frame and not linked over time.
