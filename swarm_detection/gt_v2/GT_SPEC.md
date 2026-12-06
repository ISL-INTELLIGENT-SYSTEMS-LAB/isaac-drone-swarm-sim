# Simulation ground truth v2 (image space)

GT v2 describes what the single ground camera actually sees. It is built from the renderer's own outputs, so it needs no new renders.
The rendered sequences are read only. GT v2 is written to a separate folder: `demo_seq/gt_v2/<seq>/`.

Build: `python gt_v2/build_gt_v2.py --seq-dir <render>/<seq> --out <gt_v2>/<seq>`
Check: `python gt_v2/overlay_gt_v2.py ... --stills 70 --sheet --video` (exported v1 GT on the left, v2 on the right)
Score: `python gt_v2/rescore_gt_v2.py ...` then `python gt_v2/make_tables_gt_v2.py <json> <md>`
Audit of v1: `python gt_v2/audit_gt_v1.py --render-root <render> --out <dir>`

## Inputs used
- `cam0/masks/NNNNNN.png`: 16-bit instance mask. Every pixel where drone *k* is visible in the rendered frame holds *k*. Drones hidden by trees, terrain or another drone have no pixels. Values above `n_drones` are distractors, such as birds or planes, and are not used.
- `cam0/frames.jsonl`: the projected centre `center_px`, `depth_m`, `in_image`, `occluded_by_scene` and `occluded_by` for each drone. These fields are used only to explain *why* a drone has no pixels.
- `meta.json` `events`: the scripted 3D split and merge plan (`part_a`/`part_b`, `ids_a`/`ids_b` and `start_frame`).

## Per drone, per frame (`drones.jsonl`)
| field | definition |
|---|---|
| `vis_px` | number of instance-mask pixels of the drone |
| `bbox`, `size_px`, `c` | tight box, longest side and centroid of those pixels (pixel-index coordinates, the same convention as `center_px`) |
| `state` | `visible`: `vis_px` >= 4 (at least about a 2x2 patch). The detector is expected to find it. |
| | `ignore`: `vis_px` 1 to 3. It is really in the image but sub-2 px, so missing it is not a miss and detecting it is not a false positive. |
| | `occluded_scene`: inside the frame with 0 px, hidden by trees or terrain (`occluded_by_scene`) |
| | `occluded_drone`: inside the frame with 0 px, hidden by another drone |
| | `unresolved`: inside the frame with 0 px and nothing in front. It is too far or too small to cover a pixel sample. |
| | `out_of_frame` / `behind_camera`: the projected centre is outside the image or the depth is <= 0 (only written when the drone has pixels) |
| `truncated` | the mask box touches the image border, or the drone has pixels while its centre is outside |
| `partial` | the drone has pixels but its centre is hidden |
| `cluster_id` | persistent GT cluster id, for drones with `vis_px` >= 1 |

## Clusters (`clusters.jsonl`)
- **Members:** the drones with `vis_px` >= 1 (`visible` + `ignore`). Hidden and unresolved drones are never members.
- **Linking:** this is the same operator as E3 (`r = 10`). All member pixels are dilated with a radius-10 ellipse, and 8-connected components are taken. Two drones link when their nearest visible pixels are about 20 px apart or less (single linkage).
- **Temporal stability:** two drones are in the same cluster at frame *f* when they shared a component in more than half of the frames *f-2 … f+2* where both were visible. Clusters are the connected components of that relation. This removes 1 to 2 frame flicker without shifting when a split or merge happens.
- `hull_px` is the convex hull of the member pixels, the same outline type that E3 outputs, and it is used for IoU. `outline_px` is the closed (dilate then erode, r = 10) mask contour, for display.
- `scored`: the cluster has >= 3 members. Clusters with 1 to 2 members are peel-offs and act as ignore regions for cluster scoring.
- `ignore_regions`: the hulls of the 1 to 2 member clusters, plus regions around `unresolved` drones (dilated by 10 px).
- `n_visible` / `n_ignore`: members that are `visible` / `ignore`.

## Persistent ids and lineage (`lineage.json`)
- **Contributions:** a previous cluster contributes to a current one when >= 3 of its drones, or >= 50% of the voting drones, are in it. Voting drones are the members seen in the previous frame. Drones that reappear after being hidden vote only when no member was seen in the previous frame, so a group that rises from behind the tree line keeps its id.
- **Split:** one previous cluster feeds two or more current clusters. The child with the most drones from the parent keeps the parent id, and the other children get new ids. It is called `split` when at least two children are scored, and `peel` when the smaller children have only 1 to 2 drones.
- **Merge:** two or more scored previous clusters feed one scored cluster. The parents end, the child gets a new id, and the old ids are redirected to it. A small parent joining a scored cluster is an `absorb`, and the scored cluster keeps its id.
- **Birth:** a cluster with no contributing parent. This happens at sequence start, or when drones appear.
- Ids are monotonic from 1 and never reused.
- `occlusion_driven`: true for events at frames where more than 10% of the in-frame drones are hidden by scenery (the rise from below the tree line). These are listed but not scored.
- `scripted_vs_image`: for each scripted 3D split or merge, `image_frame` is the first frame at or after (scripted - 15) for splits and (scripted - 40) for merges where the visible members of the two parts move from one GT v2 cluster to different ones (split), or from different ones to the same one (merge). The new state must hold for 5 consecutive frames.
  - `status` is `resolved` when >= 60% of each part's visible drones sit in one cluster at that frame, and `resolved_weak` otherwise.
  - `not_resolved_in_image` means the parts never separate or join in the image, and `not_visible` means they are never seen.
  - `support` gives the counts.

## Scoring against v2 (`rescore_gt_v2.py`)
- **Cluster P/R/F1:** predicted large clusters are matched to scored GT hulls at polygon IoU >= 0.3. An unmatched prediction is not a false positive when it overlaps an ignore region at IoU >= 0.3 or lies >= 50% inside ignore regions.
- **ID switches:** the same rule as before, against v2 persistent ids of scored clusters.
- **Events:** tracker split and merge events are matched to v2 `split`/`merge` events of the same type within ±5 frames (also reported at ±8), excluding `occlusion_driven` events. Leftover tracker splits within ±5 frames of a v2 `peel` count as peel-offs, not false events.
- **Count:** the calibrated count is the raw density sum × 0.869, the scale fitted earlier on the odd frames of the demo sequence. It is compared with the number of drones with >= 1 px and with >= 4 px. A frame is "in band" when the count lies between the two.

## Known limits
- Drones with 1 to 3 px are cluster members but `ignore` for drone-level and count checks. In the far view this is 58% of all in-frame drone-frames (20,969 of 36,000) and 95% of the drones that have any pixel, so count numbers there say little.
- The 20 px link gap is in pixels, not metres. A distant group can look joined in the image while it is metres away in 3D, which is the point of image-space GT.
- The scripted-event mapping uses majority membership. Parts with few visible drones are flagged `resolved_weak`.
