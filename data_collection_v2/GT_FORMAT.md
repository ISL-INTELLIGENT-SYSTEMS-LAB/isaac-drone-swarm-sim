# Ground-truth format (fma_dataset_v2)

Everything is per sequence `data/<seq_id>/` and per camera `cam<i>/`. Frames are 1-based and the same in every file. Pixels are OpenCV
style ((0, 0) = centre of the top-left pixel). Drone ids 1..N are the same in every camera and frame of a sequence. Distractors (birds
1001+, planes 2001+, helicopters 3001+) are labelled separately and are never members of a cluster.

Both outputs are always written for every frame, regardless of how many drones are in a cluster:

- (a) swarm-level cluster GT: `clusters_gt.jsonl`, `cluster_lineage.json`, `gt/gt_clusters.txt` (polygons, centroids, stable cluster ids, split/merge lineage);
- (b) individual drone ids and bounding boxes: `gt/gt.txt`, `frames.jsonl` (`bbox_tight` and related fields), and the instance masks.

A `SWITCH_COUNT` constant (20) is reserved in `tools/cluster_gt.py` for the training/detection pipeline; it is not used by the GT export and does not change which files or fields are written.

## Individual drones (unchanged from v2)

| file | content |
|---|---|
| `cam<i>/masks/<frame>.png` | uint16 instance mask, value = drone id, 0 = anything else |
| `cam<i>/masks_all/<frame>.png` | uint16, drone ids and distractor ids |
| `cam<i>/gt/gt.txt` | MOT lines `frame,id,x,y,w,h,1,1,1` (tight box of the visible mask) |
| `cam<i>/gt/gt_distractors.txt` | MOT lines `frame,id,x,y,w,h,1,class_id,1` |
| `cam<i>/frames.jsonl` | per frame: camera K / R / t; per drone `id, group, center_px, depth_m, in_image, span_px, mask_px, bbox_tight, centre_occluded, occluded_by, occluded_by_scene, under_canopy`; per distractor the same box fields + class |
| `poses.jsonl` | per frame: 3D pose of every drone and distractor |
| `meta.json` `events` | scripted events, e.g. `{"type": "horizon_split", "split_frame": 68, "group_a_ids": [...], "group_b_ids": [...], ...}`, `split`, `merge`, `crossing` |

## Clusters (tools/cluster_gt.py, run by postprocess.py)

`cam<i>/clusters_gt.jsonl`, one line per frame:

```json
{"frame": 84, "n_in_image": 37,
 "clusters": [{"cluster_id": 2, "count": 17, "n_visible": 17, "member_ids": [1, 4, 5],
               "centroid_px": [612.4, 301.9], "polygon_px": [[598.0, 290.0], [630.5, 291.0], ...],
               "area_px": 1834.5, "bbox_px": [590.0, 286.0, 641.0, 318.0]}],
 "stragglers": [12]}
```

- `member_ids`: drones whose 3D centre projects inside the image (occluded ones included); `n_visible`: members with a mask box.
- `centroid_px`: mean of the members' projected centres. `polygon_px`: outer contour of the cluster region (see rules), simplified with
  Douglas-Peucker (2 px); vertices in contour order. `area_px`: polygon area. `bbox_px`: x1, y1, x2, y2 of the polygon.
- `stragglers`: drones in the image that are in no cluster.

`cam<i>/gt/gt_clusters.txt`: MOT lines `frame,cluster_id,x,y,w,h,1,1,1` (box of the polygon), for MOT-style evaluation of cluster mode.

`cam<i>/cluster_lineage.json`:

```json
{"rules": {...},
 "events": [{"event": "birth", "frame": 1, "cluster_id": 1, "reason": "sequence_start"},
            {"event": "split", "frame": 84, "parent": 1, "children": [1, 2], "kept_id": 1},
            {"event": "death", "frame": 141, "cluster_id": 2, "last_frame": 140}],
 "clusters": [{"cluster_id": 1, "start_frame": 1, "end_frame": 150, "parents": [], "children": [2], "end_reason": "sequence_end", "max_count": 37}, ...],
 "scripted_check": [{"scripted": "horizon_split", "scripted_frame": 68, "detected_frame": 84, "lag_frames": 16, "member_jaccard": 1.0, "status": "ok"}]}
```

Events: `birth` (a new cluster with no predecessor: `sequence_start` or `appeared`), `split` (1 -> k), `merge` (k -> 1),
`regroup` (k -> m at once), `death` (no successor; `frame` = first frame without it). For split / merge / regroup `frame` is the first
frame of the children (for a split, of the new ids). A merge or regroup ends the parent ids on the frame before. A split does not
end the parent: the largest child keeps that id (`kept_id` in the event; the parent's life continues with no `end_frame` at the split).
If two or more children are tied for the largest count, the parent id goes to the tied piece whose centroid is closest to the parent's
centroid in the previous frame; if still tied, the lowest child index in that frame is used and the event records `tie_break`
(`closest_centroid` or `lowest_index`).

Ids: monotonic per camera starting at 1, never reused. A merge or regroup ends the parent ids and creates new child ids. A split keeps
the parent id on the largest child and issues new ids only to the other children (this includes a 1 -> 3 split). A 1 -> 1 continuation also keeps the id.

A scripted 3-group horizon split (optional, `SPLIT_GROUPS=3` on the generator; default remains 2) records `n_groups: 3` and `group_c_ids` in the meta event; the same larger-child-keeps-parent-id rule applies. Existing 2-group sequences are unchanged when the option is off.

### Rules (values in `rules`)

1. Points: every drone whose projected 3D centre is inside the image (depth > 0). Distractors are never used.
2. Link: drones i and j are linked when their image distance is below `eps_ij = max(40 px * H / 1080, fx * 10 m / max(depth_i, depth_j))`
   (DBSCAN with min_samples 1, i.e. single linkage, adaptive to depth: 40 px at 1080p, or a 10 m gap at the drones' distance).
3. Hysteresis (3 frames): i and j are co-members at frame f when they were linked (same raw component) in more than half of the frames
   f-3..f+3 in which both were in the image. Clusters are the connected components of this graph with at least 3 drones and polygon area
   at least 20 px * (H / 720)^2.
4. Polygon: union of member discs (radius max(3 px * H / 720, 0.6 x the member's box size, or its projected span)) joined along the
   minimum spanning tree of the members (a concave hull that follows sparse clusters), morphological closing (5 px at 720p), outer
   contour, Douglas-Peucker 2 px.
5. Tracking (frame f-1 -> f): clusters overlap when they share at least 30 % of the smaller member set; each connected group of the overlap
   graph is a continuation (1 -> 1), split, merge, regroup, birth or death.
6. Check: every scripted split / merge in `meta.json` is matched to a detected event at or after `scripted_frame - 6` with member Jaccard
   >= 0.8 (`ok`), lower (`partial`), no matching event (`not_resolved`: in this camera the groups never got one gap apart, e.g. the
   gentle 60-frame split / merge of the older view families, where the groups often stay close in the image) or fewer than 3 drones of a
   group in view (`not_visible`). In horizon_split sequences every camera should report `ok`. The detected split comes
   1-2.5 s after the scripted frame because the scripted frame is the start of the divergence and the groups must first be one gap apart.

`validate.py` re-checks: member ids in 1..N, no drone in two clusters, ids monotonic and alive in one unbroken run, every member centre
inside its polygon, lineage start frames, and reports `scripted_check`.

`cam<i>/clusters.jsonl` (raw per-frame DBSCAN, not tracked) is kept unchanged for v2 compatibility.

## Single still camera sequences (sequences/sc_*.json)

Same files and rules with one camera: `meta.json` has `n_cameras: 1`, `single_cam: true`, `batch`, `cam_view`; only `cam0/` is written;
`pairs.json` has an empty `pairs` list (no second camera). New scripted events in `meta.json` `events` (not split / merge, so the cluster
check ignores them): `treeline_cross` / `treeline_emerge` (speed, clearance above the crown keep-out, direction, fraction of drone-frames
over the canopy) and `orbit_camera` (orbit_start_frame, radius_m, altitude_m, speed_mps, direction cw / ccw, turns completed,
min_distance_to_camera_m). Drones hidden by the crowns stay in every label file: `in_image` true, `centre_occluded` true,
`occluded_by` 0, `occluded_by_scene` true, `bbox_tight` null when no pixel is visible.
