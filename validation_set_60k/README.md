# validation_set_60k: drone-swarm validation set for U-Net testing (photoreal park, 2,000 to 200,000 drones per clip, 32-bit ids)

Renders a held-out validation set: 41 clips (10 motion patterns, 13 formation shapes, 27 camera viewpoints), a drone count per clip
(2,000 to 200,000; config default 60,000),
1920x1080, path traced, in the full photoreal park of `data_collection_v2` (5,224 instanced trees, 3D grass and undergrowth,
photogrammetry ground) under 8 real-HDRI skies / weathers (clear midday, partly cloudy, overcast, hazy/misty, golden hour, morning, dusk, night;
Poly Haven pure-sky HDRIs, CC0) with the sun matched to each HDRI and no light disc in view). Every drone has its own
32-bit id in the masks (lossless uint32, so 100k-500k drones fit); per-frame labels, GT v2 clusters, manifests and a validation split are written next to the images.

**Hardware.** The clips are meant for 24 GB GPUs (RTX 4090). A 12 GB card (RTX 3060) can render single preview frames at 3,000 drones
but cannot render clips: on the development machine the clip render crashes with an access violation right after the drone groups are
authored, even for the plain cruise pattern, and 60,000 drones did not fit in 12 GB earlier. Treat that as a VRAM limit. Nothing in this package
was rendered as a full clip on a 12 GB card, and no 100k+ clip has been rendered at all (see Not tested).

The scene is built by the unchanged `data_collection_v2/tools/gen_fma_v2.py` (its showcase hook runs `tools/render_clip.py`),
so trees, grass, ground and exposure are the production ones. Nothing outside `validation_set_60k/` is modified.

## Contents

| File | What it does |
|---|---|
| `config/valset.json` | the set: seed, drone count, frames, resolution, renderer, light, post, drone models / tints, 27 cameras, 41 clips (each may set `n_drones`) |
| `scripts/run_valset.sh` | Linux driver (tmux, GPU choice, preview, dry run, resumable) |
| `tools/valset_launch.py` | setup / dry-run / preview / render / post / finalize / status (called by the script) |
| `tools/valset_spec.py` | clips, per-clip seeds, camera placement, motion plans; `list`, `cameras`, `dry-run` (no GPU) |
| `tools/swarm_motion.py` | seeded motion patterns (cruise, split, breakoff, peeloff, enter, approach, multi_breakoff, converge, flyby, split_merge), formation shapes, tree / ground clearance |
| `tools/park_geom.py` | park geometry (tree line, canopy heights, clearings, sky openness), camera search, projection |
| `tools/render_clip.py` | runs inside Isaac Sim: sky + sun, instanceable drones in batches, per-frame images and labels |
| `tools/variants.py` | the 9 instanceable drone variants (3 models x 3 tints) |
| `tools/idmap.py` | instance-segmentation id -> drone id (1..N) / distractor id (1..M); reads / writes the uint32 mask files |
| `tools/isaac_entry.py` | starts gen_fma_v2.py pinned to one GPU |
| `tools/fetch_sky.py` | downloads (or copies) the 8k sky and removes the sun disk |
| `tools/post_fx.py` | camera-model post (haze, motion blur for every drone id, lens, noise, tone) -> `rgb/` |
| `tools/label_check.py` | label check (resolution-aware) |
| `tools/blur_check.py` | motion-blur check per drone id (ids >= 1000 included) |
| `tools/build_gt_v2_valset.py` | GT v2 (same rules as `swarm_detection/gt_v2`), resolution-aware, scales to 60k-500k drones |
| `tools/build_eval_gt.py` | evaluation GT for the metric suite: occupancy, density, cluster instance maps, spec-format polygons and lineage, event latency, terrain / sky mask and tree-line band, strata (`gt_eval/`); run by `finalize` |
| `tools/eval_index.py` | `splits/eval_index.json`: strata and event latency of every clip; run by `finalize` |
| `tools/make_split.py` | `out/splits/validation.json` + `validation_frames.txt` |
| `tools/id_mapping_test.py` | offline 60k id-mapping test (no GPU) |
| `ASSETS.md` | where the scene assets and the sky come from |

## Clips, cameras, motion

Clip id = `<pattern>__<camera>`. Seeds are fixed: clip seed = config seed XOR crc32(clip id), so every run gives the same motion.

| Camera | Placement | Clips |
|---|---|---|
| `path_level` | the approved path_clear camera, 1 m above the path, looking at the tree line | cruise, breakoff, approach |
| `low_up` | open field, 1.2 m, looking up 35 deg | split, peeloff, approach |
| `oblique` | field mast 12 m, 8 deg up | split (3 parts), enter |
| `high_far` | 20 m mast, ~480 m from the swarm, 8 deg up, the park's tree tops fill the lower frame up to the horizon (was 45 m / 4 deg: showed the bare far ground and a pale band beyond the park) | cruise, enter |
| `edge_along` | 2 m, along the tree line | breakoff |
| `under_canopy` | in a clearing under the trees, 70 deg up, sky open ~44 % | peeloff |
| `inside_edge` | inside the tree line looking out, 1.7 m | enter |
| `trunks_look_up` | between trunks 25-45 m inside the forest, looking up through the branches | split; sky clear_midday |
| `gap_overhead` | in a clearing, looking almost straight up through the gap in the crowns | peeloff; sky morning |
| `edge_branches` | a few metres inside the forest edge, looking up and out through the branches | enter; sky golden_hour |
| `forest_floor` | forest floor, wide angle, 50-80 m deep, looking up through the canopy | breakoff; sky overcast |
| `trunks_oblique` | 10-30 m inside the edge between the trunks, looking up and out at the swarm | cruise; sky dusk |
| `clearing_up` | in a second clearing, looking up through the crowns | split; sky night |
| `canopy_perch` | 22 m up at the outer crowns of the forest edge, 40 deg lens, looking out and up (24 deg) over the field | approach; sky partly_cloudy |
| `deep_forest` | deep in the forest between the trunks, looking up at a gap | enter; sky hazy_misty |
| `field_wide` | wide tripod view across the field | breakoff; sky morning |
| `field_low` | grass-level view, 1 m | enter; sky dusk |
| `ground_close` | close, 0.7 m above the grass, looking up | cruise; sky overcast |
| `long_lens` | telephoto (16 deg) from the far end of the field | split (3 parts); sky golden_hour |
| `mast_20m` | 20 m mast, 16 deg up, night; post exposure 0.20 (about +2.5 stops over the auto exposure) so the swarm is visible against the night sky | breakoff; sky night |
| `oblique_far` | oblique to the tree line | peeloff; sky clear_midday |
| `edge_field` | 3 m up in the field, 90 m from the forest edge, facing the tree line, 24 deg up; replaces edge_along_high, where a big tree covered half the frame | split; sky hazy_misty |
| `wide_angle` | 90 deg wide angle | enter; sky partly_cloudy |
| `zenith` | looking steeply up from the field next to the tree line | cruise; sky clear_midday |
| `corner_low` | low, towards the park corner | approach; sky morning |
| `mast_oblique` | 25 m mast, oblique | breakoff; sky partly_cloudy |
| `mast_golden` | 10 m mast | peeloff; sky golden_hour |

Camera positions are found by a deterministic search (tree trunks, foliage distance, sky openness, sun out of the frame);
`python tools/valset_spec.py cameras` prints them. Patterns: **cruise** (baseline), **split** into 2 or 3 groups,
**breakoff** (a subgroup leaves), **peeloff** (many single drones leave the main swarm), **enter** (the swarm enters from
outside the frame), **approach** (the swarm flies toward the camera). The scripted events (frame, member ids) are in
`render_info.json` / `manifest.json` and in `drones_static.npz`.

## Drone counts, patterns and shapes (Dec 11)

**Per-clip drone count.** A clip may set `"n_drones"`; otherwise `n_drones` of the config (60,000) is used. `--n` / `VS_N` still overrides
every clip (smoke tests). The 41 clips use 2,000 (4 clips), 5,000 (4), 10,000 (4), 30,000 (4), 60,000 (14), 100,000 (4), 200,000 (7) (cap: `valset_spec.py` refuses any clip above 200,000 at plan load):
2,828,000 drones per frame, over 8,200 frames (41 clips x 200). `valset_spec.py list` prints each clip's count; `dry-run` plans every clip at its
own count. Above 60,000 drones the swarm is moved back from the camera by (N / 60,000)^(1/3) (`params.dist_ref_n`, `params.dist_m`
override), so it still fits the frame; the drones then get smaller (median ~4 px at 60k, ~2.6-3 px at 200k). Drones under
4 px are in the "ignore" tier of GT v2, so at 200k+ most drones are ignore-tier. Plans at 60,000 are bit-identical to the earlier code.
`valset_launch.py preview --preview-clip <clip_id> --frame-list 1,30,60` renders a clip's own motion on a few frames through the preview path.

**New patterns** (`tools/swarm_motion.py`):

| Pattern | What happens | Starts out of frame |
|---|---|---|
| `multi_breakoff` | 3-5 chunks (8-16 % each) leave the main swarm one after another in different directions | no |
| `converge` | 4-6 groups start outside the frame (sides, top) and fly in and join into one swarm | yes |
| `flyby` | the whole swarm starts outside the frame, crosses the view, leaves on the other side, a trailing group lags behind | yes |
| `split_merge` | splits into 2-3 groups that drift apart, then merge again before the end | no |

**Formation shapes** (`params.shape`, any pattern): `ellipsoid` (default), `sphere`, `sheet` (thin wall facing the camera), `column`
(long thin line), `ring` (standing torus, facing the camera), `vee` (V / chevron). Shapes are jittered grids (+-0.2 spacing), so
the grid can show faintly at 2 m spacing. The ring on a camera that is low and close needs a large lift at 60k+ drones (tens to hundreds of
metres above the tree tops); the clips use it on `mast_20m` instead.
**Irregular shapes** (`params.shape`): `blob` (noise-deformed lumpy blob, dense core, sparse edge), `lobes` (2-4 connected lobes of
unequal size), `crescent` (arc facing the camera, thick middle, tapering horns), `stream` (long curved ribbon, dense head, thin sparse
tail), `pancake` (flat disc with ragged edges, tilted 25-50 deg), `core_halo` (dense core in a sparse halo), `scatter` (loose field with
5-12 sub-clumps). Each is a seeded subset of the same jittered 2 m grid (points are only removed), so drones stay >= 0.6 x spacing apart;
the size, lumps and orientation come from the clip seed, so two clips with the same shape still differ. `params.plane` ("uw" / "uv")
sets which plane faces the camera; by default "uv" for cameras pitched up more than ~45 deg (zenith, gap views), else "uw".
Low-density shapes (`scatter`, `core_halo`) and long ones (`stream`, `crescent`) cover more space than an ellipsoid of the same count,
so they are partly out of frame or lifted above the trees on some cameras. Clips using the six original shapes plan exactly as before.
Each drone also moves on its own around its formation slot (see Per-drone motion). Shapes per clip (no shape on more than 5 clips): `ellipsoid` 5, `blob` 5, `lobes` 4, `crescent` 4, `pancake` 4,
`core_halo` 4, `scatter` 4, `stream` 3, `column` 2, `sphere` 2, `vee` 2, `ring` 1, `sheet` 1; `valset_spec.py list` prints them.

**Per-drone motion** (default on; `params.drone_motion: false` turns it off for a clip; `tools/swarm_motion.py` `_setup_dynamics`). The swarm no
longer moves as a rigid block. Each drone follows its target (formation slot on the group track) with a critically damped spring with velocity
feed-forward and its own natural frequency (U(0.6, 1.4) rad/s, 16 levels), so accelerations (surges, heading swings, leaving groups) stretch and
bunch the swarm. Cruise is U(7, 8.5) m/s (`params.speed_mps` overrides) with a +-8 % speed surge and 6-14 deg heading swings; heading and speed
changes run from the front of the swarm to the back with a 1.0 s lag. Inside the formation: travelling ripple waves (~3 m, ~65-95 m
wavelength, 4-6 s period, displacement across the direction of travel) plus one slow swarm-scale bend wave (wavelength 1.5 x swarm length, amplitude 5 % of it, plus a front-to-back accordion wave, 4 % of it) and Ornstein-Uhlenbeck drift (sigma 0.35 m, tau 3 s, random-access
spectral form). Splits / break-offs / peel-offs: ragged cut line (5-10 m noise at a 40 m scale), reaction wave (drones facing the new direction
go first, the rest up to 1.0-1.5 s late; the leaving group trails out), separation ramp 2.7-5.3 s to a peak relative speed of 8.5-12 m/s (peel-offs 8.5-11), group tracks capped at 12 m/s horizontal / 2.5 m/s climb / 1.2 m/s descent, children
re-form into rounded blobs over 3-4 s; merges / joins use a 1.5 s lag. Neighbours closer than 1.3 m are pushed apart every frame (four smooth passes, target minimum
0.96 m). Approach closing speed <= 9.5 m/s, fly-by <= 9.5 m/s, enter / converge arrivals <= 13 m/s. Shapes, cameras, skies, counts, frames and event lists are unchanged. The renderer writes each drone prim's translate per frame
(`Plan.drone_local`); labels, `gt_v2` and `gt_eval` use the same positions (`Plan.positions_t`).

**Clip length and timing (200 frames = 20 s at 10 fps).** All event timing is in frames, so speeds do not depend on the clip length.
Events start at fractions of the clip (split 20-40 %, break-off 25-45 %, peel-offs 8-85 %, multi break-off 12-75 %, enter streams at 0 / 12 / 25 / 37 / 50 %,
converge streams over the first half, split_merge `params.cycles` = 2 cycles) and last a fixed number of frames (split 40, break-off 45, peel 25,
enter 30, converge 28-40, split_merge about 44 each way). A group that has left keeps drifting away slowly (`Plan.leave`: smoothstep, then a C1-blended
constant drift), so nothing freezes at the end of the clip. Enter / converge streams stay outside the frame while they wait. Approach closes at a
constant speed over the whole clip (start distance 1.6 x the camera's swarm distance); flyby crosses the view in the whole 20 s, so it is about 3 x slower
than in 6 s clips. split_merge group separation is capped at 0.7 x the frame width at the swarm distance (`params.max_sep_frames`). Swarms that cruise
or split may leave the frame during the 20 s; `valset_spec.py dry-run` prints the planned in-frame range and `plans/<clip>.json` has it every 10th frame.

Partial in-frame clips are intended: flyby and split_merge clips deliberately lose part or most of the swarm for some frames.

Clips with the new patterns: `multi_breakoff__mast_20m` (ring, 30k), `multi_breakoff__corner_low` (column, 5k), `converge__zenith` (sphere, 60k),
`converge__wide_angle` (vee, 2k), `flyby__mast_golden` (sheet, 200k), `flyby__field_low` (column, 10k), `split_merge__mast_oblique`
(sphere, 3 parts, 200k), `split_merge__edge_field` (vee, 100k). Plans at 3,000 drones were rendered as previews for converge, flyby,
multi_breakoff and split_merge (see Test results); the exact clips above at their counts were not rendered.

## Evaluation ground truth (`gt_eval/`, `tools/build_eval_gt.py`, `tools/eval_index.py`)

Built after `gt_v2/` by `finalize` (or `python tools/build_eval_gt.py <clip>`), from the masks, `drones/*.npz`, `depth/*.npz`, `frames/*.json` and `gt_v2/` already on disk (no
re-render). `finalize` also writes `splits/eval_index.json` (`tools/eval_index.py <out>`): every clip's strata and event latency, plus the clip lists per stratum.

| File | Content | Spec 6b metric |
|---|---|---|
| `occupancy/<f>.npz` `occ` | uint8 (H, W), 1 where a drone has a mask pixel | occupancy IoU / Dice |
| `density/<f>.npz` `density`, `count`, `n_points` | every in-image drone centre (also drones with 0 mask pixels) splatted, Gaussian sigma 2 px; `count` = drones per pixel before smoothing; sums to `n_points` | density methods, count MAE / RMSE per cluster |
| `cluster_ids/<f>.npz` `gt_v2`, `spec` | int32 (H, W) cluster instance maps: every pixel within the 10 px link radius of a drone pixel takes the cluster of the nearest drone pixel; `gt_v2` = ids of `gt_v2/` (largest part keeps the parent id), `spec` = ids of `lineage_spec.json` | cluster detection at mask IoU >= 0.5 ... 0.95, HOTA / IDF1 / MOTA with mask IoU |
| `clusters_spec.jsonl` | per frame (`frame`, `time_s`): `clusters` = scored clusters with `cluster_id` (spec ids), `gt_v2_cluster_id`, `polygon` (outer contour, ~2 px simplification), `centroid` (mean of the cluster's drone centres), `area_px`, `est_count`, `n_visible`, `state`; `stragglers` = groups of < 3 drones | boundary F-score, Hausdorff, centroid error, count |
| `lineage_spec.json` | `events` birth / death / split / merge / absorb in the spec ID policy (a split ends the parent id and every child gets a new id; a merge ends all parents and the child gets a new id; ids never reused; groups < 3 drones do not end their parent), `clusters` (id, start and end frame), `id_map_by_frame` {frame: {gt_v2 id: spec id}}, and the `gt_v2_events` (largest part keeps the id, the other convention of the spec's open question) | topology (split / merge F1 with +-k tolerance, parents and children mapped to tracks), lineage AOGM / graph edit distance, ID switches |
| `event_latency.json` | every scripted split AND merge (`split`, `breakoff`, `peeloff`, `multi_breakoff`, `split_merge`; merges of `split_merge` and the stream joins of `converge`): scripted frame, frame at which the clusters are separated / joined in the rendered pixels (same rule for both, `event_hold` frames), latency in frames, status; summary per type with the share of events within k = 0 / 2 / 5 / 10 frames and a suggested annotation uncertainty k | event latency, +-k annotation uncertainty (spec 6a) |
| `terrain_sky/<f>.npz` `cls`, `band`, `empty_sky` | `cls` uint8 0 sky / 1 ground / 2 trees and vegetation; `band` = tree-line band (pixels within 24 px of the sky / terrain boundary, both sides); `empty_sky` = sky pixels outside the band | clutter: false clusters per minute in the tree-line band and in empty sky; terrain mask as an input |
| `strata.json` | condition (clear sky, broken cloud, overcast, haze, low sun, dusk, night), sky, camera, tree-line camera, tree-line overlap (frames with swarm pixels in the band), drone count and density class, motion class, starts out of view, event counts and frequency | per-stratum reporting |
| `summary.json` | per-frame occupancy, drones in image, swarm pixels in the tree-line band, sky / band fraction, cluster counts; clip duration in seconds | false clusters per minute |

How `terrain_sky` is made: sky = no depth hit in `depth/` (inf); other pixels are back-projected with the frame's K, R, t and called trees / vegetation when the
surface point is more than 2.5 m above the ground plane, otherwise ground. Pixels of drones and distractors (the depth there is the drone's) take the class of the nearest
non-object pixel. It is derived from depth, not from a rendered segmentation: low shrubs and grass under 2.5 m count as ground, and the far
hills / tree line at km distance as trees. Checked by eye on two real preview frames (flyby, sky + tree band + grass); not on a full clip.

Event latency rule: a scripted split is `resolved` at the first frame the two member sets are in different clusters for `event_hold` frames (after being in one); a scripted merge at
the first frame they are in one cluster for `event_hold` frames (after being apart). Simultaneous joins of several `converge` streams resolve to the same image frame.

Known gaps: sun glare (no sky has a sun disc in view by design; golden_hour, morning and dusk are the nearest strata, `strata.json` has `sun_glare: false`);
`confidence` and other detector outputs are not ground truth; the hand review of event frames the spec asks for has not been done; compute / FPS is measured on the
method side. Event timing of splits has a median image-vs-script latency of a few frames (see `event_latency.json`).

## 20-camera preview set (Dec 10)

`config/valset.json` has 20 more cameras on top of the 7 above (`inside_edge` and `high_far` unchanged) and a `preview_set` list of
`camera:weather` pairs covering 8 skies: the 5 above plus `morning`, `dusk` and `night`. 8 of the 20 are in or under the trees
(`trunks_look_up`, `gap_overhead`, `edge_branches`, `forest_floor`, `trunks_oblique`, `clearing_up`, `canopy_perch`, `deep_forest`).
New camera kind `in_forest` (inside the forest, searched for a spot with trunks and foliage around and the frame centre, where the
swarm is, open to the sky: `center_open`); `under_canopy` accepts `clearing_ids`, `az_choices` and `sun_free`. The searched tree cameras
store their result in `pin` (eye, target, placement), so the search is not repeated and the pose is fixed. Render them with
`valset_launch.py preview --pairs <camera:weather,...>`. Note: an output folder caches `config_used.json` and `cameras.json`; delete
both after changing cameras, otherwise the old poses are reused.

Each of the 20 cameras has one clip (table above) under the same sky as its approved preview frame, so all 8 skies appear across
the 33 clips (clear_midday 7, partly_cloudy 6, golden_hour 5, overcast 4, hazy_misty 4, morning 3, dusk 2, night 2; patterns:
enter 7, split 6, breakoff 6, cruise 5, peeloff 5, approach 4). Dry run of the 20 new clips at 60,000 drones: DRY_RUN_OK (each
clip has the swarm in frame; the enter clips start out of frame by design).


## Distant forest and horizon

The production scene is a 900 x 900 m park; outside it gen_fma_v2.py only has a flat, untextured plane (z = -3 m) out to 20 km.
From raised cameras (high_far, 45 m) that plane showed as a pale band of bare ground ending in a hard, straight edge against the
sky. `tools/far_forest.py` (config `far_forest`) adds, without changing gen_fma_v2.py: an 85 m band of real trees just outside
the park (~4,150 copies of the park's own forest trees: species, size, tint; a 350 m band of ~18,000 crashed Isaac Sim on the 12 GB GPU), then a forest-canopy surface out to 20 km whose near
edge sits below the band's tree tops (canopy height 15 m with crown-scale relief on a 12 m grid out to 3.5 km, rising into low irregular hills of up to ~140 m at 8-20 km, procedural canopy albedo texture generated
at run time), so trees meet the sky and the far silhouette is an uneven wooded ridge that the post's distance haze fades into the
sky colour. Camera poses are unchanged. `"far_forest": {"enabled": false}` turns it off.

## Weather / sky variants (real HDRIs only)

| Variant | HDRI (Poly Haven, 8k .hdr) | Sun (measured from the HDRI) | Post haze | Clips |
|---|---|---|---|---|
| `clear_midday` | `kloofendal_43d_clear_puresky` | elevation 42.9 deg, sun:sky 3.39 | 20 km | cruise__path_level, breakoff__edge_along, peeloff__under_canopy, approach__low_up |
| `partly_cloudy` | `kloofendal_48d_partly_cloudy_puresky` | 47.9 deg, 2.32 | 20 km | cruise__high_far, peeloff__low_up, enter__inside_edge |
| `overcast` | `kloofendal_overcast_puresky` | no sun disk: DistantLight off | 12 km | split__low_up, approach__path_level |
| `hazy_misty` | `kloofendal_28d_misty_puresky` | 28.5 deg, 0.19 (sun through mist) | 4 km | breakoff__path_level, enter__oblique |
| `golden_hour` | `syferfontein_6d_clear_puresky` | 5.8 deg, 0.84 (warm) | 15 km | split__oblique, enter__high_far |

| `morning` | `qwantani_sunrise_puresky` | no usable sun disk in the HDRI: a warm DistantLight at 3.5 deg, sun:sky 0.6, is put at the HDRI sun position | 12 km | preview set |
| `dusk` | `qwantani_dusk_2_puresky` | sun below the horizon: DistantLight off; the glow is kept out of the frame | 10 km, ev -1.2 | preview set |
| `night` | `qwantani_night_puresky` | moonless starry sky (de-sunned); a cool moonlight DistantLight at 38 deg, sun:sky 0.45, from out of frame; no moon disc | 25 km, ev -3 | preview set |

All are CC0 (https://polyhaven.com/license), page `https://polyhaven.com/a/<hdri>`, file
`https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/8k/<hdri>_8k.hdr`. "Pure sky" HDRIs contain only the sky, so the park ground is the
renderer's. `tools/fetch_sky.py` removes the sun disk (the repo's `desun()`, unchanged) and measures the sun; the renderer puts that
sun on a DistantLight. The film ISO of the field cameras is scaled by (1 + 3.385) / (1 + sun:sky ratio) so every weather is exposed
like the clear clip (the U-Net input is additionally metered by the post). Haze = the post's atmospheric visibility (no volumetric
fog in the renderer, which would cost path-tracing time). The variant is recorded per clip in `render_info.json` and `manifest.json`
(`weather`: name, hdri, source, licence; `light`: sun elevation / azimuth / intensity, dome rotation, ISO) and in the split.
The clip -> weather assignment is in `config/valset.json` (`clips[].weather`); `--weather <name>` renders the selected clips in
another variant (use a new `--out`). Previews: `--preview --weather all` (one frame per camera and variant) or e.g.
`--preview --weather overcast,golden_hour`, or `--preview --pairs camera:weather,camera:weather,...` for explicit pairs.
A variant may set `sun_override` (elevation, sun:sky ratio, colour) for an HDRI without a usable direct sun, and `keep_peak_out`
(the bright glow of a dusk HDRI is kept out of the frame like the sun). A camera may set `post_exp` (preview post exposure scale).

## Settings (config/valset.json)

* Default 60,000 drones (41 clips, each with its own count, see above), 2.0 m spacing, 200 frames per clip at 10 fps (20 s), 1920x1080. 41 clips = 8,200 frames.
* Path tracing: 32 spp x 8 subframes = 256 spp, 8 bounces, OptiX denoiser, 2k ground scans (same as the approved photoreal clip).
* Light: one weather variant per clip (see Weather), dome intensity 1323 on the de-sunned sky (irradiance normalised to 1), sun
  DistantLight at the HDRI sun's elevation with its colour and sun:sky ratio; clear_midday = the approved clip: elevation 42.926 deg,
  azimuth 343.091 deg, intensity 1868.08, film ISO 68.6 for the field cameras (metered exposure for the cameras under the trees).
* No light disc in view: the sun azimuth is chosen per camera so the sun is at least 0.6 x hfov + 12 deg from the view axis
  (`valset_spec.sun_az_for`, closest to 343.091 deg); the de-sunned HDRI patch sits on the same azimuth (dome rotation = azimuth + 360 u,
  measured for Kit's latlong dome); the production forest fill light `FillTop` (a 20 deg DistantLight pointing straight down that showed
  as a pale disc near the zenith of `under_canopy`) is switched off and its share moved to `FillCam`, which shines from behind the
  camera. `visibleInPrimaryRay = false` is also set on these lights (not verified that Kit honours it; the geometry above is what
  keeps the discs out).
* Drones: models cf2x, quadcopter, ARL; tints original, graphite, matte black -> 9 instanceable variants; model / tint per drone id
  are the same in every clip.
* Distractors (birds / planes / helicopters, level "few") have their own mask `masks_dx/` with ids 1..M; they never use drone ids.
* Post: shutter 1/100 s motion blur along each drone's image velocity, haze (visibility 20 km in clear weather, see Weather), chromatic aberration, lens softness,
  vignette, sensor noise, tone curve; exposure locked per clip on its middle frame.

Overrides: `--n` (one count for every clip, up to 1,000,000 as far as ids go), `--frames`, `--res WxH`, `--clips`. A changed count / frame count / resolution needs its own `--out` folder.

## On the render machine (Linux, 2x RTX 4090)

All commands from the repo root (the folder that holds `data_collection_v2/` and `validation_set_60k/`), on this branch.
Isaac Sim's python is `~/isaacsim/python.sh` (change with `--isaac`).

1. Assets (once): see `ASSETS.md`. If the scene assets are already in `data_collection_v2/assets/` nothing is needed.
   The 5 sky HDRIs (~340 MB) are downloaded once from Poly Haven by the first command. Without internet: upload the five `*_8k.hdr`
   files (see the Weather table) with MobaXterm SFTP into one folder (drag them into the SFTP panel on the left, e.g. into `~/skies`)
   and add `--sky-src ~/skies` to the first command.
2. Start a tmux session so the render survives a closed SSH window:
   ```
   tmux new -s valset
   ```
   Detach with **Ctrl+b then d**. Re-attach later with `tmux attach -t valset` (`tmux ls` lists sessions).
3. Dry run (no rendering: downloads / de-suns the sky, places the cameras, plans all 41 clips, prints what would run):
   ```
   bash validation_set_60k/scripts/run_valset.sh --dry-run
   ```
4. Preview: ONE frame per camera (7 images, clear_midday) before the full render, then one per weather on one camera:
   ```
   bash validation_set_60k/scripts/run_valset.sh --preview --gpu 0
   python3 validation_set_60k/tools/valset_launch.py preview --weather partly_cloudy,overcast,hazy_misty,golden_hour --cameras high_far --gpu 0
   ```
   Images: `validation_set_60k/out/preview/<weather>/<camera>.png` (download with MobaXterm SFTP). `--gpu 0,1` splits the previews over both GPUs.
   (`valset_launch.py` called directly needs `--isaac ~/isaacsim/python.sh` only if Isaac Sim is not at that default path.)
5. Full render, both GPUs (clips alternate between GPU 0 and GPU 1; one Isaac Sim process per GPU):
   ```
   bash validation_set_60k/scripts/run_valset.sh --gpu 0,1
   ```
   One GPU: `--gpu 0` or `--gpu 1`. Some clips only: `--clips split__low_up,peeloff__under_canopy`. List clips: `--list`.
   Stages: `--stage render`, `--stage post`, `--stage finalize` (default `all` = render, post, then label check + GT + manifests + split + mp4).
6. Resume: run the same command again. Frames whose `frames/<frame>.json` exists are not rendered again; post skips finished frames.
7. Progress: `python3 validation_set_60k/tools/valset_launch.py status` (add `--out` if you changed it); Isaac logs are in
   `out/logs/`, GPU memory every 30 s in `out/logs/vram_*.csv`, `nvidia-smi` in a second tmux window (Ctrl+b then c).

Small smoke test first (2,000 drones, one clip, frames 1-2, into `out_quick/`): `bash validation_set_60k/scripts/run_valset.sh --quick --gpu 0`.

## Output layout

```
out/
  config_used.json  cameras.json  plans/<clip>.json  logs/
  preview/<weather>/<camera>.png    (+ preview/<weather>/<camera>/ with the same files as a clip)
  clips/<pattern>__<camera>/
    rgb/<frame>.png                 U-Net input (camera-model post), 8-bit
    rgb_clean/ rgb_raw/ hdr/        without camera effects / renderer LDR / linear HDR (float16 .npy)
    masks/<frame>.npz               drone ids, uint32, lossless: np.load(p)["ids"] -> (H, W); 0 background, k = drone k (1..N);
                                    the same id is the same drone in every frame and clip
    masks_dx/<frame>.npz            distractor ids, uint32 (1..M, render_info.json "distractors"); separate id space, never in masks/
    masks16/<frame>.png             optional 16-bit PNG copy of masks/, written only when N + M <= 65,535 (config "mask_png16": auto / off)
    depth/<frame>.npz               distance to the image plane (m)
    drones/<frame>.npz              per drone (row k-1 = drone k): center_px, depth_m, in_image, mask_px, vel_px, pos_w, occl
    drones_static.npz               id, model, tint, span, group, motion arrays, event member ids
    frames/<frame>.json, frames.jsonl   camera K / R / t, counts (n_visible >= 4 px, n_ignore 1-3 px), distractors, timing, VRAM
    gt_v2/                          clusters.jsonl, drones_gt/<frame>.npz, lineage.json, stats.json
    gt_eval/                        occupancy/, density/, cluster_ids/, terrain_sky/, clusters_spec.jsonl, lineage_spec.json, event_latency.json, strata.json, summary.json
    render_info.json  manifest.json  label_check.json  post/  clip.mp4
  splits/validation.json  splits/validation_frames.txt
```

`manifest.json` holds the mask format and dtype (`mask_format`, `mask_dtype` = uint32, `mask_png16`, `mask_bytes_median`), the seed,
drone count, pattern, camera, weather variant (HDRI, source, licence), resolution, renderer and light settings, post settings, events,
label conventions, label-check result, GT statistics, timings and the code commit. `frames.jsonl` stays small (one line per frame);
per-drone arrays are in `drones/<frame>.npz` because 60,000 drones per JSON line would be ~7 MB per frame.

## Checks

* `tools/label_check.py <clip>`: uint32 mask of the clip resolution, every value 0 or 1..N (no id outside 1..N), the optional
  16-bit PNG (if present, only when N + M <= 65,535) identical to it, per-id
  pixel counts equal `drones/*.npz` and the frame JSON counts (>= 4 px visible, 1-3 px ignore), every pixel of id k lies near
  drone k's projected centre (catches id collisions / wrong mapping), distractor mask in range and never overlapping drone pixels,
  `frames.jsonl` equal to `frames/*.json`. Run by `finalize` on every clip.
* `tools/blur_check.py <clip> <frame>`: post with and without motion blur; PASS only if every moving drone in the mask changed,
  including all ids >= 1000 (the older post blurred ids 1..999 only).
* `tools/id_mapping_test.py --n 200000 --synthetic-clip /tmp/synth200k [--clip <clip_id>]`: offline id test at 60k / 200k / 500k (see Test results).

## Time and memory (estimates)

These are **estimates**, not measurements on the 4090s:

* Per frame at 1920x1080, 256 spp, park scene: measured on an RTX 3060 12 GB with 3,000 drones: ~56 s per steady frame (see Test
  results). An RTX 4090 is typically ~2-3x faster than a 3060 in path tracing, and 60,000 drones add per-frame label work
  (~2-5 s). **Estimate: about 25-60 s per frame on one 4090**, i.e. (earlier estimate for 60-frame clips) 2,460 frames at 60k ~ 17-41 h on one GPU, ~ 9-21 h on two (the 100k-500k clips cost more per frame, the 2k-30k clips less; not measured above 60k).
* Scene build per Isaac process (park + drones): a few minutes; 60,000 drones took ~130 s to author in the earlier drones-only
  scale test. Each clip is its own process, so this is paid 41 times (estimate: ~3 h in total).
* Post: a few seconds per frame per CPU process (`-j`). Disk: ~20 MB per frame measured at 3,000 drones (HDR .npy 12.4 MB, rgb 2.8 MB, rgb_clean / rgb_raw similar; estimate ~50-60 GB for 2,460 frames at the mixed counts, ~170-200 GB for 8,200 frames). A uint32 drone mask .npz is ~0.3 MB at 60k drones and ~1 MB at 200k (synthetic test, 1920x1080), 16-45 KB at 3,000 drones (rendered test).

VRAM:

* **60,000 drones in the park scene failed on the 12 GB RTX 3060** (out of device memory while authoring, between ~44,000 and
  46,000 drones). 60,000 drones without the park used ~5.9 GB there.
* The park scene alone at these settings uses ~9.8 GB on the 3060 (3,000 drones: ~10-11 GB peak).
* 100k-200k drones: the ids, masks, label check, blur and GT tools were tested offline at 200,000 (synthetic pixels); rendering that
  many drones in the park is untested on any GPU and will need more VRAM and host RAM than 60k.
* **60,000 drones in the park on a 24 GB RTX 4090 is untested.** Watch `out/logs/vram_*.csv` during the first clip. If it runs out
  of memory, reduce with `--n 40000` (new `--out`), or lower `VS_CHUNK` (default 2000 drones per authoring batch).
* Two GPUs: one process per GPU, pinned with Isaac Sim's `active_gpu` / `physics_gpu` (`tools/isaac_entry.py`). The pinning was
  only run on a single-GPU machine; check with `nvidia-smi` that both GPUs are busy.

## Test results (development machine, RTX 3060 12 GB, Windows)

All with 3,000 drones (60,000 in the park does not fit in 12 GB, see VRAM), 1920x1080, path tracing 256 spp, 8 bounces, denoiser.

* Timing: park build 210-245 s per Isaac process, drone authoring 14-19 s (3,000), first frame of a job 80-175 s (includes settle),
  steady clip frame ~56 s (render step ~50 s). VRAM peak 11.0-11.4 GB (authoring / rendering), ~9.4 GB after the park build.
* Clip `split__low_up`, frames 20-21: label check PASS (frame 21: 2,740 drone ids present, max id 3000, 0 count mismatches, 16-bit
  PNG copy identical); blur check PASS (2,740 / 2,740 drones blurred, incl. 1,835 / 1,835 ids >= 1000; the old rule would have
  blurred 905); manifest `mask_dtype` uint32. Sizes per frame: masks .npz ~32 KB, masks16 .png ~36 KB, masks_dx .npz ~8.5 KB,
  rgb 2.8 MB, hdr 12.4 MB, depth 62 KB, drones 88 KB.
* Previews (this version: weather variants, FillTop off, per-camera sun azimuth): 7 cameras in clear_midday + high_far in
  partly_cloudy, overcast, hazy_misty, golden_hour: label check PASS on all 11; blur check PASS on clear_midday/low_up
  (2,754 / 2,754 drones, 1,839 ids >= 1000). Visual check: no sun / light disc in any view; the pale FillTop disc of under_canopy is
  gone. Sun azimuth used: 343.091 deg except path_level (308.1) and oblique (13.1 in clear) where the sun would otherwise be near the frame.
* high_far horizon: the post treated depths > 10 km as sky (fixed in `post_fx.py`: sky = no hit or > 29 km), and the scene had only
  a flat bare plane with a straight edge beyond the park (fixed in the scene: see Distant forest and horizon).
  Checked on high_far overcast / golden_hour previews: no straight edge, trees then a hazy wooded ridge meet the sky. The far
  forest adds ~4,150 tree instances and a 63k-face mesh; VRAM peak on the 3060 rose to ~11.5 GB (3,000 drones), path-tracing
  step ~14 s vs ~8 s for a preview frame. The post also hazes anti-aliased silhouette pixels like the geometry next to them
  (no dark rim on the ridge).
* Offline id tests (synthetic masks, no rendering): 60,000 and 200,000 drones (134,465 ids > 65,535 present), all checks PASS;
  uint32 mask .npz ~0.33 MB (60k) / ~1 MB (200k) per frame.

* Swarm patterns (Dec 11, 3,000 drones, 1080p, path traced, 12 GB card, `preview --preview-clip`): converge (field_wide, morning, sphere; frames 1 / 19 / 60),
  flyby (oblique_far, clear, vee; frames 1 / 10 / 30 / 50), multi_breakoff (low_up, ring; frames 1 / 30 / 60) and split_merge (mast_golden, sheet; frames 1 / 30 / 60):
  label check PASS on all 13 frames, every drone mask uint32. Frame 1 of converge and flyby has no drone in view, as designed. The drones are small grey specks against the bright sky.
* Offline (no GPU): all 41 clips plan at their own counts without warnings (`dry-run`); id test PASS at 200k (converge, flyby, split_merge) and 500k; `build_eval_gt.py`
  run on synthetic clips (8,000 drones, 60 frames: split_merge and converge; 60k and 200k earlier): density sums to the number of in-image drones; label check PASS; scripted merge latency in the
  synthetic split_merge clip -3 frames (split +3), converge stream joins -3 to +2 frames. The terrain / sky mask was checked on real preview depth maps only (see above).

## Not tested

* Any clip render on a 12 GB card (crashes, see Hardware) and any clip at 100k+ drones; the clips with the new patterns at their counts.
* Anything on the 4090 machine: Linux paths, `run_valset.sh` end to end with Isaac Sim, two-GPU split, GPU pinning on a multi-GPU
  machine, 60,000 drones in the park (only the id logic was tested at 60k, offline), the time estimates above.
* Full 200-frame clips and all 41 clips (only preview frames and 2 frames of one clip were rendered); clips in the weather variants
  other than the high_far previews; the other 6 cameras in the 4 non-clear weathers.
* Whether Kit honours `visibleInPrimaryRay = false` on the lights (the discs are kept out by geometry; see Settings).
* 20-camera preview set (3,000 drones, 1080p, path traced): label check PASS on all 20 frames. horizon_vis 0.000 on all 20 cameras.
  Re-rendered after review: trunks_look_up and edge_branches (swarm hidden by leaves / a blocky trunk), deep_forest (blown sky, swarm
  behind branches; now looking up into an open gap), canopy_perch (swarm too small; 40 deg lens, aimed higher), long_lens (a nearby
  Red_Cedar looked like a smooth cone; yawed 4 deg), edge_along_high (a big tree covered half the frame; replaced by edge_field, facing
  the tree line, 24 deg up), mast_20m night (post exposure 0.20). Not verified: moire was only checked by eye.
