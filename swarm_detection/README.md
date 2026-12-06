# swarm_detection

D5 U-Net + E3 cluster extraction + T2 cluster tracker. Results and pictures: [top-level README](../README.md#results).

## Files

| File | What it does |
|---|---|
| `unet_d5.py` | D5 model (segmentation_models_pytorch U-Net, ResNet34 encoder, 2 outputs: occupancy logits, density x S) and inference helpers |
| `train_unet.py` | Training script used for the checkpoint (counting_v1 still frames from `data_collection_v1`) |
| `e3.py` | E3 cluster extraction and presets (`legacy`, `strict`, `strict_peel`) |
| `tracker.py` | T2 tracker (`ClusterTracker`): persistent ids, split / merge events |
| `infer.py` | Runs the U-Net on a rendered sequence, saves `maps_unet.npz` and the inference speed |
| `run_eval.py` | Scores before (E3 per-frame), T2, and T2+peel on rendered sequences from saved maps |
| `evaluate.py`, `gt_io.py` | Metrics and GT loading used by `run_eval.py` |
| `sweep_peel.py` | Picks the `strict_peel` small-blob settings on odd frames of the tuning sequence |
| `make_summary.py` | Builds `results/summary.json` and the README tables |
| `overlay.py` | Tracker overlay MP4, GIF and side-by-side stills |
| `results/` | `summary.json` (all numbers in the README), `tables.md`, `sweep_peel.json` |
| `media/` | Pictures and videos used in the README |

## Setup

```bash
pip install -r requirements.txt      # torch with CUDA: see pytorch.org
```

Tested with Python 3.11, torch 2.6.0+cu124, segmentation-models-pytorch 0.6.0, OpenCV 5.1, shapely 2.2, scikit-learn 1.9 on an RTX 3060.
The checkpoint `unet_d5_best.pt` (93 MB, 26k iterations) is not in the repo; ask the lead for it.

## Run on a rendered sequence

A sequence folder is what `data_collection_v2` writes: `meta.json` and `cam0/` (`rgb/`, `frames.jsonl`, `clusters.jsonl`, `clusters_gt.jsonl`, `cluster_lineage.json`).

```bash
# 1. U-Net maps (about 45 ms per frame on an RTX 3060)
python infer.py --seq-dir <render>/<seq> --ckpt <path>/unet_d5_best.pt --out <maps>/<seq>/maps_unet.npz

# 2. (optional) re-pick the small peel-off settings on the odd frames of the tuning sequence
python sweep_peel.py --seq-dir <render>/demo_path_clear_split --maps <maps>/demo_path_clear_split/maps_unet.npz --out results/sweep_peel.json

# 3. score before / T2 / T2+peel, fit the count scale on the odd frames of --tune-seq
python run_eval.py --render-root <render> --maps-root <maps> --out <out> \
    --seqs demo_path_clear_split,vipl19_lowup_split3,vipl19_oblique_splitmerge,vipl19_far_a_splitmerge,vipl19_field_b_split5,vipl19_orig_drastic_split \
    --peel-json results/sweep_peel.json
python make_summary.py --results <out> --out results/summary.json --seqs <same list>

# 4. overlay video, GIF and stills
python overlay.py --seq-dir <render>/<seq> --maps <maps>/<seq>/maps_unet.npz --out-dir <dir> --ffmpeg ffmpeg --count-scale 0.869 --stills 60,100 --gif
```

## Use it on live frames

```python
from unet_d5 import load_net, infer_frame
from e3 import E3_PRESETS, extract
from tracker import ClusterTracker

net, S = load_net('unet_d5_best.pt')
cfg = E3_PRESETS['strict_peel']            # or 'strict' (no small peel-off clusters)
trk = ClusterTracker(small_move=cfg['small_move'], small_confirm=cfg['small_confirm'])
for f, img_rgb in enumerate(frames, start=1):   # HxWx3 uint8, RGB
    occ, den = infer_frame(net, S, img_rgb)
    tracks = trk.step(f, extract(occ, den, cfg))  # [{id, poly, centroid, count, small, trail}]
    count = den.sum() * 0.869                     # calibrated drone count
events = trk.events                                # [{type: split|merge, frame, confirm, parent/children or parents/child}]
```

## Settings

E3 presets (`e3.py`):

| Preset | Occupancy | Link | Min drones | Min peak density | Min area | Small blobs |
|---|---|---|---|---|---|---|
| legacy | 0.5 | 10 px | 3 | - | - | - |
| strict | 0.6 | 10 px | 3 | 0.025 | 160 px | - |
| strict_peel | 0.6 | 10 px | 3 | 0.025 | 160 px | >= 30 px, >= 1 drone, within 80 px of a large cluster; tracked only after 2 frames and >= 4 px of motion |

T2 tracker (`tracker.py`, defaults, not tuned): IoU >= 0.05 to match (else centroid gate max(25 px, 0.5 x sqrt(outline area))), split if a new cluster touches or is within 40 px of a matched track, 2 frames to confirm a split or a merge, unmatched tracks kept 3 frames. Id policy follows the `data_collection_v2` GT lineage: ids are never reused, the largest part of a split keeps the parent id, a merge gets a new id.

Count: integrated density x 0.869. The scale was fitted on the odd frames of `demo_path_clear_split` (mean abs error there 72 -> 50 drones per frame); counting only inside the occupancy mask or inside clusters did worse.

## Metrics

- **Cluster F1:** predicted cluster outlines vs GT cluster outlines (`clusters.jsonl`), polygon IoU >= 0.3, GT clusters with >= 3 visible drones. Small peel-off clusters (1-2 drones) have no GT cluster to match, so they are scored separately (hit = contains a visible GT drone).
- **ID switches:** each GT cluster in `clusters_gt.jsonl` (persistent ids, >= 3 visible drones) is matched to an output cluster per frame (IoU >= 0.3); a switch is counted when its matched output id changes.
- **Scripted events found (condition rule, same as earlier reports):** first frame >= scripted - 5 where, for 2 frames in a row, most of the split-off drones sit in a different cluster than the rest (split), or both groups sit in the same cluster (merge). The GT oracle applies the same rule to single-linkage groups of the GT drone boxes.
- **T2 events matched to the script:** a T2 split event (start >= scripted - 5) whose two child ids hold most of the two scripted groups at the confirm frame; a T2 merge event (start >= scripted - 20, since outlines touch in the image before the scripted 3D merge) whose two parent ids held the two groups the frame before.
- **FPS:** U-Net inference + E3 + T2 per frame (U-Net time for the five `vipl19_*` sequences was measured in the previous run with the same checkpoint; the demo sequence was re-measured).

## Ground truth v2 (image space)

The exported GT clustered every projected drone centre, including drones hidden by trees or covering 0 px, with a fixed 26.7 px gap. `gt_v2/` rebuilds the GT from the renderer's instance masks: each drone gets a visible / ignore (1-3 px) / occluded / unresolved state, and clusters use only drones with visible pixels, linked with the same r = 10 operator as E3. It also adds persistent ids with lineage, and image-space split and merge frames next to the scripted 3D frames. Definitions are in [gt_v2/GT_SPEC.md](gt_v2/GT_SPEC.md), and old-GT vs v2 scores are in [results/gt_v2/rescore_tables.md](results/gt_v2/rescore_tables.md). The per-frame GT files (about 43 MB for 6 sequences) are not in the repo. Rebuild them with `gt_v2/build_gt_v2.py`.
