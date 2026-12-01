#!/usr/bin/env bash
# One-command presets (Linux, headless). PY = Isaac Sim python (python.sh). Every preset renders at QUALITY=max unless QUALITY=preview.
#   ./tools/run_preset.sh test_video  [OUT=out/test_video]   horizon_split_medium_05 (clear sky, few distractors), camera 0 only, 150 frames -> mp4 + mp4 with GT drawn + full GT
#   ./tools/run_preset.sh small       [OUT=out/small]        9 horizon_split sequences (3 densities, varied sky / weather / cameras),
#                                                            train 6 / val 1 / test 2 by sequence, 4 cameras, full individual + cluster GT
#   ./tools/run_preset.sh full        [OUT=data]             all 72 sequences (same as run_all.sh)
# Distractors (birds / planes / helicopters) are always on in horizon_split ("few" or "many"), labelled separately
# (masks_all/, gt/gt_distractors.txt, frames.jsonl "distractors"); they are never members of a cluster.
# Resumable: run the same command again, finished sequences (meta.json) are skipped.
set -euo pipefail
PRESET=${1:-${PRESET:-}}; PY=${PY:-python}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
export OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 QUALITY=${QUALITY:-max} MASK_PASS=${MASK_PASS:-same}
case "$PRESET" in
  test_video) OUT=${OUT:-out/test_video}; export SEQ_IDS=${SEQ_IDS:-horizon_split_medium_05} NCAM=${NCAM:-1};;
  small)      OUT=${OUT:-out/small}; export NCAM=${NCAM:-4} SEQ_IDS=${SEQ_IDS:-horizon_split_sparse_00,horizon_split_medium_00,horizon_split_dense_00,horizon_split_sparse_01,horizon_split_medium_01,horizon_split_dense_02,horizon_split_medium_04,horizon_split_medium_05,horizon_split_dense_05};;
  full)       exec env OUT=${OUT:-data} END=${END:-72} "$HERE/run_all.sh";;
  *) echo "usage: $0 test_video | small | full"; exit 2;;
esac
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT";; esac; export OUT; mkdir -p "$OUT" "$ROOT/logs"
LOG="$ROOT/logs/preset_${PRESET}.log"; echo "rendering $PRESET (QUALITY=$QUALITY) -> $OUT, log $LOG"
"$PY" "$HERE/gen_fma_v2.py" > "$LOG" 2>&1 || { echo "render failed, see $LOG"; exit 1; }
"$PY" "$HERE/make_index.py" "$OUT"
IFS=, read -ra SEQS <<< "$SEQ_IDS"
"$PY" "$HERE/validate.py" "$OUT" "$OUT/checks" --frames 0,-1 || echo "validate reported problems: see $OUT/checks"
if [ "$PRESET" = test_video ]; then "$PY" "$HERE/make_video.py" "$OUT/${SEQS[0]}" --cam 0 --out "$OUT"; fi
echo "done: $OUT"
