#!/usr/bin/env bash
# One-command presets (Linux, headless). PY = Isaac Sim python (python.sh). QUALITY=max unless QUALITY=preview.
#   ./tools/run_preset.sh list         available weather, patterns, camera rigs, and the 72 sequences
#   ./tools/run_preset.sh test_video   short varied test (4 sequences: horizon_split, out_of, through_trees in the trees, groups looking up;
#                                      clear / cloudy+fog / dusk / overcast+fog; field and in-trees cameras; 2 cameras, 40 or 80 frames)
#                                      -> mp4 + GT mp4 per sequence, full GT, distractors on
#   ./tools/run_preset.sh small        11 sequences, 4 cameras, full length, train 7 / val 2 / test 2, field + in-trees, several
#                                      patterns and weathers, distractors on, full individual + cluster GT
#   ./tools/run_preset.sh full         all 72 sequences (same as run_all.sh)
#   ./tools/run_preset.sh run          pick your own: PATTERN= CAMS= WEATHER= VIEW= DENSITY= SEQ_IDS=  (first match, or ALL=1)
# Distractors (birds / planes / helicopters) are on in test_video, small and run ("few" or "many"), labelled separately
# (masks_all/, gt/gt_distractors.txt, frames.jsonl "distractors"); they are never members of a cluster.
# Resumable: run the same command again, finished sequences (meta.json) are skipped.
set -euo pipefail
PRESET=${1:-${PRESET:-}}; if [ -z "${PY:-}" ]; then if command -v python3 >/dev/null 2>&1; then PY=python3; elif command -v python >/dev/null 2>&1; then PY=python; else PY=python; fi; fi; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
export OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 QUALITY=${QUALITY:-max} MASK_PASS=${MASK_PASS:-same}
LIST_PY="$PY $HERE/fma_catalog.py"
case "$PRESET" in
  list|help|-h|--help)
    $PY "$HERE/fma_catalog.py" list; exit 0;;
  test_video)
    OUT=${OUT:-out/test_video}
    export SEQ_IDS=${SEQ_IDS:-$($PY -c "import sys; sys.path.insert(0,'$HERE'); import fma_catalog as C; print(','.join(C.TEST_VIDEO))")}
    export NCAM=${NCAM:-2} FRAMES=${FRAMES:-40} FRAMES_SPLIT=${FRAMES_SPLIT:-80} DISTRACTORS=${DISTRACTORS:-on};;
  small)
    OUT=${OUT:-out/small}
    export NCAM=${NCAM:-4} DISTRACTORS=${DISTRACTORS:-on}
    export SEQ_IDS=${SEQ_IDS:-$($PY -c "import sys; sys.path.insert(0,'$HERE'); import fma_catalog as C; print(','.join(C.SMALL))")};;
  full)
    exec env OUT=${OUT:-data} END=${END:-72} "$HERE/run_all.sh";;
  run)
    OUT=${OUT:-out/run}
    export SEQ_IDS=${SEQ_IDS:-$($PY "$HERE/fma_catalog.py" pick)}
    export DISTRACTORS=${DISTRACTORS:-on} NCAM=${NCAM:-4}
    echo "run: SEQ_IDS=$SEQ_IDS  WEATHER=${WEATHER:-} OVERLAY=${OVERLAY:-} PATTERN=${PATTERN:-} CAMS=${CAMS:-} DISTRACTORS=$DISTRACTORS NCAM=$NCAM";;
  *)
    echo "usage: $0 list | test_video | small | full | run"; echo "  list          weather, patterns, camera rigs, 72 sequences"
    echo "  test_video    short varied test (field + in-trees, several weathers and patterns) -> mp4 + GT"
    echo "  small         11-sequence dataset, 4 cameras, train/val/test"
    echo "  full          all 72 sequences"
    echo "  run           PATTERN= CAMS= WEATHER= VIEW= DENSITY= SEQ_IDS=  (ALL=1 for every match)"
    exit 2;;
esac
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT";; esac; export OUT; mkdir -p "$OUT" "$ROOT/logs"
LOG="$ROOT/logs/preset_${PRESET}.log"; echo "rendering $PRESET (QUALITY=$QUALITY) -> $OUT, log $LOG"
echo "SEQ_IDS=$SEQ_IDS NCAM=${NCAM:-} FRAMES=${FRAMES:-} FRAMES_SPLIT=${FRAMES_SPLIT:-} WEATHER=${WEATHER:-} DISTRACTORS=${DISTRACTORS:-}"
"$PY" "$HERE/gen_fma_v2.py" > "$LOG" 2>&1 || { echo "render failed, see $LOG"; exit 1; }
"$PY" "$HERE/make_index.py" "$OUT"
IFS=, read -ra SEQS <<< "$SEQ_IDS"
"$PY" "$HERE/validate.py" "$OUT" "$OUT/checks" --frames 0,-1 || echo "validate reported problems: see $OUT/checks"
if [ "$PRESET" = test_video ] || [ "$PRESET" = run ]; then
  for seq in "${SEQS[@]}"; do
    [ -d "$OUT/$seq" ] || continue
    n=${NCAM:-1}; i=0; while [ $i -lt $n ]; do
      [ -d "$OUT/$seq/cam$i" ] && "$PY" "$HERE/make_video.py" "$OUT/$seq" --cam $i --out "$OUT" || true
      i=$((i+1))
    done
  done
fi
echo "done: $OUT"
