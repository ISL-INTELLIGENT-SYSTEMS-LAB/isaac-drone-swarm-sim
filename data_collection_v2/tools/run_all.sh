#!/usr/bin/env bash
# Linux version of run_all.ps1: runs gen_fma_v2.py in chunks (one Isaac Sim process per chunk). Resumable.
#   PY=<isaac python> START=0 END=72 CHUNK=6 FRAMES=60 OUT=data PASSES=single|split ./tools/run_all.sh
# PASSES=single : one pass per chunk with every output (needs ~16+ GB GPU memory with all trees; fine on 24 GB, see VECTOR.md)
# PASSES=split  : per chunk an rgb pass (MASK_PASS=rgb) then a masks pass (MASK_PASS=masks, frustum-culled trees)
set -uo pipefail
PY=${PY:-python}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
START=${START:-0}; END=${END:-72}; CHUNK=${CHUNK:-6}; PASSES=${PASSES:-single}
export OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 FRAMES=${FRAMES:-60}
OUT=${OUT:-data}; case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT";; esac; export OUT
mkdir -p "$ROOT/logs"
for ((s=START; s<END; s+=CHUNK)); do
  e=$(( s + CHUNK < END ? s + CHUNK : END )); export SEQ_START=$s SEQ_END=$e
  if [ "$PASSES" = split ]; then
    for p in rgb masks; do echo "chunk $s-$e pass $p"; MASK_PASS=$p "$PY" "$HERE/gen_fma_v2.py" > "$ROOT/logs/gen_${s}-${e}_$p.log" 2>&1 || echo "chunk $s-$e $p failed (see log)"; done
  else
    echo "chunk $s-$e"; MASK_PASS=same "$PY" "$HERE/gen_fma_v2.py" > "$ROOT/logs/gen_${s}-${e}.log" 2>&1 || echo "chunk $s-$e failed (see log)"
  fi
done
"$PY" "$HERE/make_index.py" "$OUT"
# videos: <OUT>/videos/<seq>_cam<k>.mp4 and <seq>_cam<k>_gt.mp4 (VIDEOS=0 skips)
if [ "${VIDEOS:-1}" != 0 ]; then
  "$PY" "$HERE/make_videos.py" "$OUT" || echo "videos: some failed or no ffmpeg (pip install --user imageio-ffmpeg); the rendered data is fine"
fi
echo finished
