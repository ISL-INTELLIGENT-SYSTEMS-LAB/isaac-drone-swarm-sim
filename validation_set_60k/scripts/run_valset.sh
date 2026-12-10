#!/usr/bin/env bash
# Validation-set renders on a Linux GPU machine (Isaac Sim 4.x at ~/isaacsim). Run it inside tmux so it survives a dropped SSH session:
#   tmux new -s valset          # start a session (then run this script in it)
#   Ctrl+b then d               # detach; the render keeps running
#   tmux attach -t valset       # come back later
#
# usage: validation_set_60k/scripts/run_valset.sh [options]
#   --gpu 0 | 1 | 0,1      GPU(s); 0,1 splits clips (or preview cameras) across both GPUs, one Isaac process per GPU   (default 0)
#   --preview              ONE frame per camera (all 7 cameras) -> out/preview/<weather>/<camera>.png; look at these before the full render
#   --weather W            preview: weather variant(s) a,b or all (default clear_midday); render: override every clip's weather (use a new --out)
#                          variants: clear_midday partly_cloudy overcast hazy_misty golden_hour (config/valset.json "weather")
#   --dry-run              set up (sky, cameras, plans) and print what would run; no rendering
#   --quick                small smoke test: 2,000 drones, clip split__low_up, frames 1-2, into out_quick/
#   --clips a,b            only these clips (ids: pattern__camera, see `--list`)
#   --list                 list clips and seeds
#   --n N  --frames F  --res WxH   drone count (<= 1,000,000; masks are 32-bit) / frames per clip / resolution (a new --out is needed when these change)
#   --frame-list 1,2       render only these frames of each clip
#   --stage all|render|post|finalize   (default all: render -> post -> label check + GT + manifests + split)
#   --quality max|preview  max = path tracing (default, the dataset); preview = RTX real-time, check images only
#   --out DIR              output folder (default validation_set_60k/out)
#   --isaac PATH           Isaac Sim python (default ~/isaacsim/python.sh)
#   --sky-src DIR          folder with local copies of the weather HDRIs (*_8k.hdr, see ASSETS.md); otherwise downloaded once from Poly Haven
#   -j N                   CPU processes for the post (default 6)
# Resumable: re-run the same command; frames already on disk are skipped (render and post).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; PKG="$(dirname "$HERE")"; TOOLS="$PKG/tools"
GPUS="0"; PREVIEW=0; DRY=0; QUICK=0; LIST=0; STAGE="all"; OUT=""; ISAAC="${ISAAC_PY:-$HOME/isaacsim/python.sh}"; JOBS=6
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPUS="$2"; shift 2;; --preview) PREVIEW=1; shift;; --dry-run) DRY=1; shift;; --quick) QUICK=1; shift;; --list) LIST=1; shift;;
    --clips) EXTRA+=(--clips "$2"); shift 2;; --n) EXTRA+=(--n "$2"); shift 2;; --frames) EXTRA+=(--frames "$2"); shift 2;; --res) EXTRA+=(--res "$2"); shift 2;;
    --frame-list) EXTRA+=(--frame-list "$2"); shift 2;; --quality) EXTRA+=(--quality "$2"); shift 2;; --sky-src) EXTRA+=(--sky-src "$2"); shift 2;; --weather) EXTRA+=(--weather "$2"); shift 2;;
    --stage) STAGE="$2"; shift 2;; --out) OUT="$2"; shift 2;; --isaac) ISAAC="$2"; shift 2;; -j) JOBS="$2"; shift 2;;
    -h|--help) sed -n '2,28p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
if [[ $QUICK == 1 ]]; then EXTRA+=(--n 2000 --frames 3 --frame-list 1,2 --clips split__low_up); OUT="${OUT:-$PKG/out_quick}"; fi
OUT="${OUT:-$PKG/out}"; mkdir -p "$OUT/logs"
# python for the CPU steps: Isaac's python if it has numpy / scipy / Pillow, else python3
PY="${VS_PY:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$ISAAC" ]] && "$ISAAC" -c "import numpy, scipy, PIL" >/dev/null 2>&1; then PY="$ISAAC"; else PY="python3"; fi
fi
"$PY" -c "import numpy, scipy, PIL" || { echo "need numpy, scipy, Pillow for $PY (python3 -m pip install --user numpy scipy pillow)"; exit 2; }
L() { "$PY" "$TOOLS/valset_launch.py" "$@" --out "$OUT" --isaac "$ISAAC" "${EXTRA[@]}"; }
if [[ $LIST == 1 ]]; then VS_N="" "$PY" "$TOOLS/valset_spec.py" list; exit 0; fi
echo "== $(date '+%F %T')  out $OUT  gpus $GPUS  preview $PREVIEW  dry-run $DRY  stage $STAGE  python $PY  isaac $ISAAC"
[[ $DRY == 1 || -x "$ISAAC" ]] || { echo "Isaac Sim python not found: $ISAAC (use --isaac)"; exit 2; }
L setup
if [[ $DRY == 1 ]]; then
  if [[ $PREVIEW == 1 ]]; then L preview --gpu "${GPUS%%,*}" --dry-run; else L render --gpu "${GPUS%%,*}" --dry-run; fi
  L status; exit 0
fi
# GPU memory log (every 30 s) while this script runs
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 >> "$OUT/logs/vram_$(date +%Y%m%d_%H%M%S).csv" 2>/dev/null &
  SMI=$!; trap 'kill $SMI 2>/dev/null || true' EXIT
fi
IFS=',' read -r -a GL <<< "$GPUS"; NG=${#GL[@]}
run_on_gpus() {   # $1 = preview|render: one process per GPU, each takes every NG-th clip / camera
  local pids=() rc=0 i
  for i in "${!GL[@]}"; do
    if [[ $NG -gt 1 ]]; then L "$1" --gpu "${GL[$i]}" --shard "$i/$NG" --keep-going > "$OUT/logs/$1_gpu${GL[$i]}_driver.log" 2>&1 & pids+=($!); echo "gpu ${GL[$i]}: $OUT/logs/$1_gpu${GL[$i]}_driver.log"
    else L "$1" --gpu "${GL[$i]}" --keep-going || rc=$?; fi
  done
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  return $rc
}
if [[ $PREVIEW == 1 ]]; then
  run_on_gpus preview; L status; echo "preview images: $OUT/preview/<weather>/<camera>.png"; exit 0
fi
RC=0
if [[ $STAGE == all || $STAGE == render ]]; then run_on_gpus render || RC=$?; fi
if [[ $STAGE == all || $STAGE == post ]]; then L post -j "$JOBS" || RC=$?; fi
if [[ $STAGE == all || $STAGE == finalize ]]; then L finalize --mp4 || RC=$?; fi
L status
echo "== done $(date '+%F %T') exit $RC"
exit $RC
