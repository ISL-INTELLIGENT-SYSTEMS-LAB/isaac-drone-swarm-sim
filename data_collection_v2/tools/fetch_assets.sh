#!/usr/bin/env bash
# Linux version of fetch_assets.ps1 (e.g. on the lab GPU machine). PY = Python with Isaac Sim (pxr) and opencv-python / numpy / pillow.
set -euo pipefail
PY=${PY:-python}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
mkdir -p "$ROOT/assets/polyhaven"
"$PY" "$HERE/fetch_vegetation.py"
"$PY" "$HERE/fetch_polyhaven_models.py"
"$PY" "$HERE/fetch_ground_textures.py" "${GROUND_RES:-4k}"     # assets/ground: PBR ground scans (CC0); 4k for QUALITY=max (default), GROUND_RES=2k for previews only
for id in aerial_grass_rock grass_ground leafy_grass park_dirt; do
  dst="$ROOT/assets/polyhaven/${id}_2k.jpg"
  [ -f "$dst" ] || curl -sf -o "$dst" "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/$id/${id}_diff_2k.jpg"
done
"$PY" "$HERE/make_park.py" "$ROOT/assets/polyhaven" "$ROOT/assets/park" 8192
