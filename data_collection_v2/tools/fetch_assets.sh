#!/usr/bin/env bash
# Linux version of fetch_assets.ps1 (e.g. on the lab GPU machine). PY = Python with Isaac Sim (pxr) and opencv-python / numpy / pillow.
# Set PY to Isaac Sim's python.sh in this terminal (default is plain python). Some Isaac Sim installs only expose pxr after
# SimulationApp starts; if a direct import fails, the USD fetch scripts are run inside a headless Kit process.
set -euo pipefail
PY=${PY:-python}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
mkdir -p "$ROOT/assets/polyhaven"

run_usd_fetches() {
  "$PY" "$HERE/fetch_vegetation.py"
  "$PY" "$HERE/fetch_polyhaven_models.py"
  "$PY" "$HERE/fetch_ground_textures.py" "${GROUND_RES:-4k}"     # assets/ground: PBR ground scans (CC0); 4k for QUALITY=max (default), GROUND_RES=2k for previews only
}

if "$PY" -c "from pxr import UsdUtils" >/dev/null 2>&1; then
  run_usd_fetches
else
  if ! "$PY" -c "import isaacsim" >/dev/null 2>&1; then
    echo "fetch_assets.sh: $PY cannot import isaacsim or pxr." >&2
    echo "In this terminal, export PY to Isaac Sim's python.sh, then rerun ./tools/fetch_assets.sh" >&2
    exit 1
  fi
  echo "pxr is not importable yet; starting a headless Isaac Sim so the USD fetch scripts can run."
  export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
  FETCH_HERE="$HERE" FETCH_GROUND_RES="${GROUND_RES:-4k}" "$PY" - <<'PY'
import os, sys, runpy
here = os.environ["FETCH_HERE"]
ground_res = os.environ["FETCH_GROUND_RES"]
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
try:
    def run(script, args=()):
        path = os.path.join(here, script)
        old = sys.argv
        sys.argv = [path, *args]
        print("running", script, flush=True)
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        finally:
            sys.argv = old

    run("fetch_vegetation.py")
    run("fetch_polyhaven_models.py")
    run("fetch_ground_textures.py", [ground_res])
finally:
    app.close()
PY
fi

for id in aerial_grass_rock grass_ground leafy_grass park_dirt; do
  dst="$ROOT/assets/polyhaven/${id}_2k.jpg"
  [ -f "$dst" ] || curl -sf -o "$dst" "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/$id/${id}_diff_2k.jpg"
done
"$PY" "$HERE/make_park.py" "$ROOT/assets/polyhaven" "$ROOT/assets/park" 8192
