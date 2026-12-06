#!/usr/bin/env bash
# Runs tools/run_preset.sh <preset> (or tools/run_all.sh without an argument) inside NVIDIA's Isaac Sim container, headless. See VECTOR.md.
#   ./tools/run_docker.sh test_video | small | full | run | list | sc | sc_test | sc_list   same env as run_preset.sh (WEATHER, PATTERN, CAMS, ...)
# Runs as your own user (files stay yours; no sudo needed to clean up), HOME=/tmp inside. IMAGE (default nvcr.io/nvidia/isaac-sim:6.2.0, the tag in NVIDIA's container install guide for Isaac Sim 6.2), CACHE (default ~/.cache/isaac-docker: kit / shader caches kept between runs).
set -euo pipefail
PRESET=${1:-}
if [ "$PRESET" = list ] || [ "$PRESET" = sc_list ]; then exec "$(cd "$(dirname "$0")" && pwd)/run_preset.sh" "$PRESET"; fi
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$(dirname "$HERE")")      # repository root (contains data_collection_v1/ds_tools/ and data_collection_v2/)
IMAGE=${IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0}; CACHE=${CACHE:-$HOME/.cache/isaac-docker}
mkdir -p "$CACHE"/{kit,ov,pip,glcache,computecache,logs}
docker run --rm --gpus all --network host -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -e QUALITY -e SEQ_IDS -e NCAM -e FRAMES_SPLIT -e MASK_PASS -e TREE_CULL -e RENDERER -e PT_SPP -e PT_BOUNCES -e GRASS_PROFILE -e START -e END -e CHUNK -e FRAMES -e OUT -e PASSES -e SEED -e RT -e GRASS -e GRASS_MAX -e GROUND_MAT -e GROUND_RES -e FOREST_ISO -e FOREST_AMBIENT -e FOREST_GI -e CAM_H_MIN -e CAM_H_MAX -e WEATHER -e OVERLAY -e PATTERN -e CAMS -e VIEW -e DENSITY -e DISTRACTORS -e SKY_OVERRIDE -e OVERLAY_OVERRIDE -e ALL -e SPLIT \
  -e PY=/isaac-sim/python.sh \
  -v "$CACHE/kit":/isaac-sim/kit/cache -v "$CACHE/ov":/tmp/.cache/ov -v "$CACHE/pip":/tmp/.cache/pip \
  -v "$CACHE/glcache":/tmp/.cache/nvidia/GLCache -v "$CACHE/computecache":/tmp/.nv/ComputeCache -v "$CACHE/logs":/tmp/.nvidia-omniverse/logs \
  -v "$WT":/work -w /work/data_collection_v2 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e VIDEOS -e SET -e BATCH -e CAM_VIEW -e FRAMES_SC -e N_DRONES -e SPLIT_GROUPS -e SPLIT_GROUPS_SEQ -e MOTION_EVENT -e MOTION_EVENT_SEQ -e PRESET="$PRESET" --entrypoint bash "$IMAGE" -c '/isaac-sim/python.sh -m pip install --user -q opencv-python-headless imageio-ffmpeg >/dev/null 2>&1 || true; if [ -n "$PRESET" ]; then ./tools/run_preset.sh "$PRESET"; else ./tools/run_all.sh; fi'
