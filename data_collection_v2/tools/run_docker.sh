#!/usr/bin/env bash
# Runs tools/run_all.sh inside NVIDIA's Isaac Sim container (headless). See VECTOR.md. Same env variables as run_all.sh.
# Runs as your own user (files stay yours; no sudo needed to clean up), HOME=/tmp inside. IMAGE (default nvcr.io/nvidia/isaac-sim:6.2.0, check the tag), CACHE (default ~/.cache/isaac-docker: kit / shader caches kept between runs).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$(dirname "$HERE")")      # repository root (contains data_collection_v2/ and ds_tools/)
IMAGE=${IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0}; CACHE=${CACHE:-$HOME/.cache/isaac-docker}
mkdir -p "$CACHE"/{kit,ov,pip,glcache,computecache,logs}
docker run --rm --gpus all --network host -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -e START -e END -e CHUNK -e FRAMES -e OUT -e PASSES -e SEED -e RT -e GRASS -e GRASS_MAX -e CAM_H_MIN -e CAM_H_MAX \
  -e PY=/isaac-sim/python.sh \
  -v "$CACHE/kit":/isaac-sim/kit/cache -v "$CACHE/ov":/tmp/.cache/ov -v "$CACHE/pip":/tmp/.cache/pip \
  -v "$CACHE/glcache":/tmp/.cache/nvidia/GLCache -v "$CACHE/computecache":/tmp/.nv/ComputeCache -v "$CACHE/logs":/tmp/.nvidia-omniverse/logs \
  -v "$WT":/work -w /work/data_collection_v2 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  --entrypoint bash "$IMAGE" -c '/isaac-sim/python.sh -m pip install --user -q opencv-python-headless >/dev/null 2>&1 || true; ./tools/run_all.sh'
