# Running data collection v2 on the lab GPU machine (Vector)

What is known about the machine: Ubuntu, one GPU with 24 GB, no sudo, Docker works, no display (headless), Isaac Sim is already set up,
reached over SSH (e.g. MobaXterm). Items marked **(check)** are assumptions; confirm them on the machine before a long run.

## 1. Get the code and assets

```bash
git clone -b data-collection-v2 <repo-url> isaac-drone-swarm-sim && cd isaac-drone-swarm-sim/data_collection_v2
export PY=<python of the Isaac Sim install>      # (check) e.g. ~/isaacsim/python.sh, or the python of a pip install of isaacsim 6.2
$PY -m pip install --user opencv-python-headless   # make_park.py needs cv2 (numpy / pillow come with Isaac Sim)
./tools/fetch_assets.sh                             # ~250 MB of NVIDIA trees / grass / shrubs + Poly Haven textures, builds the 8192 px ground
```

`ds_tools/common.py` (drone kit) is found one folder up; otherwise `export REPO_TOOLS=/path/to/ds_tools`.
Sky HDRIs and the drone models are streamed from NVIDIA's public content server at render time, so the machine needs outbound HTTPS **(check)**.

## 2. Smoke test (about 10 minutes)

```bash
START=0 END=9 FRAMES=8 OUT=smoke ./tools/run_all.sh          # one sequence per view x density
$PY tools/validate.py smoke checks_smoke --previews horizon_medium_00
$PY tools/previews_v2.py smoke checks_smoke
```

Look at `logs/gen_0-6.log`: the `ready vram` line and `vram peak` in every `DONE` line give the GPU memory in MB.

## 3. Full run

24 GB should fit the single pass (all ~5,200 instanced trees with instance segmentation). On the 12 GB PC this ran out of memory, so the
split mode exists:

```bash
# single pass (default)
nohup ./tools/run_all.sh > logs/run_all.out 2>&1 &
# or, if a single pass runs out of GPU memory: rgb pass + masks pass per chunk (masks pass renders only the trees inside the camera frusta)
PASSES=split nohup ./tools/run_all.sh > logs/run_all.out 2>&1 &
```

Keep the run alive after logging out of SSH with `nohup` (above), `tmux` or `screen` **(check that one exists)**. The run is resumable:
start the same command again and finished sequences (`meta.json`) are skipped; in split mode, sequences with `<seq>_rgbpass/rgb_done.json`
go straight to the masks pass. Run one Isaac process at a time (a second one ran out of GPU memory before).

## 4. Docker instead of the local install (optional)

If the local install is missing or broken, `tools/run_docker.sh` runs the same thing in NVIDIA's Isaac Sim container
(`nvcr.io/nvidia/isaac-sim:6.2.0` **(check the tag; pulling needs an NGC login, `docker login nvcr.io`)**). Needs the NVIDIA container toolkit
(`docker run --gpus all ...` must work; **check** with `docker run --rm --gpus all ubuntu nvidia-smi`). No sudo needed when the user is in the `docker` group.

```bash
./tools/run_docker.sh                       # full run, single pass
PASSES=split START=0 END=9 FRAMES=8 OUT=smoke ./tools/run_docker.sh
```

## 5. Check and copy back

```bash
$PY tools/make_index.py data && $PY tools/validate.py data checks --frames 0,30,-1
du -sh data                                  # about 150-200 MB per sequence
```

Copy `data/` with `rsync -a --partial` or the MobaXterm SFTP panel. Do not copy `cache/` (USD stage cache) or `logs/`.

## Settings

| variable | default | meaning |
|---|---|---|
| `MASK_PASS` | `same` | `same` / `rgb` / `masks` (see `gen_fma_v2.py` header); `run_all.sh` sets it from `PASSES` |
| `TREE_CULL` | `none` (`frustum` in the masks pass) | render only the trees that can appear in a camera |
| `GRASS` | `1` | 3D grass and undergrowth (`0`: ground texture only) |
| `GRASS_MAX` | `250000` | cap on grass clumps per sequence (typical: 3k-45k) |
| `FRAMES`, `SEED`, `RT`, `SEQ_START`, `SEQ_END`, `CAM_H_MIN`, `CAM_H_MAX` | see `DATA_COLLECTION.md` | |
