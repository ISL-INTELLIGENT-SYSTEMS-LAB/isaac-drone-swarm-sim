"""Starts data_collection_v2/tools/gen_fma_v2.py (unchanged) pinned to one GPU: wraps isaacsim.SimulationApp so the app config gets
active_gpu / physics_gpu = VS_GPU and multi_gpu = False, then runs the generator as __main__ (its showcase hook runs render_clip.py).
VS_GPU unset or < 0: no pinning (Isaac Sim default)."""
import os, sys, runpy
GEN = os.environ["VS_GEN"]; GPU = int(os.environ.get("VS_GPU", "-1"))
if GPU >= 0:
    import isaacsim
    _SA = isaacsim.SimulationApp
    def _pinned(launch_config=None, *a, **k):
        cfg = dict(launch_config or {}); cfg["active_gpu"] = GPU; cfg["physics_gpu"] = GPU; cfg["multi_gpu"] = False
        print("isaac_entry: SimulationApp pinned to GPU", GPU, flush=True)
        return _SA(cfg, *a, **k)
    isaacsim.SimulationApp = _pinned
sys.argv = [GEN]
runpy.run_path(GEN, run_name="__main__")
