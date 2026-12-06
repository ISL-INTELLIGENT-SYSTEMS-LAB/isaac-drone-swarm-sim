"""Clean showcase stills of the forest-field scene (scene alone, each drone model, each distractor, a mixed shot, one view in 8 weather settings).
Builds the exact dataset scene with gen_fma_v2.py (FMA_SHOWCASE=1), one camera, then runs showcase_stills.py.
python showcase.py [out_dir (default <root>/showcase)]   env: SHOW_W / SHOW_H (1600 x 900), SHOW_RT (16)"""
import os, sys, runpy
os.environ["FMA_SHOWCASE"] = "1"; os.environ.setdefault("NCAM", "1")
if len(sys.argv) > 1: os.environ["SHOW_OUT"] = os.path.abspath(sys.argv[1])
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_fma_v2.py"), run_name="__main__")
