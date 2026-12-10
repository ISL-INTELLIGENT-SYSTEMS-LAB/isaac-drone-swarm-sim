# Assets for validation_set_60k (not stored in git)

Nothing large is committed. The package uses the same scene assets as `data_collection_v2` plus five sky HDRIs (one per weather variant).

| What | Where it goes | Source / licence | How to get it |
|---|---|---|---|
| Park scene: trees (52 prototypes), grass + undergrowth, ground scans, Poly Haven models, park maps | `data_collection_v2/assets/{trees,grass,ground,ph_models,polyhaven,park/*.npy,*.npz,*.jpg}` | see `data_collection_v2/assets/ASSETS.md` | `PY=~/isaacsim/python.sh GROUND_RES=2k data_collection_v2/tools/fetch_assets.sh` (the same assets the data_collection_v2 renders use; the config renders with 2k ground scans). Or upload an existing copy of the `assets` folder with MobaXterm SFTP. |
| Skies: 5 Poly Haven pure-sky 8k HDRs (~55-75 MB each, ~340 MB): `kloofendal_43d_clear_puresky`, `kloofendal_48d_partly_cloudy_puresky`, `kloofendal_overcast_puresky`, `kloofendal_28d_misty_puresky`, `syferfontein_6d_clear_puresky` | `validation_set_60k/assets/skies/` | CC0 (https://polyhaven.com/license); pages `https://polyhaven.com/a/<name>` | Downloaded automatically by the first `setup` / `preview` / `render` from `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/8k/<name>_8k.hdr` (`python3 validation_set_60k/tools/fetch_sky.py --weather all` does it on its own). No internet on the render machine: upload the five files with MobaXterm SFTP into one folder and pass `--sky-src <folder>`. |
| De-sunned skies + sun parameters | `validation_set_60k/assets/skies/*_nosun.hdr`, `*_nosun.json` | derived | Written by `tools/fetch_sky.py` (uses `data_collection_v2/tools/fetch_skies.py` `desun()` unchanged). Measured: clear 42.926 deg / ratio 3.385 (reproduces the approved clip), partly cloudy 47.882 / 2.321, overcast no sun disk (ratio 0, DistantLight off), misty 28.523 / 0.191, golden hour 5.838 / 0.841. |
| Drone models cf2x, quadcopter, ARL | referenced from the Isaac Sim asset server (`data_collection_v1/ds_tools/common.py` ASSETS) | NVIDIA Isaac Sim asset terms / see common.py | Fetched by Isaac Sim at run time. ARL uses the cached lite mesh that `common.asset_url` writes under `data_collection_v2/cache/`. |
| Bird distractors | `data_collection_v2/birds/` | in git (see birds/NOTICE.md) | nothing to do |

Output (`validation_set_60k/out*/`) and `assets/skies/` are in `.gitignore`.
