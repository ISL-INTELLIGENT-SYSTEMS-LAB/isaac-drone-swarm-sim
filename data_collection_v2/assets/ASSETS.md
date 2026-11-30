# Assets used by fma_dataset_v2

| asset | file(s) | source URL | licence |
|---|---|---|---|
| Black_Oak tree | assets/trees/Black_Oak.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Black_Oak.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Red_Oak tree | assets/trees/Red_Oak.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Red_Oak.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Red_Maple tree | assets/trees/Red_Maple.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Red_Maple.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Douglas_Fir tree | assets/trees/Douglas_Fir.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Douglas_Fir.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Tree materials and textures | assets/trees/materials/ | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/materials/ | NVIDIA Omniverse / Isaac Sim asset terms |
| Aerial Grass Rock texture | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/aerial_grass_rock | CC0 |
| Grass Ground texture | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/grass_ground | CC0 |
| Leafy Grass texture | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/leafy_grass | CC0 |
| Park Dirt texture (paths, leaf litter) | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/park_dirt | CC0 |
| Sky HDRIs: noon_grass, qwantani, syferfontein_18d_clear, mealie_road, white_cliff_top, kloofendal_48d_partly_cloudy, champagne_castle_1, table_mountain_1, lakeside, approaching_storm, signal_hill_sunrise, evening_road_01 | loaded at render time | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Skies/ (Poly Haven files, https://polyhaven.com/hdris) | CC0 |
| Drone models: cf2x, Isaac Quadcopter, ARL-Robot-1 | loaded by the drone kit | NVIDIA Isaac Sim 6.2 content server | NVIDIA Isaac Sim asset terms |
| Park ground texture | assets/park/park_ground.jpg | made by tools/make_park.py from the CC0 textures above | CC0 inputs; made for this dataset |
| Forest-field layout (tree positions, forest edge, track) | assets/park/park_layout.json | made by tools/make_park.py | made for this dataset |
| Proxy trees, birds, small planes, helicopters | built at render time | tools/gen_fma_v2.py, tools/distractors.py | made for this dataset, no restrictions |

Checked and not used: Sketchfab, Quaternius and Kenney bird / aircraft models (download needs an account or a manual step).
The NVIDIA content library and Poly Haven had no bird, plane or helicopter models.
