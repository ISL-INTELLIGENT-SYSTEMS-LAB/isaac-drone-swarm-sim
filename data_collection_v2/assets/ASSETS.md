# Assets used by fma_dataset_v2

| asset | file(s) | source URL | licence |
|---|---|---|---|
| Black_Oak tree | assets/trees/Black_Oak.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Black_Oak.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Red_Oak tree | assets/trees/Red_Oak.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Red_Oak.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Red_Maple tree | assets/trees/Red_Maple.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Red_Maple.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| Douglas_Fir tree | assets/trees/Douglas_Fir.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/Douglas_Fir.usd | NVIDIA Omniverse / Isaac Sim asset terms |
| American_Beech, Sugar_Maple, Eastern_Hemlock trees | assets/trees/*.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/ | NVIDIA Omniverse / Isaac Sim asset terms |
| Grass and plants: Grass_Short_A/B/C, Fountain_Grass_Short, Prairie_Dropseed, Switchgrass, Lupin, Privet, Rhododendron | assets/grass/*.usd + materials | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Shrub/ | NVIDIA Omniverse / Isaac Sim asset terms |
| Japanese_Painted_Fern; leaf litter fallcluster1, oakfall1, maplefall1; rock_small_01/04/07 | assets/grass/ | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/{Plant_Tropical,Debris,Rocks}/ | NVIDIA Omniverse / Isaac Sim asset terms |
| Poly Haven models: grass_medium_01, grass_medium_02, dandelion_01, shrub_sorrel_01, weed_plant_02, nettle_plant, fern_02, moss_01, dead_tree_trunk, tree_stump_01, dry_branches_medium_01, shrub_02, shrub_03, fir_sapling, pine_sapling_small | assets/ph_models/<id>/ (USD, 1k textures; *_dry.usda = same mesh with the dry diffuse map) | https://polyhaven.com/a/<id> | CC0 |
| Tree materials and textures | assets/trees/materials/ | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees/materials/ | NVIDIA Omniverse / Isaac Sim asset terms |
| PBR ground scans: sparse_grass, withered_grass, brown_mud_leaves_01, forest_ground_04, forest_leaves_02, forest_leaves_04 (albedo, OpenGL normal, roughness, height; 2k or 4k JPG) | assets/ground/ (list with URLs: assets/ground/SOURCES_<res>.json) | https://polyhaven.com/a/<id> | CC0 |
| Ground material | assets/ground/fma_ground.mdl, ground_mask.png, ground_noise.png | made by tools/ground_mdl.py and tools/make_park.py | made for this dataset |
| Aerial Grass Rock texture | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/aerial_grass_rock | CC0 |
| Grass Ground texture | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/grass_ground | CC0 |
| Leafy Grass texture | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/leafy_grass | CC0 |
| Park Dirt texture (paths, leaf litter) | used inside assets/park/park_ground.jpg | https://polyhaven.com/a/park_dirt | CC0 |
| Sky HDRIs (flat horizons only): noon_grass, mealie_road, syferfontein_18d_clear, sunflowers (clear and cloudy), evening_road_01 (cloudy and evening), kloofendal_48d_partly_cloudy, approaching_storm, kloppenheim_02 | loaded at render time | https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Skies/ (Poly Haven files, https://polyhaven.com/hdris) | CC0 |
| Drone models: cf2x, Isaac Quadcopter, ARL-Robot-1 | loaded by the drone kit | NVIDIA Isaac Sim 6.2 content server | NVIDIA Isaac Sim asset terms |
| Park ground texture (fallback, GROUND_MAT=preview) | assets/park/park_ground.jpg | made by tools/make_park.py from the CC0 textures above | CC0 inputs; made for this dataset |
| Meadow maps (density, dryness, bare patches) | assets/park/meadow_maps.npz | made by tools/make_park.py | made for this dataset |
| Forest-field layout (tree positions, forest edge, dirt path, edge shrubs) | assets/park/park_layout.json | made by tools/make_park.py | made for this dataset |
| Birds, small planes, helicopters | built at render time | tools/gen_fma_v2.py, tools/distractors.py | made for this dataset, no restrictions |

Checked and not used: Sketchfab, Quaternius and Kenney bird / aircraft models (download needs an account or a manual step).
The NVIDIA content library and Poly Haven had no bird, plane or helicopter models.
