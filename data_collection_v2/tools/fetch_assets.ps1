# Downloads the assets that are not stored in git and builds the park ground texture.
#   assets/trees/   NVIDIA Omniverse trees (7 species + materials / textures), about 190 MB      (tools/fetch_vegetation.py)
#   assets/grass/   NVIDIA Omniverse grass clumps and shrubs (Grass_Short_A/B/C, Privet, Switchgrass), about 60 MB
#   assets/ph_models/   Poly Haven CC0 plant / ground-cover models (tools/fetch_polyhaven_models.py), about 155 MB
#   assets/polyhaven/   Poly Haven CC0 photo textures (2k), used only to build the ground texture
#   assets/ground/   Poly Haven CC0 PBR ground scans (6 layers x albedo / normal / roughness / height, 2k), about 70 MB (tools/fetch_ground_textures.py;
#                    pass -GroundRes 4k for the 4k scans, about 280 MB); make_park.py adds ground_mask.png and ground_noise.png
#   assets/park/park_ground.jpg   built by make_park.py (also rewrites park_layout.json with the same seed, so it stays identical)
param([string]$Python = "A:\ISL-Research\isaac-drone-swarm-sim\env\python.exe", [string]$GroundRes = "2k")
$Root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force (Join-Path $Root "assets\polyhaven") | Out-Null
& $Python (Join-Path $PSScriptRoot "fetch_vegetation.py")
& $Python (Join-Path $PSScriptRoot "fetch_ground_textures.py") $GroundRes   # assets/ground: PBR ground scans (CC0)
& $Python (Join-Path $PSScriptRoot "fetch_polyhaven_models.py")   # assets/ph_models: Poly Haven CC0 grasses, flowers, ferns, moss, logs (~155 MB)
foreach ($id in "aerial_grass_rock", "grass_ground", "leafy_grass", "park_dirt") {
  $dst = Join-Path $Root "assets\polyhaven\${id}_2k.jpg"
  if (-not (Test-Path $dst)) { curl.exe -sf -o $dst "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/$id/${id}_diff_2k.jpg" }
}
& $Python (Join-Path $PSScriptRoot "make_park.py") (Join-Path $Root "assets\polyhaven") (Join-Path $Root "assets\park") 8192
