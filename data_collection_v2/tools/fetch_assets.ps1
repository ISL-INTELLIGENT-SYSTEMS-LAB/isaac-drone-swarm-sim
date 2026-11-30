# Downloads the assets that are not stored in git and builds the park ground texture.
#   assets/trees/            NVIDIA Omniverse vegetation (Black_Oak, Red_Oak, Red_Maple, Douglas_Fir + materials / textures), about 100 MB
#   assets/polyhaven/        Poly Haven CC0 photo textures (2k), used only to build the ground texture
#   assets/park/park_ground.jpg   built by make_park.py (also rewrites park_layout.json with the same seed, so it stays identical)
param([string]$Python = "A:\ISL-Research\isaac-drone-swarm-sim\env\python.exe")
$Root = Split-Path -Parent $PSScriptRoot; $T = Join-Path $Root "assets\trees"
New-Item -ItemType Directory -Force "$T\materials\textures", (Join-Path $Root "assets\polyhaven") | Out-Null
$B = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees"
$usd = "Black_Oak", "Red_Oak", "Red_Maple", "Douglas_Fir" | % { "$_.usd" }
$mdl = "Shumard_Oak_leaf_Mat2 Shumard_Oak_leaf_v2_Mat2 Shumard_Oak_leaf_v3_Mat2 Shumard_Oak_leaf_v4_Mat2 TreeBark_07 Pine_needles TreeBark_10 Red_Maple_Bark_Mat Red_Maple_Leaf_Mat Red_Maple_Leaf_v2_Mat Red_Maple_Leaf_v3_Mat Red_Maple_Leaf_v4_Mat Red_Oak_bark_Mat Red_Oak_leaves_Mat Red_Oak_leaves_v2_Mat Red_Oak_leaves_v3_Mat Red_Oak_leaves_v4_Mat".Split(" ") | % { "materials/$_.mdl" }
$tex = "alter49_tree10_basecolor alter49_tree10_normal alter49_tree10_roughness alter49_tree7_basecolor alter49_tree7_normal alter49_tree7_roughness alter49_tree9_basecolor alter49_tree9_normal alter49_tree9_roughness mapleleaf_basecolor mapleleaf_normal mapleleaf_roughness mapleleafv2_basecolor mapleleafv3_basecolor mapleleafv4_basecolor oakleaves1_basecolor oakleaves1_fall2 oakleaves1_fall6 oakleaves1_fall9 oakleaves1_normal oakleaves1_roughness oakleaves2_basecolor oakleaves3_basecolor oakleaves4_basecolor pine_needles".Split(" ") | % { "materials/textures/$_.png" }
foreach ($f in $usd + $mdl + $tex) { $dst = Join-Path $T ($f -replace '/', '\'); if (-not (Test-Path $dst)) { curl.exe -sf -o $dst "$B/$f"; if ($LASTEXITCODE -ne 0) { Write-Warning "download failed: $f" } } }
foreach ($id in "aerial_grass_rock", "grass_ground", "leafy_grass", "park_dirt") {
  $dst = Join-Path $Root "assets\polyhaven\${id}_2k.jpg"
  if (-not (Test-Path $dst)) { curl.exe -sf -o $dst "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/$id/${id}_diff_2k.jpg" }
}
& $Python (Join-Path $PSScriptRoot "make_park.py") (Join-Path $Root "assets\polyhaven") (Join-Path $Root "assets\park") 8192
