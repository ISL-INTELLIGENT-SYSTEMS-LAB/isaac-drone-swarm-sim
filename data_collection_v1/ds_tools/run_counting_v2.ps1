# Counting v2 driver (resumable: re-run the same command to continue; a sequence is done when seqs\<seq>\meta.json exists).
# Isaac Sim from <SceneRoot>\env, heightmap from <SceneRoot>\datasets\stages. Bands cycle close,mid,far over the sequence index.
#   Preview stills (3 sequences x 1 frame, one per band, GT overlays in <Out>\previews):
#     .\data_collection_v1\ds_tools\run_counting_v2.ps1 -Preview -Seqs 3 -Frames 1 -Out datasets\counting_v2_preview
#   Full run (after the previews are approved), e.g. 300 sequences x 30 frames at 10 fps:
#     .\data_collection_v1\ds_tools\run_counting_v2.ps1 -Seqs 300 -Frames 30 -Out datasets\counting_v2
param(
  [int]$Seqs = 300,
  [int]$Frames = 30,
  [double]$Fps = 10,
  [int]$Seed = 20261206,
  [string]$Out = "datasets\counting_v2",
  [string]$ModelMix = "isaac",
  [int]$NMax = 150,
  [int]$Chunk = 10,
  [int]$Rt = 8,
  [switch]$Preview,
  [string]$SceneRoot = ""
)
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $SceneRoot) { $SceneRoot = if ($env:DRONE_SCENE_ROOT) { $env:DRONE_SCENE_ROOT } else { Join-Path (Split-Path -Parent $Repo) "drone-scene-sim" } }
$Py = if (Test-Path "$SceneRoot\env\python.exe") { "$SceneRoot\env\python.exe" } else { "$SceneRoot\env\Scripts\python.exe" }
if (-not [IO.Path]::IsPathRooted($Out)) { $Out = Join-Path $SceneRoot $Out }
$env:DRONE_SCENE_ROOT = $SceneRoot; $env:OMNI_KIT_ACCEPT_EULA = "YES"; $env:PYTHONUNBUFFERED = "1"
$env:OUT = $Out; $env:SEED = "$Seed"; $env:FRAMES = "$Frames"; $env:FPS = "$Fps"; $env:MODEL_MIX = $ModelMix; $env:NMAX = "$NMax"; $env:RT = "$Rt"
$env:PREVIEW = if ($Preview) { "1" } else { "0" }
New-Item -ItemType Directory -Force "$Out\logs" | Out-Null
"$(Get-Date -Format s) START seqs=$Seqs frames=$Frames fps=$Fps seed=$Seed mix=$ModelMix nmax=$NMax chunk=$Chunk preview=$Preview" | Add-Content "$Out\logs\driver.log"
for ($s = 0; $s -lt $Seqs; $s += $Chunk) {
  $e = [Math]::Min($s + $Chunk, $Seqs)
  for ($try = 0; $try -lt 2; $try++) {
    $env:START = "$s"; $env:END = "$e"
    $logBase = "$Out\logs\seq_$s"
    & $Py "$PSScriptRoot\gen_counting_v2.py" 1> "$logBase.log" 2> "$logBase.err"
    $n = @(Get-ChildItem "$Out\seqs\*\meta.json" -ErrorAction SilentlyContinue | Where-Object { $j = [int]$_.Directory.Name; $j -ge $s -and $j -lt $e }).Count
    "$(Get-Date -Format s) seqs $s-$e try $try exit $LASTEXITCODE have $n / $($e-$s)" | Add-Content "$Out\logs\driver.log"
    if ($n -ge ($e - $s)) { break }
  }
  $free = (Get-Item $Out).PSDrive.Free / 1GB
  if ($free -lt 6) { "$(Get-Date -Format s) STOP: free $([Math]::Round($free,1)) GB" | Add-Content "$Out\logs\driver.log"; exit 2 }
}
"$(Get-Date -Format s) DONE" | Add-Content "$Out\logs\driver.log"
