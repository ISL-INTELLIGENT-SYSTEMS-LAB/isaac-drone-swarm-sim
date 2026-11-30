# Runs gen_fma_v2.py in chunks (one Isaac Sim process per chunk). Resumable: finished sequences (meta.json) are skipped.
param([int]$Start = 0, [int]$End = 54, [int]$Chunk = 6, [int]$Frames = 60, [string]$Out = "data", [string]$Python = "A:\ISL-Research\isaac-drone-swarm-sim\env\python.exe")
$Root = Split-Path -Parent $PSScriptRoot
$env:OMNI_KIT_ACCEPT_EULA = "YES"; $env:PYTHONDONTWRITEBYTECODE = "1"; $env:FRAMES = "$Frames"
$env:OUT = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $Root $Out }
New-Item -ItemType Directory -Force (Join-Path $Root "logs") | Out-Null
for ($s = $Start; $s -lt $End; $s += $Chunk) {
  $e = [math]::Min($s + $Chunk, $End); $env:SEQ_START = "$s"; $env:SEQ_END = "$e"
  $log = Join-Path $Root "logs\gen_$s-$e.log"
  Write-Host "chunk $s-$e -> $log"
  & $Python (Join-Path $PSScriptRoot "gen_fma_v2.py") *> $log
}
& $Python (Join-Path $PSScriptRoot "make_index.py") $env:OUT
Write-Host "finished"
