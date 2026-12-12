param([switch]$BackgroundRemoval)
$ErrorActionPreference = 'Stop'
$env:UV_HTTP_TIMEOUT = '120'
Set-Location $PSScriptRoot
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Setup command failed ($LASTEXITCODE)." } }
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' }
uv python install 3.11
Check-Exit
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    uv venv --python 3.11 .venv
    Check-Exit
}
if (-not (Test-Path 'tsr/utils.py')) { throw 'Run this script from a complete checkout of the TripoSR fork.' }
# The Windows PyPI wheel runs on CPU and avoids the separate PyTorch CDN.
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 --index-url https://pypi.org/simple
Check-Exit
uv pip install --python .venv/Scripts/python.exe -r requirements-lowmem.txt
Check-Exit
if ($BackgroundRemoval) {
    uv pip install --python .venv/Scripts/python.exe -r requirements-lowmem.txt -r requirements-background.txt
    Check-Exit
}
& .venv/Scripts/python.exe run_lowmem.py --diagnose
Check-Exit
Write-Host 'Ready. Run: .\run.ps1 path\to\image.png'
