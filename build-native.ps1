param([string]$Compiler = 'g++', [string]$RuntimeDll = '')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Native build command failed ($LASTEXITCODE)." } }
$deps = Join-Path $PSScriptRoot 'native/deps'
$bin = Join-Path $PSScriptRoot 'native/bin'
New-Item -ItemType Directory -Force $deps,$bin | Out-Null
function Get-Source([string]$Url, [string]$Name) {
    $target = Join-Path $deps $Name
    if (-not (Test-Path $target)) {
        $partial = "$target.partial"
        curl.exe -4 --fail --location --silent --show-error --retry 3 --connect-timeout 30 --max-time 180 --output $partial $Url
        Check-Exit
        Move-Item -LiteralPath $partial -Destination $target
    }
}
$ort = 'https://raw.githubusercontent.com/microsoft/onnxruntime/v1.20.1'
foreach ($name in @('onnxruntime_c_api.h','onnxruntime_cxx_api.h','onnxruntime_cxx_inline.h','onnxruntime_float16.h')) {
    Get-Source "$ort/include/onnxruntime/core/session/$name" $name
}
Get-Source "$ort/LICENSE" 'ONNXRUNTIME-LICENSE.txt'
$stb = 'https://raw.githubusercontent.com/nothings/stb/21866938dc8288aec83f31bb02e655a0d3847cd7'
Get-Source "$stb/stb_image.h" 'stb_image.h'
Get-Source "$stb/LICENSE" 'STB-LICENSE.txt'
$mc = 'https://raw.githubusercontent.com/pmneila/PyMCubes/649095092a629acdd1d9588d44d589ab7a9cae5b'
Get-Source "$mc/mcubes/src/marchingcubes.h" 'marchingcubes.h'
Get-Source "$mc/mcubes/src/marchingcubes.cpp" 'marchingcubes.cpp'
Get-Source "$mc/LICENSE" 'PYMCUBES-LICENSE.txt'
if (-not $RuntimeDll) { $RuntimeDll = Join-Path $PSScriptRoot '.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll' }
if (-not (Test-Path $RuntimeDll)) {
    throw 'ONNX Runtime DLL not found. Install requirements-export.txt in .venv, or pass -RuntimeDll with the official 1.20.1 CPU DLL.'
}
Copy-Item -LiteralPath $RuntimeDll -Destination (Join-Path $bin 'onnxruntime.dll') -Force
Get-ChildItem $deps -Filter '*LICENSE*' | Copy-Item -Destination $bin -Force
& $Compiler -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Wno-unused-parameter -fmax-errors=5 -static-libgcc -static-libstdc++ -I $deps native/main.cpp "$deps/marchingcubes.cpp" -o "$bin/lowmem.exe" -lpsapi
Check-Exit
# GCC's threading runtime may be needed even with static libstdc++.
$threadRuntime = & $Compiler -print-file-name=libwinpthread-1.dll
if (Test-Path $threadRuntime) { Copy-Item -LiteralPath $threadRuntime -Destination $bin -Force }
& "$bin/lowmem.exe" --self-test --output "$bin/self-test.glb"
Check-Exit
Write-Host 'Built native/bin/lowmem.exe. Run it with --help for usage.'
