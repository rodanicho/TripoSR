param(
    [Parameter(Position=0, Mandatory=$true)][string]$Image,
    [ValidateSet('preview', 'balanced', 'detail')][string]$Preset = 'preview',
    [string]$Output = '',
    [switch]$RemoveBackground,
    [switch]$NoRemoveBackground
)
$ErrorActionPreference = 'Stop'
$imagePath = (Resolve-Path -LiteralPath $Image).Path
if ($Output) { $Output = [IO.Path]::GetFullPath($Output) }
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) { throw 'Run setup.ps1 first.' }
$runArgs = @((Join-Path $PSScriptRoot 'run_lowmem.py'), $imagePath, '--preset', $Preset)
if ($Output) { $runArgs += @('--output-dir', $Output) }
if ($RemoveBackground -and $NoRemoveBackground) { throw 'Choose only one background option.' }
if ($RemoveBackground) { $runArgs += @('--background', 'remove') }
if ($NoRemoveBackground) { $runArgs += @('--background', 'keep') }
& $python @runArgs
exit $LASTEXITCODE
