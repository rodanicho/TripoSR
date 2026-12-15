$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$refs = @('WindowsBase','PresentationCore','PresentationFramework') | ForEach-Object { "/reference:$framework\WPF\$_.dll" }
$icon = Join-Path $PSScriptRoot 'gui/Lowmem.ico'
if (-not (Test-Path $icon)) { throw 'Missing gui/Lowmem.ico.' }
& "$framework\csc.exe" /nologo /codepage:65001 /target:winexe /platform:x64 /optimize+ /out:Lowmem.exe /win32icon:$icon @refs /reference:System.Xaml.dll /reference:System.Web.Extensions.dll /resource:gui\Main.xaml,Main.xaml gui\Main.cs gui\Preview.cs
if ($LASTEXITCODE -ne 0) { throw 'Could not compile Lowmem.exe.' }
Write-Host 'Double-click Lowmem.exe to start.'
