param(
    [string]$GameExe = '',
    [int]$StreamBudget = 0,
    [string]$Resolution = '',
    [switch]$DebugDred
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$exe = Join-Path $root 'larp.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Extract the complete RDNA1 artifact first.' }
foreach ($dll in @('dxcompiler.dll','dxil.dll','D3D12/D3D12Core.dll','D3D12/d3d12SDKLayers.dll','fidelityfx/amd_fidelityfx_loader_dx12.dll','fidelityfx/amd_fidelityfx_upscaler_dx12.dll','fidelityfx/amd_fidelityfx_framegeneration_dx12.dll')) {
    if (!(Test-Path -LiteralPath (Join-Path $root $dll) -PathType Leaf)) { throw "Missing runtime dependency: $dll" }
}
$shaderDir = Join-Path $root 'shader-replace'
if (!(Test-Path $shaderDir -PathType Container) -or !(Get-ChildItem $shaderDir -Filter *.dxil -File)) { throw 'Replacement shaders missing; extract the complete artifact.' }
$env:LARP_SHADER_REPLACE = $shaderDir
$env:LARP_FSR_PATH = Join-Path $root 'fidelityfx'
if (!$GameExe) { $GameExe = Read-Host 'Game executable or folder' }
$GameExe = $GameExe.Trim().Trim('"')
if (Test-Path -LiteralPath $GameExe -PathType Container) { $GameExe = Join-Path $GameExe 'game_scarlett_master.exe' }
if (!(Test-Path -LiteralPath $GameExe -PathType Leaf)) { throw 'Game executable not found.' }
$GameExe = (Resolve-Path -LiteralPath $GameExe).Path
$env:LARP_HOME = $root
$env:LARP_GAME_DIR = Split-Path -Parent $GameExe
$env:LARP_DATA_DIR = Join-Path $root 'data'
$env:LARP_CACHE_DIR = Join-Path $root 'cache'
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $env:LARP_DATA_DIR,$env:LARP_CACHE_DIR,$logs | Out-Null
$env:LARP_MESH_EMULATION = '1'
$env:LARP_ALLOW_NO_RT = '1'
$env:LARP_SKIP_SHADOW_MESH = '0'
$env:LARP_MESH_EMU_COMPACT = '0'
$env:LARP_DSP_REVERB = '0'
if ($Resolution) { $env:LARP_RESOLUTION = $Resolution }
if ($DebugDred) { $env:LARP_D3D12_DRED = '1'; $env:LARP_D3D12_DEBUG = '1' }
$argsList = @('run','--execute','--console','series-s')
if ($StreamBudget -gt 0) { $argsList += @('--stream-budget', "$StreamBudget") }
$argsList += $GameExe
$log = Join-Path $logs ("rdna1-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
Write-Host "Log: $log"
$ErrorActionPreference = 'Continue'
Push-Location $root
try { & $exe @argsList 2>&1 | Tee-Object -FilePath $log; $code = $LASTEXITCODE } finally { Pop-Location }
exit $code
