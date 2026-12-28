#!/usr/bin/env pwsh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Runs setup.ps1's real llama.cpp configure/build blocks in a child pwsh with cmake and nvcc stubbed.

$ErrorActionPreference = "Stop"
$setupPath = (Resolve-Path ([System.IO.Path]::Combine($PSScriptRoot, "..", "..", "studio", "setup.ps1"))).Path

$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($setupPath, [ref]$tokens, [ref]$errors)
if ($errors) { $errors | ForEach-Object { $_.ToString() }; throw "setup.ps1 has parse errors" }

function Get-BuildOkBlock([string]$Marker) {
    $hits = @($ast.FindAll({ param($n)
        $n -is [System.Management.Automation.Language.IfStatementAst] -and
        $n.Clauses[0].Item1.Extent.Text -eq '$BuildOk' -and
        $n.Extent.Text.Contains($Marker)
    }, $true) | Sort-Object { $_.Extent.Text.Length })
    if ($hits.Count -lt 1) { throw "no `$BuildOk block containing '$Marker'" }
    return $hits[0].Extent.Text
}
function Get-FunctionText([string]$Name, [switch]$Optional) {
    $fn = @($ast.FindAll({ param($n)
        $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $Name
    }, $true))
    if ($fn.Count -eq 1) { return $fn[0].Extent.Text }
    if ($Optional) { return "" }
    throw "expected exactly one $Name, found $($fn.Count)"
}

$configureBlock = Get-BuildOkBlock '--- cmake configure ---'
$buildBlock = Get-BuildOkBlock '--- cmake build (llama-server) ---'
$helpers = @(
    (Get-FunctionText 'Test-CudaDriverNeedsUncompressedFatbin'),
    (Get-FunctionText 'Get-NvccLlamaMinimumStatus' -Optional)
) -join "`n`n"

$work = Join-Path ([System.IO.Path]::GetTempPath()) ("llcpu_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $work | Out-Null
$nvcc128 = Join-Path $work "nvcc-12.8.ps1"
$nvcc121 = Join-Path $work "nvcc-12.1.ps1"
Set-Content -LiteralPath $nvcc128 -Value "'Cuda compilation tools, release 12.8, V12.8.93'"
Set-Content -LiteralPath $nvcc121 -Value "'Cuda compilation tools, release 12.1, V12.1.105'"

$failures = 0
function Check($name, $cond) {
    if ($cond) { Write-Host "  PASS  $name" }
    else { Write-Host "  FAIL  $name" -ForegroundColor Red; $script:failures++ }
}

# FailMode: none | configure (CUDA configure fails) | build (CUDA build fails) | all (every configure fails).
function Run-Case {
    param([string]$FailMode, [string]$Nvcc, [bool]$Nvidia = $true)
    $caseDir = Join-Path $work ([guid]::NewGuid().ToString("N"))
    $llamaDir = Join-Path $caseDir "llama.cpp"
    New-Item -ItemType Directory -Force -Path $llamaDir | Out-Null
    $cmakeLog = Join-Path $caseDir "cmake.log"
    $nvidiaLit = if ($Nvidia) { '$true' } else { '$false' }
    $child = @"
`$ErrorActionPreference = 'Continue'
`$env:UNSLOTH_LLAMA_CUDA_ARCHS = `$null
`$env:NVCC_PREPEND_FLAGS = `$null
`$FailMode = '$FailMode'
`$CmakeLog = '$cmakeLog'
function substep { param(`$m, `$c) Write-Host "  `$m" }
function step    { param(`$l, `$v, `$c) Write-Host "[`$l] `$v" }
function Write-StudioLine { param([string]`$Message, [string]`$ForegroundColor) Write-Host `$Message }
function Write-LlamaFailureLog { param([string]`$Output) Write-Host "LOG: `$Output" }
function Get-VcBuildCustomizationsDir { param(`$VsInstallPath, `$Generator) 'C:\vs' }
function Test-NvccArchSupport { param(`$NvccExe, `$Arch) `$true }
function Get-NvccMaxArch { param(`$NvccExe) '120' }
`$script:LastConfigCuda = `$false
function cmake {
    `$a = @(`$args)
    Add-Content -LiteralPath `$CmakeLog -Value (`$a -join ' ')
    if (`$a[0] -eq '--build') {
        if (`$script:LastConfigCuda -and `$FailMode -eq 'build') { `$global:LASTEXITCODE = 2; 'nvcc fatal : stub build failure'; return }
        New-Item -ItemType Directory -Force -Path (Join-Path `$BuildDir 'bin\Release') | Out-Null
        `$global:LASTEXITCODE = 0; return
    }
    `$script:LastConfigCuda = `$a -contains '-DGGML_CUDA=ON'
    if ((`$script:LastConfigCuda -and `$FailMode -eq 'configure') -or `$FailMode -eq 'all') {
        `$global:LASTEXITCODE = 1; 'CMake Error: No CUDA toolset found.'; return
    }
    New-Item -ItemType Directory -Force -Path `$BuildDir | Out-Null
    if (`$script:LastConfigCuda) { Set-Content -LiteralPath (Join-Path `$BuildDir 'cuda.marker') 'x' }
    `$global:LASTEXITCODE = 0
}

$helpers

`$LlamaCppDir = '$llamaDir'
`$BuildDir = Join-Path `$LlamaCppDir 'build'
`$CmakeGenerator = 'Visual Studio 17 2022'
`$VsInstallPath = `$null
`$LlamaBuildNumber = `$null
`$OpenSslAvailable = `$false
`$HasNvidiaDriverEvidence = $nvidiaLit
`$NvccPath = '$Nvcc'
`$CudaArch = '120'
`$script:DriverMaxCuda = '12.9'
`$CudaToolkitRoot = 'C:\cuda'
`$BuildOk = `$true
`$FailedStep = ''

$configureBlock

`$NumCpu = 4

$buildBlock

Write-Host ("RESULT buildok={0} failed=[{1}] cudamarker={2}" -f `$BuildOk, `$FailedStep, (Test-Path -LiteralPath (Join-Path `$BuildDir 'cuda.marker')))
"@
    $childFile = Join-Path $caseDir "case.ps1"
    Set-Content -LiteralPath $childFile -Value $child
    $out = & pwsh -NoProfile -File $childFile 2>&1 | Out-String
    $log = if (Test-Path -LiteralPath $cmakeLog) { @(Get-Content -LiteralPath $cmakeLog) } else { @() }
    $configures = @($log | Where-Object { $_ -notmatch '^--build' })
    return @{ Exit = $LASTEXITCODE; Out = $out; Configures = $configures; Log = $log }
}

try {
    Write-Host "Scenario 1: CUDA 12.8, every step succeeds -> CUDA build, no fallback"
    $r = Run-Case -FailMode "none" -Nvcc $nvcc128
    Check "BuildOk = true"                 ($r.Out -match "buildok=True")
    Check "configured with GGML_CUDA=ON"   ($r.Configures.Count -eq 1 -and $r.Configures[0] -match "-DGGML_CUDA=ON")
    Check "no CPU retry"                   (-not ($r.Out -match "retrying CPU build"))

    Write-Host "Scenario 2: CUDA configure fails -> CPU retry succeeds"
    $r = Run-Case -FailMode "configure" -Nvcc $nvcc128
    Check "BuildOk = true"                 ($r.Out -match "buildok=True")
    Check "warns and retries on CPU"       ($r.Out -match "CUDA configure failed; retrying CPU build")
    Check "retry configures GGML_CUDA=OFF" ($r.Configures.Count -eq 2 -and $r.Configures[1] -match "-DGGML_CUDA=OFF" -and $r.Configures[1] -notmatch "GGML_CUDA=ON|CMAKE_CUDA")
    Check "llama-server built once"        (@($r.Log | Where-Object { $_ -match '^--build .*llama-server' }).Count -eq 1)

    Write-Host "Scenario 3: CUDA build fails -> CPU retry in a clean build dir succeeds"
    $r = Run-Case -FailMode "build" -Nvcc $nvcc128
    Check "BuildOk = true"                 ($r.Out -match "buildok=True")
    Check "warns and retries on CPU"       ($r.Out -match "CUDA build failed; retrying CPU build")
    Check "CUDA build dir wiped"           ($r.Out -match "cudamarker=False")
    Check "retry configures GGML_CUDA=OFF" ($r.Configures.Count -eq 2 -and $r.Configures[1] -match "-DGGML_CUDA=OFF")
    Check "llama-server built twice"       (@($r.Log | Where-Object { $_ -match '^--build .*llama-server' }).Count -eq 2)

    Write-Host "Scenario 4: CUDA toolkit 12.1 -> CPU directly, never asks for CUDA"
    $r = Run-Case -FailMode "configure" -Nvcc $nvcc121
    Check "BuildOk = true"                 ($r.Out -match "buildok=True")
    Check "names the 12.4 floor"           ($r.Out -match "CUDA toolkit 12\.1 is below llama\.cpp minimum \(12\.4\)")
    Check "single CPU configure"           ($r.Configures.Count -eq 1 -and $r.Configures[0] -match "-DGGML_CUDA=OFF" -and $r.Configures[0] -notmatch "GGML_CUDA=ON")

    Write-Host "Scenario 5: CPU host, configure fails -> no retry, step reported"
    $r = Run-Case -FailMode "all" -Nvcc "" -Nvidia $false
    Check "BuildOk = false"                ($r.Out -match "buildok=False")
    Check "failed step = cmake configure"  ($r.Out -match "failed=\[cmake configure\]")
    Check "no CPU retry"                   ($r.Configures.Count -eq 1 -and -not ($r.Out -match "retrying CPU build"))

    Write-Host "Scenario 6: CUDA configure fails and the CPU retry fails too -> BuildOk false"
    $r = Run-Case -FailMode "all" -Nvcc $nvcc128
    Check "BuildOk = false"                ($r.Out -match "buildok=False")
    Check "failed step names the retry"    ($r.Out -match "failed=\[cmake configure \(cpu fallback\)\]")
}
finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

Write-Host ""
if ($failures -gt 0) { Write-Host "$failures check(s) FAILED" -ForegroundColor Red; exit 1 }
Write-Host "All checks passed" -ForegroundColor Green
