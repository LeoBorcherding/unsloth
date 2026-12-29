# SPDX-License-Identifier: AGPL-3.0-only
# Under "Stop", a bare `node -v` for an absent node throws past `2>$null`.
$ErrorActionPreference = "Stop"
$script:failures = 0
function Check($name, $cond) {
    if ($cond) { Write-Host "  PASS  $name" }
    else { Write-Host "  FAIL  $name" -ForegroundColor Red; $script:failures++ }
}

$setupPath = (Resolve-Path ([System.IO.Path]::Combine($PSScriptRoot, "..", "..", "studio", "setup.ps1"))).Path
$probeLines = (Get-Content $setupPath) | Where-Object { $_ -match '^\s*\$Sys(Node|Npm)Version = \S.*\b(node|npm)\b' }
Check "setup.ps1 has one node and one npm probe" ($probeLines.Count -eq 2)

# Helpers the probes call, so the same lines run here as in setup.ps1.
$ast = [System.Management.Automation.Language.Parser]::ParseFile($setupPath, [ref]$null, [ref]$null)
$helperText = @($ast.FindAll({ param($n)
    $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
    $n.Name -in @("Get-SystemNodeToolVersion", "New-UnslothTemporaryFile")
}, $true) | ForEach-Object { $_.Extent.Text }) -join "`n"
$preamble = "function substep { param([string]`$Message, [string]`$Color) Write-Host ""SUBSTEP `$Message"" }`n$helperText`n"

# Resolve pwsh by absolute path BEFORE scrubbing PATH.
$pwshExe = (Get-Command pwsh -ErrorAction SilentlyContinue).Source
if (-not $pwshExe) { $pwshExe = (Get-Command powershell).Source }
$emptyDir = Join-Path ([System.IO.Path]::GetTempPath()) ("uns_probe_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $emptyDir | Out-Null

function Invoke-ProbeScript([string]$body, [string]$pathDir = $emptyDir, [int]$deadlineSec = 60) {
    $script = "`$ErrorActionPreference = 'Stop'`n$body"
    $file = Join-Path $emptyDir ("probe_" + [guid]::NewGuid().ToString("N") + ".ps1")
    Set-Content -Path $file -Value $script -Encoding utf8
    $outFile = "$file.out"
    $saved = $env:PATH
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $env:PATH = $pathDir
        $p = Start-Process -FilePath $pwshExe -ArgumentList @("-NoProfile", "-File", "`"$file`"") -NoNewWindow -PassThru `
            -RedirectStandardOutput $outFile -RedirectStandardError "$file.err"
        $null = $p.Handle
        $timedOut = -not $p.WaitForExit($deadlineSec * 1000)
        if ($timedOut) { try { $p.Kill($true) } catch { $p.Kill() } ; $code = -1 }
        else { $p.WaitForExit(); $code = $p.ExitCode }
    } finally {
        $env:PATH = $saved
    }
    $out = ((Get-Content -Raw $outFile -ErrorAction SilentlyContinue) + (Get-Content -Raw "$file.err" -ErrorAction SilentlyContinue))
    return [pscustomobject]@{ ExitCode = $code; Output = "$out"; TimedOut = $timedOut; Seconds = $clock.Elapsed.TotalSeconds }
}
function Invoke-WithoutNode([string]$body) { Invoke-ProbeScript $body }

$guarded = $preamble + ($probeLines -join "`n") + "`nWrite-Output ""RESULT node=[`$SysNodeVersion] npm=[`$SysNpmVersion]"""
$r = Invoke-WithoutNode $guarded
Check "guarded probes do not terminate when node is absent (exit 0)" ($r.ExitCode -eq 0)
Check "guarded probes yield empty node/npm versions" ($r.Output -match 'RESULT node=\[\] npm=\[\]')

$unguarded = "`$SysNodeVersion = (node -v 2>`$null)`nWrite-Output ""REACHED"""
$n = Invoke-WithoutNode $unguarded
Check "unguarded bare probe terminates under Stop (negative control)" ($n.ExitCode -ne 0 -and $n.Output -notmatch 'REACHED')

$throwShims = "function node { throw 'boom' }`nfunction npm { throw 'boom' }`n"
$broken = $throwShims + $preamble + ($probeLines -join "`n") + "`nWrite-Output ""RESULT node=[`$SysNodeVersion] npm=[`$SysNpmVersion]"""
$b = Invoke-WithoutNode $broken
Check "guarded probes do not terminate when a present shim throws (exit 0)" ($b.ExitCode -eq 0)
Check "guarded probes yield empty versions when a present shim throws" ($b.Output -match 'RESULT node=\[\] npm=\[\]')

$brokenUnguarded = "function node { throw 'boom' }`n`$SysNodeVersion = if (Get-Command node -ErrorAction SilentlyContinue) { (node -v 2>`$null) } else { '' }`nWrite-Output ""REACHED"""
$bn = Invoke-WithoutNode $brokenUnguarded
Check "if-guard without try/catch terminates on a throwing present command (negative control)" ($bn.ExitCode -ne 0 -and $bn.Output -notmatch 'REACHED')

# Fake node/npm on an isolated PATH: one that never answers, one that does.
function New-FakeNodeDir([string]$nodeReply, [string]$npmReply) {
    $dir = Join-Path $emptyDir ("fake_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($tool in @(@("node", $nodeReply), @("npm", $npmReply))) {
        if ($IsWindows -or $env:OS -eq "Windows_NT") {
            $ping = Join-Path $env:SystemRoot "System32\ping.exe"
            $body = if ($tool[1] -eq "HANG") { "@`"$ping`" -n 61 127.0.0.1 >nul" } else { "@echo $($tool[1])" }
            Set-Content -Path (Join-Path $dir "$($tool[0]).cmd") -Value $body -Encoding ascii
        } else {
            $body = if ($tool[1] -eq "HANG") { "/bin/sleep 60" } else { "echo $($tool[1])" }
            $f = Join-Path $dir $tool[0]
            Set-Content -Path $f -Value "#!/bin/sh`n$body" -Encoding ascii
            & /bin/chmod +x $f
        }
    }
    return $dir
}
$report = "`nWrite-Output ""RESULT node=[`$SysNodeVersion] npm=[`$SysNpmVersion]"""
$env:_SETUP_PROBE_SECONDS = "2"
try {
    $hangDir = New-FakeNodeDir "HANG" "11.6.2"
    $h = Invoke-ProbeScript ($preamble + ($probeLines -join "`n") + $report) $hangDir 30
    Check "probe of a node that never answers returns (took $([int]$h.Seconds)s)" (-not $h.TimedOut -and $h.Seconds -lt 20)
    Check "a hung node is treated as unusable" ($h.Output -match 'RESULT node=\[\] npm=\[\]')
    Check "a hung node prints the timeout line" ($h.Output -match 'SUBSTEP system node \(.+\) did not answer -v within 2s; not using it')

    $okDir = New-FakeNodeDir "v22.12.0" "11.6.2"
    $o = Invoke-ProbeScript ($preamble + ($probeLines -join "`n") + $report) $okDir 30
    Check "an answering node and npm are read" (-not $o.TimedOut -and $o.Output -match 'RESULT node=\[v22\.12\.0\] npm=\[11\.6\.2\]')
    Check "an answering node prints no timeout line" ($o.Output -notmatch 'did not answer')

    $npmHangDir = New-FakeNodeDir "v22.12.0" "HANG"
    $nh = Invoke-ProbeScript ($preamble + ($probeLines -join "`n") + $report) $npmHangDir 30
    Check "a hung npm is treated as unusable, node still read" (-not $nh.TimedOut -and $nh.Output -match 'RESULT node=\[v22\.12\.0\] npm=\[\]')
} finally {
    Remove-Item Env:_SETUP_PROBE_SECONDS -ErrorAction SilentlyContinue
}

Remove-Item -Recurse -Force $emptyDir -ErrorAction SilentlyContinue

if ($script:failures -gt 0) { Write-Host "$($script:failures) check(s) failed" -ForegroundColor Red; exit 1 }
Write-Host "All checks passed"
