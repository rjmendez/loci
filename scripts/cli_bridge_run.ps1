<#
.SYNOPSIS
  Start or stop the cli-bridge (OpenAI-compatible front for codex/copilot/claude CLIs).

.DESCRIPTION
  Loads KEY=VALUE lines from the env file (default
  $HOME\.config\cli-bridge\cli-bridge.env) into this process only, then runs
  `python -m cli_bridge` from the repo root. Values are never printed.

  Foreground (default): runs until Ctrl+C.
  -Background: starts a detached process, writes its PID to -PidFile, logs to -LogDir.
  -Stop: stops the process whose PID is in -PidFile (only that PID), then removes the file.

.EXAMPLE
  pwsh -File scripts\cli_bridge_run.ps1 -Python C:\path\to\venv\Scripts\python.exe -Background
  pwsh -File scripts\cli_bridge_run.ps1 -Stop
#>
param(
    [string]$EnvFile = (Join-Path $HOME '.config\cli-bridge\cli-bridge.env'),
    [string]$Python = 'python',
    [string]$PidFile = (Join-Path $HOME 'tmp\cli-bridge\cli-bridge.pid'),
    [string]$LogDir = (Join-Path $HOME 'tmp\cli-bridge\logs'),
    [switch]$Background,
    [switch]$Stop
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

if ($Stop) {
    if (-not (Test-Path $PidFile)) { Write-Output "no pid file at $PidFile"; exit 0 }
    $procId = [int](Get-Content $PidFile -TotalCount 1)
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($p) {
        # A venv python.exe is a trampoline: the server runs in a child process.
        $kids = Get-CimInstance Win32_Process -Filter "ParentProcessId=$procId" |
            Where-Object { $_.CommandLine -match 'cli_bridge' }
        foreach ($k in $kids) {
            Write-Output "stopping child pid $($k.ProcessId): $($k.CommandLine)"
            Stop-Process -Id $k.ProcessId -Confirm:$false -ErrorAction SilentlyContinue
        }
        Write-Output "stopping cli-bridge pid $procId ($($p.ProcessName), started $($p.StartTime))"
        Stop-Process -Id $procId -Confirm:$false
    } else {
        Write-Output "pid $procId is not running"
    }
    Remove-Item $PidFile -Confirm:$false
    exit 0
}

if (-not (Test-Path $EnvFile)) { throw "env file not found: $EnvFile" }
$loaded = @()
foreach ($line in Get-Content $EnvFile) {
    $t = $line.Trim()
    if ($t -eq '' -or $t.StartsWith('#')) { continue }
    $i = $t.IndexOf('=')
    if ($i -lt 1) { continue }
    $name = $t.Substring(0, $i).Trim()
    if ($name.StartsWith('export ')) { $name = $name.Substring(7).Trim() }
    $value = $t.Substring($i + 1).Trim().Trim('"').Trim("'")
    [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    $loaded += $name
}
Write-Output "loaded from ${EnvFile}: $($loaded -join ', ')"
if (-not $env:CLI_BRIDGE_API_KEY) { throw "CLI_BRIDGE_API_KEY missing from $EnvFile" }

$hostName = if ($env:CLI_BRIDGE_HOST) { $env:CLI_BRIDGE_HOST } else { '127.0.0.1' }
$port = if ($env:CLI_BRIDGE_PORT) { $env:CLI_BRIDGE_PORT } else { '4020' }

if ($Background) {
    New-Item -ItemType Directory -Force (Split-Path -Parent $PidFile) | Out-Null
    New-Item -ItemType Directory -Force $LogDir | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $out = Join-Path $LogDir "cli-bridge-$stamp.out.log"
    $err = Join-Path $LogDir "cli-bridge-$stamp.err.log"
    $p = Start-Process -FilePath $Python -ArgumentList '-m', 'cli_bridge' -WorkingDirectory $repo `
        -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
    Set-Content -Path $PidFile -Value $p.Id
    Write-Output "cli-bridge pid $($p.Id) on http://${hostName}:${port} (logs: $out, $err)"
} else {
    Push-Location $repo
    try { & $Python -m cli_bridge } finally { Pop-Location }
}
