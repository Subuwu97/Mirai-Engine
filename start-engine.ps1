<#
.SYNOPSIS
  Start Mirai Engine on Windows.

.DESCRIPTION
  Double-click start-engine.bat, or run this script from PowerShell.
  It checks for Node.js and Git (offers to install them with winget), loads .env,
  starts the engine, opens the dashboard in your browser, and restarts the engine
  if it crashes.

.EXAMPLE
  .\start-engine.ps1                 # start in this window and open the dashboard
  .\start-engine.ps1 -Port 8020      # use another port
  .\start-engine.ps1 -OpenFirewall   # allow Mirai Music on other PCs to connect (asks for admin)
  .\start-engine.ps1 -InstallStartup # start automatically (hidden) when you sign in
  .\start-engine.ps1 -RemoveStartup  # undo -InstallStartup
  .\start-engine.ps1 -Stop           # stop a running engine and its model processes
#>
[CmdletBinding()]
param(
  [int]$Port = 0,
  [string]$Data = '',
  [switch]$NoBrowser,
  [switch]$NoRestart,
  [switch]$Hidden,
  [switch]$OpenFirewall,
  [switch]$InstallStartup,
  [switch]$RemoveStartup,
  [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root
$TaskName = 'Mirai Engine'

function Say($text, $color = 'Gray') { if (-not $Hidden) { Write-Host $text -ForegroundColor $color } }

# --- .env (KEY=value lines) -> environment, so PORT / ENGINE_DATA / tokens set there apply ---------------
$envFile = Join-Path $Root '.env'
if (Test-Path $envFile) {
  foreach ($line in Get-Content $envFile) {
    $t = $line.Trim()
    if (-not $t -or $t.StartsWith('#') -or -not $t.Contains('=')) { continue }
    $k, $v = $t.Split('=', 2)
    $k = $k.Trim(); $v = $v.Trim().Trim('"').Trim("'")
    if ($k -and -not [Environment]::GetEnvironmentVariable($k)) { [Environment]::SetEnvironmentVariable($k, $v) }
  }
}
if ($Port -le 0) { $Port = [int]($env:PORT, $env:ENGINE_PORT, '8010' | Where-Object { $_ } | Select-Object -First 1) }
$env:PORT = "$Port"
if ($Data) { $env:ENGINE_DATA = $Data }
$Url = "http://localhost:$Port"

# --- Stop ---------------------------------------------------------------------------------------------
function Stop-Engine {
  $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
  if (-not $conns) { Say "Nothing is listening on port $Port." 'Yellow'; return }
  foreach ($procId in ($conns.OwningProcess | Sort-Object -Unique)) {
    # /T ends the whole tree: the engine plus the ACE-Step / cover-art Python processes it started
    & taskkill.exe /PID $procId /T /F | Out-Null
    Say "Stopped the engine (process $procId) and its model processes." 'Green'
  }
  # A planned stop, not a crash: without this the engine reports "stopped unexpectedly" next time
  # and waits for Start instead of loading the model by itself.
  $dataDir = if ($env:ENGINE_DATA) { $env:ENGINE_DATA } else { Join-Path $Root 'engine-data' }
  Remove-Item -LiteralPath (Join-Path $dataDir 'alive.json') -Force -ErrorAction SilentlyContinue
}
if ($Stop) { Stop-Engine; return }

# --- Start at sign-in (Task Scheduler) -----------------------------------------------------------------
if ($RemoveStartup) {
  Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
  Say 'Mirai Engine will no longer start at sign-in.' 'Green'
  return
}
if ($InstallStartup) {
  $argsLine = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`" -Hidden -NoBrowser -Port $Port"
  if ($Data) { $argsLine += " -Data `"$Data`"" }
  $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argsLine -WorkingDirectory $Root
  $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
  $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable
  Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Description 'Starts Mirai Engine (ACE-Step manager) when you sign in' -Force | Out-Null
  Say "Mirai Engine will start hidden when you sign in. Log: $(Join-Path $Root 'engine.log')" 'Green'
  Say "Start it now with:  Start-ScheduledTask -TaskName '$TaskName'   (stop it with .\start-engine.ps1 -Stop)"
  return
}

# --- Firewall: let Mirai Music on other PCs reach the dashboard (engine port) and ACE-Step (8001) --------
if ($OpenFirewall) {
  $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
  if (-not $isAdmin) {
    Say 'Asking for administrator rights to add the firewall rule...' 'Yellow'
    Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -OpenFirewall -Port $Port"
    return
  }
  $acePort = if ($env:ACESTEP_API_PORT) { $env:ACESTEP_API_PORT } else { '8001' }
  Remove-NetFirewallRule -DisplayName 'Mirai Engine' -ErrorAction SilentlyContinue
  $chatPort = if ($env:WEBUI_PORT) { $env:WEBUI_PORT } else { '8080' }
  New-NetFirewallRule -DisplayName 'Mirai Engine' -Direction Inbound -Protocol TCP -LocalPort $Port, $acePort, $chatPort -Action Allow -Profile Private, Domain | Out-Null
  Write-Host "Firewall opened for TCP $Port (dashboard), $acePort (ACE-Step) and $chatPort (Open WebUI) on private networks." -ForegroundColor Green
  Start-Sleep -Seconds 2
  return
}

# --- Requirements --------------------------------------------------------------------------------------
function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}
function Ensure-Tool($cmd, $wingetId, $what) {
  if (Get-Command $cmd -ErrorAction SilentlyContinue) { return $true }
  if ($Hidden) { Add-Content (Join-Path $Root 'engine.log') "$(Get-Date -Format s) $what is not installed."; return $false }
  Say "$what is not installed." 'Yellow'
  if (Get-Command winget -ErrorAction SilentlyContinue) {
    $answer = Read-Host "Install $what now with winget? (Y/n)"
    if ($answer -eq '' -or $answer -match '^[Yy]') {
      winget install -e --id $wingetId --accept-package-agreements --accept-source-agreements
      Refresh-Path
      if (Get-Command $cmd -ErrorAction SilentlyContinue) { return $true }
      Say "Installed. If '$cmd' still isn't found, close this window and start again." 'Yellow'
      return $false
    }
  }
  Say "Install $what, then run this again." 'Red'
  return $false
}

if (-not (Ensure-Tool 'node' 'OpenJS.NodeJS.LTS' 'Node.js')) { if (-not $Hidden) { Read-Host 'Press Enter to close' }; exit 1 }
$nodeMajor = [int]((& node -p "process.versions.node.split('.')[0]") 2>$null)
if ($nodeMajor -lt 20) {
  Say "Node.js $nodeMajor is too old: Mirai Engine needs Node.js 20 or newer (winget upgrade OpenJS.NodeJS.LTS)." 'Red'
  if (-not $Hidden) { Read-Host 'Press Enter to close' }; exit 1
}
# Git is needed to download ACE-Step the first time (the engine installs uv and Python itself)
$null = Ensure-Tool 'git' 'Git.Git' 'Git'

# --- Already running? -------------------------------------------------------------------------------------
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
  Say "Something is already running on port $Port (probably Mirai Engine)." 'Yellow'
  if (-not $NoBrowser -and -not $Hidden) { Start-Process $Url }
  Say "Stop it with:  .\start-engine.ps1 -Stop"
  if (-not $Hidden) { Read-Host 'Press Enter to close' }
  return
}

# --- Run (restarts after a crash unless -NoRestart) -----------------------------------------------------------
$host.UI.RawUI.WindowTitle = "Mirai Engine - $Url"
Say ''
Say "  Mirai Engine  ->  $Url" 'Magenta'
Say '  Keep this window open. Close it or press Ctrl+C to stop.' 'DarkGray'
Say ''

if (-not $NoBrowser -and -not $Hidden) {
  # open the dashboard once it answers
  Start-Job -ArgumentList $Url -ScriptBlock {
    param($u)
    for ($i = 0; $i -lt 40; $i++) {
      try { Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $u; break } catch { Start-Sleep -Milliseconds 750 }
    }
  } | Out-Null
}

$log = Join-Path $Root 'engine.log'
$delay = 5
# Node writes normal log lines to stderr; don't let PowerShell treat them as script errors
$ErrorActionPreference = 'Continue'
while ($true) {
  $started = Get-Date
  if ($Hidden) { & node server.js *>> $log } else { & node server.js }
  $code = $LASTEXITCODE
  if ($NoRestart -or $code -eq 0) { break }
  if (((Get-Date) - $started).TotalMinutes -gt 5) { $delay = 5 } else { $delay = [Math]::Min(60, $delay * 2) }
  Say "Mirai Engine stopped (exit code $code). Restarting in $delay s... (Ctrl+C to quit)" 'Yellow'
  if ($Hidden) { Add-Content $log "$(Get-Date -Format s) engine exited with $code, restarting in $delay s" }
  Start-Sleep -Seconds $delay
}
if (-not $Hidden) { Read-Host 'Mirai Engine stopped. Press Enter to close' }
