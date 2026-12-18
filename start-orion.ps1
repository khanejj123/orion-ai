<#
.SYNOPSIS
    Start ORION AI Research Studio on Windows: API on http://localhost:8000 and dashboard on
    http://localhost:3000 (API docs: http://localhost:8000/docs).

.DESCRIPTION
    - Loads non-secret settings from .env (HF_HOME, PIP_CACHE_DIR, ...). TINKER_API_KEY is never read
      from a file: set it in your own session if you want Tinker inference.
    - Creates / repairs the virtual environment with -Install.
    - Starts the API and the dashboard in the background (logs in .run\), waits for the health check,
      then opens the browser. Stop everything with .\stop-orion.ps1.
    - Billed Tinker inference stays disabled unless -AllowPaidInference is given (for this launch only).

.EXAMPLE
    .\start-orion.ps1                 # start (venv already installed)
    .\start-orion.ps1 -Install        # create the venv and install dependencies first
    .\start-orion.ps1 -AllowPaidInference   # enable billed Tinker calls (needs $env:TINKER_API_KEY)
#>
[CmdletBinding()]
param(
    [switch]$Install,
    [int]$ApiPort = 8000,
    [int]$FrontendPort = 3000,
    [switch]$AllowPaidInference,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root
$RunDir = Join-Path $Root '.run'
New-Item -ItemType Directory -Force $RunDir | Out-Null
$Py = Join-Path $Root '.venv\Scripts\python.exe'

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

# ---------------------------------------------------------------- environment (restored at the end)
$saved = @{}
function Set-SessionEnv([string]$name, [string]$value) {
    if (-not $saved.ContainsKey($name)) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
    [Environment]::SetEnvironmentVariable($name, $value, 'Process')
}
$envFile = Join-Path $Root '.env'
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile -Encoding UTF8) {
        $t = $line.Trim()
        if (-not $t -or $t.StartsWith('#') -or -not $t.Contains('=')) { continue }
        $k, $v = $t.Split('=', 2)
        $k = $k.Trim(); $v = $v.Trim().Trim('"')
        if ($k -match 'KEY|TOKEN|SECRET|PASSWORD') {
            Write-Warning "$k ignored in .env: secrets must be set in your session, never in a file."
            continue
        }
        if ($k -eq 'ORION_ALLOW_PAID_RUN') { Write-Warning 'ORION_ALLOW_PAID_RUN ignored in .env: use -AllowPaidInference.'; continue }
        Set-SessionEnv $k $v
    }
}
foreach ($d in @($env:HF_HOME, $env:PIP_CACHE_DIR)) { if ($d) { New-Item -ItemType Directory -Force $d | Out-Null } }

try {
    # ------------------------------------------------------------ install
    if ($Install -or -not (Test-Path $Py)) {
        Write-Step 'Creating the virtual environment (.venv)'
        $base = (Get-Command python -ErrorAction Stop).Source
        & $base -c "import torch" 2>$null
        if ($LASTEXITCODE -eq 0) {
            & $base -m venv --system-site-packages .venv   # reuse the PyTorch already installed globally
        } else {
            & $base -m venv .venv
        }
        & $Py -m pip install --upgrade pip -q
        & $Py -c "import torch" 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Step 'Installing PyTorch (CPU build)'
            & $Py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        }
        Write-Step 'Installing ORION AI (studio + dev extras)'
        & $Py -m pip install -e ".[studio,dev]"
        if ($LASTEXITCODE -ne 0) { throw 'pip install failed (see the output above).' }
    }

    # ------------------------------------------------------------ already running / ports
    & (Join-Path $Root 'stop-orion.ps1') -Quiet
    function Test-PortFree([int]$p) { -not (Get-NetTCPConnection -State Listen -LocalPort $p -ErrorAction SilentlyContinue) }
    foreach ($name in 'ApiPort', 'FrontendPort') {
        $p = Get-Variable $name -ValueOnly
        $start = $p
        while (-not (Test-PortFree $p)) { $p++ }
        if ($p -ne $start) { Write-Warning "Port $start is used by another program: using $p instead." }
        Set-Variable $name $p
    }
    $api = "http://127.0.0.1:$ApiPort"
    Set-SessionEnv 'ORION_CORS_ORIGINS' "http://localhost:$FrontendPort,http://127.0.0.1:$FrontendPort"
    Set-SessionEnv 'PYTHONUTF8' '1'
    if ($AllowPaidInference) {
        if (-not $env:TINKER_API_KEY) { Write-Warning 'TINKER_API_KEY is not set in this session: Tinker calls will still be refused.' }
        Write-Warning 'Billed Tinker inference ENABLED for this launch (budget: inference.tinker_session_budget_usd).'
        Set-SessionEnv 'ORION_ALLOW_PAID_RUN' '1'
    } else {
        Set-SessionEnv 'ORION_ALLOW_PAID_RUN' $null
    }

    # ------------------------------------------------------------ launch
    Write-Step "Starting the API on $api"
    $apiProc = Start-Process -FilePath $Py -ArgumentList '-m', 'orion.studio.cli', 'serve', '--port', $ApiPort `
        -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $RunDir 'api.log') -RedirectStandardError (Join-Path $RunDir 'api.err.log')
    $apiProc.Id | Set-Content (Join-Path $RunDir 'api.pid')
    Write-Step "Starting the dashboard on http://localhost:$FrontendPort"
    $feProc = Start-Process -FilePath $Py -ArgumentList '-m', 'orion.studio.cli', 'frontend', '--port', $FrontendPort, '--api', $api `
        -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $RunDir 'frontend.log') -RedirectStandardError (Join-Path $RunDir 'frontend.err.log')
    $feProc.Id | Set-Content (Join-Path $RunDir 'frontend.pid')

    Write-Step 'Waiting for the health check'
    $health = $null
    for ($i = 0; $i -lt 90 -and -not $health; $i++) {
        Start-Sleep -Milliseconds 700
        if ($apiProc.HasExited) { break }
        try { $health = Invoke-RestMethod "$api/api/health" -TimeoutSec 2 } catch { }
    }
    if (-not $health) {
        Write-Host (Get-Content (Join-Path $RunDir 'api.err.log') -Tail 25 -ErrorAction SilentlyContinue | Out-String) -ForegroundColor Red
        throw "The API did not start: see .run\api.err.log"
    }
    $tinker = if ($health.tinker_inference.enabled) { 'ENABLED (billed)' } else { 'disabled (free)' }
    Write-Host ''
    Write-Host '  ORION AI Research Studio is running' -ForegroundColor Green
    Write-Host "  Dashboard        http://localhost:$FrontendPort"
    Write-Host "  API              http://localhost:$ApiPort   (also serves the dashboard at /studio)"
    Write-Host "  API docs         http://localhost:$ApiPort/docs"
    Write-Host "  Models           $($health.servable_models) servable / $($health.models) declared   |   Tinker inference: $tinker"
    Write-Host "  Logs             .run\api.err.log, .run\frontend.err.log      Stop: .\stop-orion.ps1"
    Write-Host ''
    if (-not $NoBrowser) { Start-Process "http://localhost:$FrontendPort" }
}
finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
}
