<#
.SYNOPSIS
    Stop ORION AI Research Studio (API + dashboard started by start-orion.ps1).
    Only processes whose command line runs `orion.studio.cli` are stopped.
#>
[CmdletBinding()]
param([switch]$Quiet)
$Root = $PSScriptRoot
$RunDir = Join-Path $Root '.run'
$stopped = 0
$procs = Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'orion\.studio\.cli\s+(serve|frontend)' }
foreach ($p in $procs) {
    try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; $stopped++ } catch { }
}
foreach ($f in 'api.pid', 'frontend.pid') {
    $pidFile = Join-Path $RunDir $f
    if (Test-Path $pidFile) { Remove-Item $pidFile -Force -ErrorAction SilentlyContinue }
}
if (-not $Quiet) {
    if ($stopped) { Write-Host "ORION Studio stopped ($stopped process(es))." -ForegroundColor Green }
    else { Write-Host 'ORION Studio was not running.' }
}
