param(
  [switch]$StrictArtifacts
)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

Write-Host '=== Gate 1: Preflight ==='
python deploy/preflight_check.py

Write-Host '=== Gate 2: Ops healthcheck ==='
python scripts/ops_healthcheck.py

Write-Host '=== Gate 3: Unit/Integration tests ==='
powershell -ExecutionPolicy Bypass -File scripts/run_test_matrix.ps1 -Layer all

Write-Host '=== Gate 4: Run artifact validation (optional latest run) ==='
$runRoot = 'analysis/pipeline_runs'
if (Test-Path $runRoot) {
  $latest = Get-ChildItem $runRoot -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($latest) {
    if ($StrictArtifacts) {
      python scripts/validate_run_artifacts.py $latest.FullName --strict
    } else {
      python scripts/validate_run_artifacts.py $latest.FullName
    }
  } else {
    Write-Host '[WARN] no run dir found'
  }
} else {
  Write-Host '[WARN] pipeline_runs dir not found'
}

Write-Host '[OK] quality gates completed'
