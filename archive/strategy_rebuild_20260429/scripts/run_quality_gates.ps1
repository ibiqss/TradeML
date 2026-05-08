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
  $runs = Get-ChildItem $runRoot -Directory | Sort-Object LastWriteTime -Descending
  if (-not $runs) {
    Write-Host '[WARN] no run dir found'
  } else {
    # Prefer newest run that has manifest.json (new contract)
    $candidate = $runs | Where-Object { Test-Path (Join-Path $_.FullName 'manifest.json') } | Select-Object -First 1
    if (-not $candidate) { $candidate = $runs | Select-Object -First 1 }

    if ($StrictArtifacts) {
      python scripts/validate_run_artifacts.py $candidate.FullName --strict
    } else {
      python scripts/validate_run_artifacts.py $candidate.FullName
    }
  }
} else {
  Write-Host '[WARN] pipeline_runs dir not found'
}

Write-Host '=== Gate 5: Runtime ledger replay summary (optional) ==='
$runtimeDir = 'logs/runtime'
if (Test-Path (Join-Path $runtimeDir 'decision_ledger.jsonl')) {
  python analysis/replay_decision_ledger.py --runtime-dir $runtimeDir
  python analysis/replay_runtime_session.py --runtime-dir $runtimeDir
} else {
  Write-Host '[WARN] decision ledger not found'
}

Write-Host '[OK] quality gates completed'
