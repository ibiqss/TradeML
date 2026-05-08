param(
  [ValidateSet('unit','integration','e2e','all')]
  [string]$Layer = 'all'
)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

function Run-Unit {
  python -m pytest -q tests/test_indicator_signals.py tests/test_risk_and_config.py tests/test_websocket.py tests/test_backtest_realism.py
}

function Run-Integration {
  python -m pytest -q tests/test_integration.py tests/test_live_core.py tests/test_strategy_pipeline.py tests/test_filters_ab.py tests/test_compound_wf.py tests/test_multi_coin.py
}

function Run-E2E {
  Write-Host '[INFO] No dedicated e2e test file yet. Skipping hard fail.'
  return 0
}

switch ($Layer) {
  'unit' { Run-Unit; break }
  'integration' { Run-Integration; break }
  'e2e' { Run-E2E; break }
  'all' {
    Run-Unit
    Run-Integration
    Run-E2E
    break
  }
}

Write-Host "[OK] test matrix completed: $Layer"
