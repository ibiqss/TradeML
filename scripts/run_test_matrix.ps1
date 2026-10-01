[CmdletBinding()]
param(
[ValidateSet("smoke", "research", "runtime", "dashboard", "strategy", "governance", "mechanism", "all")]
    [string]$Suite = "smoke"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $root

function Resolve-Python {
    if ($env:TRADEBOTU_PYTHON -and (Test-Path -LiteralPath $env:TRADEBOTU_PYTHON)) {
        return $env:TRADEBOTU_PYTHON
    }
    $local = Join-Path $root ".venv/Scripts/python.exe"
    if (Test-Path -LiteralPath $local) { return $local }
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) { return $python.Source }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) { return $py.Source }
    if ($env:USERPROFILE) {
        $bundled = Join-Path $env:USERPROFILE ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
        if (Test-Path -LiteralPath $bundled) { return $bundled }
    }
    throw "Python bulunamadı. TRADEBOTU_PYTHON ile açık yolu verin."
}

$suites = @{
    mechanism = @("tests/test_mechanism_pipeline.py", "tests/test_backtrader_reference_strategy.py", "tests/test_decision_trace.py", "tests/test_research_governance.py", "tests/test_pipeline_contracts.py", "tests/test_validation_foundation.py")
    governance = @("tests/test_research_governance.py", "tests/test_research_governance_v2.py", "tests/test_trial_receipts.py", "tests/test_trial_receipt_artifact_publish.py", "tests/test_research_run_v2_provenance.py", "tests/test_strategy_identity_contracts.py", "tests/test_decision_trace.py", "tests/test_registered_decision_trace_gate.py", "tests/test_registered_short_governance_dispatch.py", "tests/test_governance_false_pass_regressions.py", "tests/test_registered_short_public_independent_validation.py", "tests/test_registered_short_raw_governance_oracle.py", "tests/test_three_reference_forward_evidence.py", "tests/test_three_reference_report_assembly.py", "tests/test_pipeline_contracts.py", "tests/test_backtest_causality_audit_20260905.py", "tests/test_pipeline_debug_regressions.py", "tests/test_validation_foundation.py", "tests/test_property_invariants.py")
    smoke = @("tests/test_project_layout.py", "tests/test_operator_workflow_contract.py", "tests/test_dashboard_api_contract.py", "tests/test_live_entrypoint.py")
    research = @("tests/test_feature_layer.py", "tests/test_backtest_realism.py", "tests/test_backtest_data_audit.py", "tests/test_historical_data_storage.py", "tests/test_historical_snapshot_versioning.py", "tests/test_point_in_time_candle_clock.py", "tests/test_registered_trial_inputs.py", "tests/test_registered_long_input_adapter.py", "tests/test_registered_short_input_adapter.py", "tests/test_registered_short_signal_generator.py", "tests/test_registered_short_signal_reference.py", "tests/test_registered_short_raw_reference.py", "tests/test_registered_short_raw_to_ledger_e2e.py", "tests/test_registered_candidate_raw_trial_e2e.py", "tests/test_registered_long_execution.py", "tests/test_registered_short_execution.py", "tests/test_registered_trial_runner.py", "tests/test_registered_control_frames.py", "tests/test_registered_control_replay.py", "tests/test_registered_monte_carlo_evidence.py", "tests/test_registered_walk_forward_execution.py", "tests/test_registered_portfolio_execution.py", "tests/test_registered_portfolio_snapshot_inputs.py", "tests/test_registered_sleeve_portfolio_replay.py", "tests/test_strategy_blueprint.py", "tests/test_pipeline_contracts.py", "tests/test_pipeline_migration.py")
    runtime = @("tests/test_runtime_store.py", "tests/test_shadow_persistence.py", "tests/test_shadow_backtest_parity.py", "tests/test_reference_worker.py", "tests/test_reference_observation_cycle.py", "tests/test_reference_observed_broker.py", "tests/test_reference_recovered_fill.py", "tests/test_reference_quotes.py", "tests/test_reference_market_store.py", "tests/test_reference_observation_costs.py", "tests/test_live_safety_controls.py", "tests/test_live_candle_input_contract.py", "tests/test_live_candle_readiness.py", "tests/test_live_candidate_execution_contract.py", "tests/test_live_research_shadow_bridge.py")
    dashboard = @("tests/test_project_layout.py", "tests/test_dashboard_api_contract.py", "tests/test_dashboard_data_layer.py")
    strategy = @("tests/test_strategy_gate_audit.py", "tests/test_independent_backtest_surface.py", "tests/test_independent_source_gate.py", "tests/test_long_69k_parent_independent_engine_parity.py", "tests/test_backtest_data_audit.py", "tests/test_backtest_realism.py")
    all = @("tests")
}

$suites.research += @("tests/test_registered_trial_reporting.py")
$suites.research += @("tests/test_registered_continuous_forward_execution.py")
$suites.smoke += @("tests/test_source_baseline.py")

$python = Resolve-Python
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
$env:PYTHONDONTWRITEBYTECODE = "1"
try {
    & $python -m pytest @($suites[$Suite]) -q -p no:cacheprovider
    exit $LASTEXITCODE
}
finally {
    if ($null -eq $previousBytecode) { Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue }
    else { $env:PYTHONDONTWRITEBYTECODE = $previousBytecode }
}
