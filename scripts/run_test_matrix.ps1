[CmdletBinding()]
param(
[ValidateSet("smoke", "research", "runtime", "dashboard", "strategy", "governance", "mechanism", "production", "all")]
    [string]$Suite = "smoke",
    [ValidateRange(1, 8)]
    [int]$Workers = 1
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
    # production: the code behind the running paper / live books and the research core (2026-10-19 audit; CROWD, K2C4, TREND_LONG)
    production = @("tests/test_research_core.py", "tests/test_money_path_causality.py", "tests/test_engine_mechanics.py", "tests/test_data_integrity.py", "tests/test_paper_runtime.py", "tests/test_crowd_live.py", "tests/test_crowd_live_dry.py", "tests/test_crowd_dry_fleet.py", "tests/test_state_backup.py", "tests/test_ops_health.py", "tests/test_deribit_quote_recorder.py", "tests/test_overfitting.py", "tests/test_start_independence.py")
    all = @("tests")
}

$suites.production += @("tests/test_crowd_exchange_journal.py")
$suites.production += @("tests/test_xsm_paper.py")
$suites.production += @("tests/test_unlock_paper.py")
$suites.production += @("tests/test_paper_telegram_digest.py")
$suites.research += @("tests/test_registered_trial_reporting.py")
$suites.research += @("tests/test_execution_assumptions.py")
$suites.runtime += @("tests/test_execution_assumptions.py")
$suites.governance += @("tests/test_execution_assumptions.py")
$suites.research += @("tests/test_native_economic_reporting.py")
$suites.governance += @("tests/test_native_economic_reporting.py")
$suites.research += @("tests/test_economic_backtrader.py", "tests/test_registered_long_economic_execution.py")
$suites.research += @("tests/test_rule_program_pipeline.py")
$suites.runtime += @("tests/test_rule_program_pipeline.py")
$suites.governance += @("tests/test_rule_program_pipeline.py")
$suites.research += @("tests/test_observed_rule_execution.py")
$suites.runtime += @("tests/test_observed_rule_execution.py")
$suites.governance += @("tests/test_observed_rule_execution.py")
$suites.research += @("tests/test_rule_multi_position.py")
$suites.runtime += @("tests/test_rule_multi_position.py")
$suites.governance += @("tests/test_rule_multi_position.py")
$suites.research += @("tests/test_rule_mixed_portfolio.py")
$suites.runtime += @("tests/test_rule_mixed_portfolio.py")
$suites.governance += @("tests/test_rule_mixed_portfolio.py")
$suites.research += @("tests/test_rule_no_selection.py", "tests/test_rule_primitives.py", "tests/test_rule_expression_graph.py", "tests/test_rule_lifecycle.py", "tests/test_rule_lifecycle_contract.py", "tests/test_core_lifecycle_compatibility.py")
$suites.runtime += @("tests/test_rule_no_selection.py", "tests/test_rule_lifecycle.py", "tests/test_rule_lifecycle_contract.py", "tests/test_core_lifecycle_compatibility.py")
$suites.governance += @("tests/test_rule_no_selection.py", "tests/test_rule_primitives.py", "tests/test_rule_expression_graph.py", "tests/test_rule_lifecycle.py", "tests/test_rule_lifecycle_contract.py", "tests/test_core_lifecycle_compatibility.py")
$suites.research += @("tests/test_rule_lifecycle_program.py")
$suites.runtime += @("tests/test_rule_lifecycle_program.py")
$suites.governance += @("tests/test_rule_lifecycle_program.py")
$suites.research += @("tests/test_rule_lifecycle_economic.py", "tests/test_rule_lifecycle_registered.py")
$suites.runtime += @("tests/test_rule_lifecycle_economic.py", "tests/test_rule_lifecycle_registered.py")
$suites.governance += @("tests/test_rule_lifecycle_economic.py", "tests/test_rule_lifecycle_registered.py")
$suites.research += @("tests/test_rule_signal_lifecycle.py", "tests/test_rule_pipeline_capabilities.py")
$suites.governance += @("tests/test_rule_signal_lifecycle.py", "tests/test_rule_pipeline_capabilities.py")
$suites.research += @("tests/test_portfolio_research_capabilities.py")
$suites.governance += @("tests/test_portfolio_research_capabilities.py")
$suites.research += @("tests/test_core_migration_recipe.py")
$suites.governance += @("tests/test_core_migration_recipe.py")
$suites.research += @("tests/test_market_context_pipeline.py")
$suites.runtime += @("tests/test_market_context_pipeline.py")
$suites.governance += @("tests/test_market_context_pipeline.py")
$suites.research += @("tests/test_price_regime.py")
# Single evaluation gate, portfolio comparison, regime dimensions, exit / carry simulators, forward monitor (2026-11-09)
$suites.research += @("tests/test_research_eval.py", "tests/test_portfolio_compare.py", "tests/test_market_regime.py", "tests/test_exit_carry_forward.py", "tests/test_regime_direction_rules.py")
$suites.runtime += @("tests/test_price_regime.py")
$suites.governance += @("tests/test_price_regime.py")
$suites.research += @("tests/test_financial_long_assessment.py")
$suites.research += @("tests/test_financial_long_independent.py")
$suites.research += @("tests/test_financial_long_causality.py", "tests/test_financial_portfolio_blocks.py")
$suites.research += @("tests/test_financial_assessment_reporting.py")
$suites.research += @("tests/test_financial_reconciliation.py")
$suites.governance += @("tests/test_registered_long_economic_execution.py")
$suites.research += @("tests/test_registered_source_backup.py")
$suites.governance += @("tests/test_registered_source_backup.py")
$suites.research += @("tests/test_registered_continuous_forward_execution.py")
$suites.research += @("tests/test_registered_long_independent_signal.py", "tests/test_research_layout_boundaries.py")
$suites.research += @("tests/test_research_architecture_regressions.py")
$suites.governance += @("tests/test_research_architecture_regressions.py")
$suites.research += @("tests/test_pipeline_closure_regressions.py")
$suites.governance += @("tests/test_pipeline_closure_regressions.py")
$suites.smoke += @("tests/test_source_baseline.py")
$suites.smoke += @("tests/test_research_layout_boundaries.py")

$python = Resolve-Python
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
$env:PYTHONDONTWRITEBYTECODE = "1"
try {
    if ($Workers -gt 1) {
        if ($PSVersionTable.PSVersion.Major -lt 7) { throw "Parallel test batches require pwsh 7." }
        if ($Suite -eq "all") { throw "Use a named matrix suite for file-isolated parallel batches." }
        $taskBatches = @(for ($taskIndex = 0; $taskIndex -lt $Workers; $taskIndex++) {
            [pscustomobject]@{ Id = $taskIndex; Files = @() }
        })
        $taskFiles = @($suites[$Suite] | Sort-Object -Unique)
        for ($taskIndex = 0; $taskIndex -lt $taskFiles.Count; $taskIndex++) {
            $taskBatches[$taskIndex % $Workers].Files += $taskFiles[$taskIndex]
        }
        $taskResults = @($taskBatches | Where-Object { $_.Files.Count -gt 0 } | ForEach-Object -Parallel {
            $taskBatch = $_
            $taskOutput = & $using:python -m pytest @($taskBatch.Files) -q -p no:cacheprovider --disable-warnings 2>&1
            $taskExit = $LASTEXITCODE
            foreach ($taskLine in $taskOutput) { Write-Host "[batch $($taskBatch.Id)] $taskLine" }
            [pscustomobject]@{ Batch = $taskBatch.Id; ExitCode = $taskExit; Files = $taskBatch.Files.Count }
        } -ThrottleLimit $Workers)
        $taskResults | Format-Table -AutoSize | Out-Host
        if (@($taskResults | Where-Object { $_.ExitCode -ne 0 }).Count -gt 0) { exit 1 }
        exit 0
    }
    & $python -m pytest @($suites[$Suite]) -q -p no:cacheprovider
    exit $LASTEXITCODE
}
finally {
    if ($null -eq $previousBytecode) { Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue }
    else { $env:PYTHONDONTWRITEBYTECODE = $previousBytecode }
}
