"""Self-contained synthetic bundle lineage; never copies research artifacts."""
import json
from analysis.pipeline_contracts import ExecutionProfile, ValidationSnapshot, canonical_hash, sha256_file
from live_trading.core.shadow_bundle import REQUIRED_RESEARCH_GATES


def make_bundle(directory, candidate="SYNTHETIC", leverage=1, risk_sizing=False):
    directory.mkdir(parents=True, exist_ok=True)
    artifact_dir = directory / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "synthetic_evidence.json"
    artifact.write_text('{"synthetic_test_only":true}', encoding="utf-8")
    record = dict(path=str(artifact), kind="test_evidence", sha256=sha256_file(artifact), byte_size=artifact.stat().st_size)
    profile = ExecutionProfile(timeframe="1h", horizon_bars=24, leverage=leverage).to_dict()
    params = dict(
        entry_policy=dict(signal_source=candidate, entry_rule=profile["entry_rule"], timeframe="1h"),
        exit_policy=dict(type="fixed", max_horizon_bars=24, time_stop_bars=24, target_rr=0., stop_policy="atr", target_policy="time_only", stop_atr_mult=2., same_bar_priority="stop_before_target"),
        risk_policy=dict(profile_id="synthetic_risk", sizing_mode="risk_budgeted_margin_paper_only" if risk_sizing else "fixed_notional",
            risk_sizing=risk_sizing, leverage=leverage, risk_budget_pct=0.005, wallet_utilization=0.85,
            cost_buffer_pct=0.004, max_stop_pct=0.065, max_loss_pct=0.5, max_symbol_exposure=1., max_sleeve_exposure=1.),
        portfolio_policy=dict(max_positions_per_symbol=1, reentry_cooldown_bars=24, conflict_policy="one_position_per_symbol_per_sleeve"),
        data_policy=dict(required_context=["ohlcv"], stale_policy="block_signal", gap_policy="block_recovery_and_signal"),
        execution_policy=dict(fee_bps_per_side=5., slippage_bps_per_side=5., scenario="base", live_execution_enabled=False, leverage=leverage))
    run = dict(run_id="synthetic_"+candidate, candidate_id=candidate, candidate_version="test_v1", blueprint_hash=canonical_hash({"test":candidate}),
               parameter_hash=canonical_hash(params), artifacts=[record])
    run["governance_gates"] = {
        key: {"status": "PASS"}
        for key in (*sorted(REQUIRED_RESEARCH_GATES), "protocol_v2", "canonical_decision_trace")
    }
    run["run_hash"] = canonical_hash(run)
    manifest = dict(
        run=run,
        execution_profile=profile,
        immutable_artifacts=[record],
        immutable_artifact_dir=str(artifact_dir),
    )
    manifest["manifest_hash"] = canonical_hash(dict(run=run, execution_profile=profile))
    bundle = dict(schema_version="tradebotu_pipeline_contract_v1", bundle_id="bundle_"+candidate,
        **{k:run[k] for k in ("run_id","candidate_id","candidate_version","blueprint_hash")},
        artifact_manifest_hash=canonical_hash(dict(run=run,artifacts=run["artifacts"])),
        execution_profile=profile, symbols=["BTC/USDT","ETH/USDT","SOL/USDT"], sleeve=candidate,
        component=candidate+"::1h::h24", side="SHORT", timeframe="1h", strategy_parameters=params,
        required_context=["ohlcv"], validation_status="PASS", parity_scenario_id="synthetic:base",
        live_execution_enabled=False, live_eligibility="LIVE_INELIGIBLE", research_scope="full",
        research_scenario_id="base", research_engine="synthetic", status="SHADOW_OBSERVATION_ALLOWED")
    snapshot = ValidationSnapshot(
        run_id=run["run_id"], candidate_id=run["candidate_id"], candidate_version=run["candidate_version"],
        execution_profile_id=profile["profile_id"], metrics={}, validation_status="PASS",
        shadow_observation_allowed=True, live_eligibility="LIVE_INELIGIBLE", scope="full", scenario="base",
        engine="synthetic", source_artifact_hashes=(), generated_at="2026-01-01T00:00:00+00:00",
        gates={key: {"status": "PASS"} for key in (*sorted(REQUIRED_RESEARCH_GATES), "protocol_v2", "canonical_decision_trace", "contract_pass", "safety_pass")},
    ).to_dict()
    bundle["validation_snapshot_hash"] = canonical_hash(snapshot)
    bundle["bundle_hash"] = canonical_hash(bundle)
    (directory/"artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory/"validation_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    path = directory/"shadow_bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    return path, bundle
