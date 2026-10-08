import json
from pathlib import Path

import pandas as pd
import pytest

from analysis.pipeline_contracts import (
    ExecutionProfile,
    ValidationSnapshot,
    canonical_hash,
    describe_artifact,
    status_transition_allowed,
)
from analysis.strategy_factory.research_orchestrator import (
    build_research_run,
    build_shadow_bundle,
    build_native_report_validation,
    build_validation_snapshot,
)
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events
from analysis.strategy_factory.regime_completion_pipeline import _shifted_review
from live_trading.core.shadow_bundle import ShadowBundleError, load_shadow_bundle


def _archived_registry() -> dict:
    path = (
        Path(__file__).resolve().parents[1]
        / "archive"
        / "strategy_restart_20260825"
        / "analysis"
        / "reports"
        / "shadow_paper_candidate_registry.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _archived_registry_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "archive"
        / "strategy_restart_20260825"
        / "analysis"
        / "reports"
        / "shadow_paper_candidate_registry.json"
    )


def _archived_bundle_path(registry: dict) -> Path:
    root = Path(__file__).resolve().parents[1]
    raw = Path(str(registry["candidates"][0]["shadow_bundle"]))
    live = root / raw
    if live.exists():
        return live
    return root / "archive" / "strategy_restart_20260825" / raw


def test_execution_profile_closes_horizon_without_off_by_one():
    profile = ExecutionProfile(timeframe="1h", horizon_bars=72)
    assert profile.validate()[0] is True
    assert profile.expected_exit_index(10) == 82


def test_contract_hash_rejects_non_finite_numbers():
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        canonical_hash({"metric": float("nan")})


@pytest.mark.parametrize("value", ["1", True, float("nan")])
def test_shadow_loader_numeric_contract_does_not_coerce_ambiguous_values(value):
    from live_trading.core.shadow_bundle import _finite_number

    assert _finite_number(value) is False


def test_shadow_bundle_hash_is_verified_on_load(tmp_path):
    registry = _archived_registry()
    bundle_ref = registry["candidates"][0]["shadow_bundle"]
    source = _archived_bundle_path(registry)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["candidate_version"] = str(payload["candidate_version"]) + "_tampered"
    target = tmp_path / "tampered_bundle.json"
    target.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="bundle hash mismatch"):
        load_shadow_bundle(target, require_unfrozen=False, verify_manifest=True, root=target.parent)


def test_archived_observation_bundle_without_research_pass_is_now_rejected():
    registry = _archived_registry()
    bundle_path = _archived_bundle_path(registry)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    from live_trading.core.shadow_bundle import _verify_validation_snapshot

    with pytest.raises(ShadowBundleError, match="research status is not PASS"):
        _verify_validation_snapshot(bundle_path, bundle)
    assert bundle["validation_snapshot_hash"]


def test_shadow_bundle_rejects_manifest_profile_hash_mismatch(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "MANIFEST_PROFILE_HASH")
    manifest_path = path.parent / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run"]["execution_profile_hash"] = "0" * 64
    manifest["run"]["run_hash"] = canonical_hash(
        {key: value for key, value in manifest["run"].items() if key != "run_hash"}
    )
    manifest["manifest_hash"] = canonical_hash({
        "run": manifest["run"],
        "execution_profile": manifest["execution_profile"],
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bundle["artifact_manifest_hash"] = canonical_hash({
        "run": manifest["run"],
        "artifacts": manifest["run"]["artifacts"],
    })
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="execution profile hash mismatch"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


@pytest.mark.parametrize("field", ["immutable_artifacts", "run"])
def test_shadow_bundle_rejects_malformed_manifest_artifact_records(tmp_path, field):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "MANIFEST_ARTIFACT_SHAPE")
    manifest_path = path.parent / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if field == "immutable_artifacts":
        manifest["immutable_artifacts"] = [{"kind": "test_evidence", "sha256": "bad", "byte_size": 1}]
    else:
        manifest["run"]["artifacts"] = {"not": "a list"}
        manifest["run"].pop("run_hash", None)
        manifest["manifest_hash"] = canonical_hash({
            "run": manifest["run"],
            "execution_profile": manifest["execution_profile"],
        })
        bundle["artifact_manifest_hash"] = canonical_hash({
            "run": manifest["run"],
            "artifacts": manifest["run"]["artifacts"],
        })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


def test_shadow_bundle_validation_snapshot_missing_is_rejected(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", "SNAPSHOT_MISSING")
    (path.parent / "validation_snapshot.json").unlink()

    with pytest.raises(ShadowBundleError, match="validation snapshot missing"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


def test_shadow_bundle_cannot_bypass_validation_snapshot_when_manifest_verification_disabled(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", "SNAPSHOT_OPTIONAL")
    (path.parent / "validation_snapshot.json").unlink()

    with pytest.raises(ShadowBundleError, match="validation snapshot missing"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=False, root=path.parent)


def test_shadow_bundle_validation_snapshot_outer_hash_is_verified(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", "SNAPSHOT_TAMPERED")
    snapshot_path = path.parent / "validation_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot["metrics"] = {"tampered": True}
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="validation snapshot hash mismatch"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


def test_shadow_bundle_validation_snapshot_inner_hash_is_verified(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "SNAPSHOT_SELF_HASH")
    snapshot_path = path.parent / "validation_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot["snapshot_hash"] = "tampered"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    bundle["validation_snapshot_hash"] = canonical_hash(snapshot)
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="validation snapshot self-hash mismatch"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


def test_shadow_bundle_validation_snapshot_identity_is_verified(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "SNAPSHOT_IDENTITY")
    snapshot_path = path.parent / "validation_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot["candidate_id"] = "FOREIGN_CANDIDATE"
    snapshot["snapshot_hash"] = canonical_hash(
        {key: value for key, value in snapshot.items() if key != "snapshot_hash"}
    )
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    bundle["validation_snapshot_hash"] = canonical_hash(snapshot)
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="validation snapshot identity mismatch: candidate_id"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


def test_shadow_bundle_allowed_snapshot_requires_explicit_contract_and_safety_pass(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "SNAPSHOT_GATES")
    snapshot_path = path.parent / "validation_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot["gates"] = {}
    snapshot["snapshot_hash"] = canonical_hash(
        {key: value for key, value in snapshot.items() if key != "snapshot_hash"}
    )
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    bundle["validation_snapshot_hash"] = canonical_hash(snapshot)
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="contract_pass is not an explicit PASS"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=False, root=path.parent)


def test_runtime_research_gate_list_tracks_governance():
    from analysis.strategy_factory.research_governance import CHECKS
    from live_trading.core.shadow_bundle import REQUIRED_RESEARCH_GATES

    assert REQUIRED_RESEARCH_GATES == set(CHECKS)


def test_producer_serialized_pass_snapshot_is_accepted_by_loader(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", "ALL_GATES_PASS")
    loaded = load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)
    assert loaded["candidate_id"] == "ALL_GATES_PASS"
    snapshot = json.loads((path.parent / "validation_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["pipeline_status"] == "RESEARCH_PRODUCED"


def test_observation_is_not_admitted_when_manifest_verification_is_disabled(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle

    path, _ = make_bundle(tmp_path / "bundle", "MANIFEST_REQUIRED")
    with pytest.raises(ShadowBundleError, match="requires immutable artifact manifest verification"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=False, root=path.parent)


@pytest.mark.parametrize("mutation, message", [
    (lambda snapshot: snapshot["gates"]["walk_forward"].update(status="NOT_VALIDATED"), "walk_forward is not an explicit PASS"),
    (lambda snapshot: snapshot["gates"].pop("random_p90_beaten"), "random_p90_beaten is not an explicit PASS"),
    (lambda snapshot: snapshot.update(validation_status="RESEARCH_MORE"), "research status is not PASS"),
    (lambda snapshot: snapshot.update(pipeline_status="RESEARCH_MORE"), "research status is not PASS"),
    (lambda snapshot: snapshot["gates"].update(economic_policy_extension={"status": "FAIL"}), "economic_policy_extension is not an explicit PASS"),
    (lambda snapshot: snapshot["gates"].update(economic_policy_extension={"status": "NOT_VALIDATED"}), "economic_policy_extension is not an explicit PASS"),
])
def test_allowed_bundle_rejects_unresolved_research_even_when_resigned(tmp_path, mutation, message):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "UNRESOLVED_RESEARCH")
    snapshot_path = path.parent / "validation_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    mutation(snapshot)
    snapshot["snapshot_hash"] = canonical_hash({key: value for key, value in snapshot.items() if key != "snapshot_hash"})
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    bundle["validation_snapshot_hash"] = canonical_hash(snapshot)
    bundle["validation_status"] = snapshot["validation_status"]
    bundle["bundle_hash"] = canonical_hash({key: value for key, value in bundle.items() if key != "bundle_hash"})
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match=message):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=False, root=path.parent)


@pytest.mark.parametrize("status", ["SHADOW_PAUSED", "SHADOW_EXPIRED"])
def test_shadow_bundle_validation_snapshot_observation_permission_matches_status(tmp_path, status):
    from tests.shadow_bundle_fixture import make_bundle

    path, bundle = make_bundle(tmp_path / "bundle", "SNAPSHOT_STATUS")
    bundle["status"] = status
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="validation snapshot observation permission mismatch"):
        load_shadow_bundle(path, require_unfrozen=False, verify_manifest=True, root=path.parent)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (lambda payload: payload.pop("live_eligibility", None), "live_eligibility_not_blocked"),
            (
                # The canonical hash layer rejects a native NaN before a
                # payload can be signed.  Keep this loader test focused on
                # the semantic type/range boundary with a string token.
                lambda payload: payload["execution_profile"].__setitem__("leverage", "NaN"),
                "execution_profile_leverage_invalid",
            ),
        (
            lambda payload: payload["strategy_parameters"]["execution_policy"].__setitem__(
                "live_execution_enabled", "false"
            ),
            "execution_policy_live_execution_enabled_invalid",
        ),
    ],
)
def test_shadow_bundle_semantics_fail_closed(tmp_path, mutation, error):
    registry = _archived_registry()
    source = _archived_bundle_path(registry)
    payload = json.loads(source.read_text(encoding="utf-8"))
    mutation(payload)
    payload["bundle_hash"] = canonical_hash(
        {key: value for key, value in payload.items() if key != "bundle_hash"}
    )
    target = tmp_path / "invalid_bundle.json"
    target.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match=error):
        load_shadow_bundle(target, require_unfrozen=False, verify_manifest=False, root=target.parent)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (lambda payload: payload.__setitem__("symbols", "BTC/USDT"), "symbols_invalid"),
        (lambda payload: payload.__setitem__("side", "BUY"), "side_invalid"),
        (lambda payload: payload.__setitem__("timeframe", "15m"), "timeframe_unsupported"),
        (lambda payload: payload.__setitem__("status", None), "shadow_status_invalid"),
        (lambda payload: payload["execution_profile"].__setitem__("profile_hash", "tampered"), "execution_profile_hash_invalid"),
    ],
)
def test_shadow_bundle_runtime_contract_rejects_ambiguous_identity(tmp_path, mutation, error):
    registry = _archived_registry()
    source = _archived_bundle_path(registry)
    payload = json.loads(source.read_text(encoding="utf-8"))
    mutation(payload)
    payload["bundle_hash"] = canonical_hash(
        {key: value for key, value in payload.items() if key != "bundle_hash"}
    )
    target = tmp_path / "invalid_runtime_contract.json"
    target.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match=error):
        load_shadow_bundle(target, require_unfrozen=False, verify_manifest=False, root=target.parent)


def test_execution_profile_latency_is_explicit_in_entry_and_exit_index():
    profile = ExecutionProfile(timeframe="1h", horizon_bars=3, entry_latency_bars=2)
    assert profile.expected_entry_index(10) == 13
    assert profile.expected_exit_index(10) == 15


def test_contract_native_replay_stop_gap_uses_adverse_open():
    idx = pd.date_range("2026-01-01", periods=8, freq="1h")
    frame = pd.DataFrame(
        {
            "open": [100.0] * 8,
            "high": [101.0] * 8,
            "low": [99.5] * 8,
            "close": [100.0] * 8,
            "volume": [100.0] * 8,
            "atr14": [1.0] * 8,
        },
        index=idx,
    )
    # Signal at 2 -> entry at 3.  Bar 3 does not hit the 99.0 stop;
    # bar 4 opens through it and must fill at 90, not at the trigger.
    frame.iloc[3, frame.columns.get_loc("low")] = 99.5
    frame.iloc[4, frame.columns.get_loc("open")] = 90.0
    frame.iloc[4, frame.columns.get_loc("low")] = 89.0
    profile = ExecutionProfile(timeframe="1h", horizon_bars=3, fee_bps_per_side=0, slippage_bps_per_side=0)
    rows = replay_events(
        frame,
        [2],
        side="LONG",
        profile=profile,
        exit_spec=ExitSpec(name="gap_stop", horizon_bars=3, stop_atr_mult=1.0),
    )
    assert rows[0]["exit_reason"] == "STOP"
    assert rows[0]["exit_price"] == 90.0


def test_shifted_review_surfaces_leading_controls_for_causal_research():
    review = _shifted_review(
        {
            "-24": {"net_return_bps": 1200.0, "pf": 2.0, "trade_count": 10},
            "0": {"net_return_bps": 800.0, "pf": 1.5, "trade_count": 10},
            "24": {"net_return_bps": 500.0, "pf": 1.2, "trade_count": 10},
        },
        {"net_return_bps": 800.0},
    )
    assert review["status"] == "RESEARCH_REQUIRED"
    assert review["leaders"][0]["shift_bars"] == -24
    assert review["leaders"][0]["delta_vs_actual_bps"] == 400.0
    assert review["leaders"][0]["causal_research_required"] is True


def test_pipeline_status_transition_separates_observation_from_live():
    assert status_transition_allowed("VALIDATION_FAILED", "SHADOW_OBSERVATION_ALLOWED") is True
    assert status_transition_allowed("SHADOW_OBSERVATION_ALLOWED", "LIVE_INELIGIBLE") is True
    assert status_transition_allowed("VALIDATION_FAILED", "SHADOW_RUNNING") is False


def test_artifact_manifest_captures_parquet_hash_schema_and_range(tmp_path):
    path = tmp_path / "trades.parquet"
    pd.DataFrame(
        {
            "signal_time": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"]),
            "exit_time": pd.to_datetime(["2026-01-04T00:00:00Z", "2026-01-05T00:00:00Z"]),
            "net_return_bps": [10.0, -5.0],
        }
    ).to_parquet(path, index=False)
    record = describe_artifact(tmp_path, path, kind="trade_ledger")
    assert record.readable is True
    assert record.sha256
    assert record.row_count == 2
    assert "signal_time" in record.columns
    assert record.time_range["signal_time"]["max"].startswith("2026-01-02")


def test_unregistered_research_run_cannot_emit_shadow_bundle(tmp_path):
    from analysis.strategy_factory.research_governance import BLUEPRINT_FIELDS
    blueprint = tmp_path / "blueprint.json"
    report = tmp_path / "report.json"
    ledger = tmp_path / "trades.parquet"
    blueprint.write_text(json.dumps({key: "test" for key in BLUEPRINT_FIELDS}), encoding="utf-8")
    report.write_text(json.dumps({"schema_version": "test_v1"}), encoding="utf-8")
    pd.DataFrame({"signal_time": pd.to_datetime([], utc=True), "net_return_bps": []}).to_parquet(ledger, index=False)
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    parameters = {
        "entry_policy": {"signal_source": "test", "entry_rule": "next_open", "timeframe": "1h"},
        "exit_policy": {"type": "fixed_plus_protection", "max_horizon_bars": 2, "stop_policy": "atr", "target_policy": "none", "stop_atr_mult": 2.0, "target_rr": 0.0, "time_stop_bars": 2, "same_bar_priority": "stop_before_target"},
        "risk_policy": {"sizing_mode": "fixed_notional", "leverage": 1, "max_loss_pct": 5, "max_symbol_exposure": 1, "max_sleeve_exposure": 1},
        "portfolio_policy": {"max_positions_per_symbol": 1, "reentry_cooldown_bars": 1, "conflict_policy": "one_position_per_symbol"},
        "data_policy": {"required_context": ["ohlcv"], "stale_policy": "block", "gap_policy": "block"},
        "execution_policy": {"fee_bps_per_side": 5, "slippage_bps_per_side": 5, "scenario": "base", "live_execution_enabled": False},
    }
    run, _ = build_research_run(
        root=tmp_path,
        candidate_id="CANDIDATE",
        candidate_version="v1",
        blueprint_path=blueprint,
        report_paths=[report],
        ledger_paths=[ledger],
        data_snapshot_id="data_v1",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters=parameters,
    )
    assert run.governance_gates["protocol_v2"]["status"] == "NOT_VALIDATED"
    validation = build_validation_snapshot(
        run,
        {"profit_factor": 0.8},
        {"monte_carlo_pass": {"status": "FAIL"}, "contract_pass": {"status": "PASS"}},
        contract_ok=True, safety_ok=True,
    )
    assert validation.validation_status == "FAILED"
    assert validation.shadow_observation_allowed is False
    with pytest.raises(ValueError, match="registered research report required"):
        build_shadow_bundle(
            run,
            validation,
            execution_profile=profile,
            symbols=["ETH"],
            sleeve="test",
            side="SHORT",
            timeframe="1h",
            strategy_parameters=parameters,
        )


def test_shadow_bundle_cannot_trust_unbound_observation_permission(tmp_path):
    from analysis.strategy_factory.research_governance import BLUEPRINT_FIELDS

    blueprint = tmp_path / "blueprint.json"
    report = tmp_path / "report.json"
    ledger = tmp_path / "trades.parquet"
    blueprint.write_text(json.dumps({key: "test" for key in BLUEPRINT_FIELDS}), encoding="utf-8")
    report.write_text(json.dumps({"schema_version": "test_v1"}), encoding="utf-8")
    pd.DataFrame({"signal_time": pd.to_datetime([], utc=True), "net_return_bps": []}).to_parquet(ledger, index=False)
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    run, _ = build_research_run(
        root=tmp_path,
        candidate_id="CANDIDATE",
        candidate_version="v1",
        blueprint_path=blueprint,
        report_paths=[report],
        ledger_paths=[ledger],
        data_snapshot_id="data_v1",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters={},
    )
    validation = ValidationSnapshot(
        run_id=run.run_id,
        candidate_id=run.candidate_id,
        candidate_version=run.candidate_version,
        execution_profile_id=run.execution_profile_id,
        metrics={},
        gates={},
        validation_status="RESEARCH_MORE",
        shadow_observation_allowed=True,
        scope=run.scope,
        scenario=run.scenario,
        engine=run.engine,
    )
    with pytest.raises(ValueError, match="not bound to contract/safety gates"):
        build_shadow_bundle(
            run,
            validation,
            execution_profile=profile,
            symbols=["ETH/USDT"],
            sleeve="test_sleeve",
            side="SHORT",
            timeframe="1h",
            strategy_parameters={},
        )


def test_research_run_exports_explicit_provenance_aliases(tmp_path):
    blueprint = tmp_path / "blueprint.json"
    report = tmp_path / "report.json"
    ledger = tmp_path / "trades.parquet"
    blueprint.write_text(json.dumps({"market_mechanism": "test"}), encoding="utf-8")
    report.write_text(json.dumps({"schema_version": "test_v1"}), encoding="utf-8")
    pd.DataFrame(
        {
            "signal_time": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"]),
            "net_return_bps": [1.0, -0.5],
        }
    ).to_parquet(ledger, index=False)
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    run, _ = build_research_run(
        root=tmp_path,
        candidate_id="PROVENANCE",
        candidate_version="v1",
        blueprint_path=blueprint,
        report_paths=[report],
        ledger_paths=[ledger],
        data_snapshot_id="data_v1",
        context_snapshot_id="context_v1",
        execution_profile=profile,
        parameters={"x": 1},
    )
    payload = run.to_dict()
    assert run.parameter_hash == canonical_hash({"x": 1})
    assert payload["code_version"] == payload["code_revision"]
    assert payload["input_data_snapshot_id"] == "data_v1"
    assert payload["feature_snapshot_id"] == "context_v1"
    assert payload["signal_start"].startswith("2026-01-01")
    assert payload["signal_end"].startswith("2026-01-02")
    assert payload["provenance_complete"] is bool(payload["code_revision"])


def test_shadow_bundle_requires_explicit_trade_ledger(tmp_path):
    blueprint = tmp_path / "blueprint.json"
    report = tmp_path / "report.json"
    blueprint.write_text(
        json.dumps(
            {
                "market_mechanism": "test",
                "setup": "test",
                "trigger": "test",
                "confirmation": "test",
                "invalidation": "test",
                "exit_model": "test",
                "risk_model": "test",
                "validation_gates": {"contract": True},
            }
        ),
        encoding="utf-8",
    )
    report.write_text(json.dumps({"schema_version": "test_v1"}), encoding="utf-8")
    profile = ExecutionProfile(timeframe="5m", horizon_bars=2)
    run, _ = build_research_run(
        root=tmp_path,
        candidate_id="NO_LEDGER",
        candidate_version="v1",
        blueprint_path=blueprint,
        report_paths=[report],
        data_snapshot_id="data_v1",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters={},
    )
    validation = build_validation_snapshot(run, {}, {"contract_pass": {"status": "PASS"}}, contract_ok=True, safety_ok=True)
    with pytest.raises(ValueError, match="trade ledger artifact"):
        build_shadow_bundle(
            run,
            validation,
            execution_profile=profile,
            symbols=["ETH/USDT"],
            sleeve="test_sleeve",
            side="SHORT",
            timeframe="5m",
        )


def test_native_report_profile_lineage_is_a_contract_gate(tmp_path):
    blueprint = tmp_path / "blueprint.json"
    report_path = tmp_path / "report.json"
    ledger = tmp_path / "trades.parquet"
    blueprint.write_text(json.dumps({"market_mechanism": "test"}), encoding="utf-8")
    report_path.write_text(json.dumps({"schema_version": "contextual_regime_research_v1"}), encoding="utf-8")
    pd.DataFrame({"signal_time": pd.to_datetime(["2026-01-01T00:00:00Z"]), "net_return_bps": [1.0]}).to_parquet(ledger, index=False)
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    run, _ = build_research_run(
        root=tmp_path,
        candidate_id="NATIVE",
        candidate_version="v1",
        blueprint_path=blueprint,
        report_paths=[report_path],
        ledger_paths=[ledger],
        data_snapshot_id="data_v1",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters={},
    )
    native = {
        "status": "RESEARCH_MORE",
        "lineage": {"execution_profile_hash": "wrong"},
        "pooled": {},
        "gates": {},
    }
    validation = build_native_report_validation(run, native, execution_profile=profile)
    assert validation.shadow_observation_allowed is False
    assert validation.validation_status == "FAILED"

    forged_safety = {
        "status": "RESEARCH_MORE",
        "candidate_id": run.candidate_id,
        "candidate_version": run.candidate_version,
        "lineage": {"execution_profile_hash": canonical_hash(profile.to_dict())},
        "pooled": {},
        "gates": {"safety_pass": {"status": "PASS"}},
    }
    validation = build_native_report_validation(run, forged_safety, execution_profile=profile)
    assert validation.shadow_observation_allowed is False
    assert validation.gates["safety_pass"]["status"] == "FAIL"


def test_native_report_must_be_self_hashed_and_registered(tmp_path):
    blueprint = tmp_path / "blueprint.json"
    report_path = tmp_path / "native_report.json"
    ledger = tmp_path / "trades.parquet"
    blueprint.write_text(json.dumps({"market_mechanism": "test"}), encoding="utf-8")
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    native = {
        "status": "RESEARCH_MORE",
        "candidate_id": "NATIVE_BOUND",
        "candidate_version": "v1",
        "lineage": {"execution_profile_hash": canonical_hash(profile.to_dict())},
        "pooled": {},
        "gates": {},
    }
    native["report_hash"] = canonical_hash(native)
    report_path.write_text(json.dumps(native), encoding="utf-8")
    pd.DataFrame({"signal_time": pd.to_datetime(["2026-01-01T00:00:00Z"]), "net_return_bps": [1.0]}).to_parquet(ledger, index=False)
    run, _ = build_research_run(
        root=tmp_path,
        candidate_id="NATIVE_BOUND",
        candidate_version="v1",
        blueprint_path=blueprint,
        report_paths=[report_path],
        ledger_paths=[ledger],
        data_snapshot_id="data_v1",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters={},
    )
    ref = describe_artifact(tmp_path, report_path, kind="research_report").to_dict()
    validation = build_native_report_validation(run, native, execution_profile=profile, report_artifact_ref=ref)
    assert validation.gates["contract_report_hash"]["status"] == "PASS"
    assert validation.gates["contract_report_artifact"]["status"] == "PASS"
    assert validation.gates["contract_pass"]["status"] == "PASS"
    assert validation.shadow_observation_allowed is False
