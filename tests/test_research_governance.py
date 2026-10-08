from copy import deepcopy
import hashlib
import json

import pandas as pd
import pytest

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.research_governance import CHECKS, BLUEPRINT_FIELDS, register, validate_report, file_hash
from tests.research_governance_fixture import registered_report


IDENTITY = {
    "candidate_id": "CANDIDATE",
    "candidate_version": "v1",
    "registration_hash": "r" * 64,
}


def _write_identity_artifact(tmp_path, name, body):
    path = tmp_path / name
    payload = {**IDENTITY, **body}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return {"path": path.name, "sha256": file_hash(path)}


@pytest.fixture
def protocol(tmp_path):
    blueprint = tmp_path / "blueprint.json"
    blueprint.write_text(json.dumps({key: "test" for key in BLUEPRINT_FIELDS}), encoding="utf-8")
    ledger = tmp_path / "trades.json"
    ledger.write_text('{"trades": []}', encoding="utf-8")
    path, plan, report = registered_report(tmp_path, blueprint, ledger, ExecutionProfile(timeframe="1h", horizon_bars=2), {})

    # The legacy shared fixture used outcome rows unrelated to its persisted
    # ledger. Keep this contract fixture useful under the stricter causality
    # validator by making its one emitted signal and receipt match the exact
    # registered trade ledger, then refreshing the artifact hashes.
    causality_ref = report["checks"]["causality"]["evidence"]
    causality_path = tmp_path / causality_ref["path"]
    causality = json.loads(causality_path.read_text(encoding="utf-8"))
    ledger_ref = report["artifacts"]["ledger"]
    ledger_payload = json.loads((tmp_path / ledger_ref["path"]).read_text(encoding="utf-8"))
    trade = ledger_payload["trades"][0]
    full_ref = causality["prefix_checks"][0]["full_signal_mask"]
    mask_refs = {
        full_ref["path"]: full_ref,
        **{
            item["prefix_signal_mask"]["path"]: item["prefix_signal_mask"]
            for item in causality["prefix_checks"]
        },
    }
    for relative_path in mask_refs:
        mask_path = tmp_path / relative_path
        mask = json.loads(mask_path.read_text(encoding="utf-8"))
        for decision in mask["decisions"]:
            decision["signal"] = pd.Timestamp(decision["time"]) == pd.Timestamp(
                trade["signal_available_at"]
            )
        mask["true_count"] = sum(bool(item["signal"]) for item in mask["decisions"])
        mask["sha256"] = hashlib.sha256(
            "\n".join(
                f"{item['time'].replace('Z', '+00:00')}|{int(item['signal'])}"
                for item in mask["decisions"]
            ).encode()
        ).hexdigest()
        mask_path.write_text(json.dumps(mask), encoding="utf-8")
        mask_refs[relative_path]["sha256"] = file_hash(mask_path)
    for item in causality["prefix_checks"]:
        item["full_signal_mask"]["sha256"] = file_hash(
            tmp_path / item["full_signal_mask"]["path"]
        )
        item["prefix_signal_mask"]["sha256"] = file_hash(
            tmp_path / item["prefix_signal_mask"]["path"]
        )

    outcome_ref = causality["outcome_availability_artifact"]
    outcome_path = tmp_path / outcome_ref["path"]
    outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
    outcome["source_ledger_artifact"] = ledger_ref
    outcome["rows"] = [{
        "trade_id": trade["trade_id"],
        "symbol": trade["symbol"],
        "signal_available_at": trade["signal_available_at"],
        "outcome_available_at": trade["outcome_available_at"],
    }]
    outcome["outcome_count"] = len(outcome["rows"])
    outcome_path.write_text(json.dumps(outcome), encoding="utf-8")
    outcome_ref["sha256"] = file_hash(outcome_path)
    causality_path.write_text(json.dumps(causality), encoding="utf-8")
    causality_ref["sha256"] = file_hash(causality_path)
    # The fixture's shared generic input is not an immutable, symbol-resolved
    # OHLC snapshot. Do not let its old metadata-only data_coverage PASS remain
    # authoritative in report-level contract tests.
    report["checks"]["data_coverage"] = {
        "status": "NOT_VALIDATED",
        "reason": "synthetic fixture does not pin symbol-resolved OHLC input",
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    return tmp_path, path, plan, report


def test_complete_report_is_not_quality_pass(protocol):
    root, _, _, report = protocol
    result = validate_report(report, root)
    assert result["status"] == "REPORT_CONTRACT_PASS"
    assert result["research_status"] == "RESEARCH_MORE"
    assert "fresh_untouched_holdout_missing" in result["unresolved"]
    assert result["live_eligibility"] == "BLOCKED"
    assert result["ledger_reconciliation"]["status"] == "PASS"


def test_plan_and_report_shape_errors_are_explicit(protocol):
    root, _, plan, report = protocol
    from analysis.strategy_factory.research_governance import validate_plan

    malformed_plan = deepcopy(plan)
    malformed_plan["inputs"] = "not-a-list"
    with pytest.raises(ValueError, match="inputs must be"):
        validate_plan(malformed_plan, root)

    malformed_report = deepcopy(report)
    malformed_report["artifacts"] = []
    with pytest.raises(ValueError, match="report artifacts object"):
        validate_report(malformed_report, root)


def test_pass_evidence_cannot_hide_invented_headline(protocol):
    root, _, _, report = protocol
    report["metrics"]["evaluation"]["net_bps"] = 70000.
    with pytest.raises(ValueError, match="metric mismatch"):
        validate_report(report, root)


def test_metadata_only_pass_evidence_is_rejected(protocol):
    root, _, _, report = protocol
    registration = json.loads((root / report["registration"]["path"]).read_text(encoding="utf-8"))
    evidence = root / "metadata_only_causality.json"
    evidence.write_text(
        json.dumps({
            "check_id": "causality",
            "method": "prefix_invariance_and_outcome_availability",
            "status": "PASS",
            "candidate_id": report["candidate_id"],
            "candidate_version": report["candidate_version"],
            "registration_hash": registration["registration_hash"],
        }),
        encoding="utf-8",
    )
    report["checks"]["causality"] = {
        "status": "PASS",
        "evidence": {"path": evidence.name, "sha256": file_hash(evidence)},
    }

    with pytest.raises(ValueError, match="method-specific measurements"):
        validate_report(report, root)


def test_event_alias_conflicts_are_not_silently_resolved():
    from analysis.strategy_factory.research_governance import _normalise_event_rows

    row = {
        "symbol": "BTC",
        "signal_time": "2024-01-01T00:00:00Z",
        "signal_available_at": "2024-01-01T01:00:00Z",
        "entry_time": "2024-01-01T02:00:00Z",
        "outcome_available_at": "2024-01-01T03:00:00Z",
        "net_return_bps": 10.0,
    }

    with pytest.raises(ValueError, match="conflicting timestamp aliases"):
        _normalise_event_rows([row], "events")


def test_performance_gates_are_fixed_checks_and_require_persisted_rows(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    performance_fields = {
        "minimum_closed_trades": {"trade_count": 2, "required": 1},
        "full_pf": {"profit_factor": 2.0, "threshold": 1.2},
        "recent_positive": {
            "net_bps": 2.0,
            "trade_count": 2,
            "window": {"start": "2024-01-01T00:00:00Z", "end": "2024-02-01T00:00:00Z"},
        },
        "holdout_positive": {
            "net_bps": 2.0,
            "trade_count": 2,
            "window": {"start": "2024-02-01T00:00:00Z", "end": "2024-03-01T00:00:00Z"},
        },
        "stress_positive": {
            "net_bps": 2.0,
            "trade_count": 2,
            "window": {"start": "2024-03-01T00:00:00Z", "end": "2024-04-01T00:00:00Z"},
        },
        "max_drawdown": {"max_drawdown_bps": 0.0, "threshold_bps": 10.0},
    }
    assert set(performance_fields).issubset(CHECKS)
    for name, fields in performance_fields.items():
        evidence = {**IDENTITY, "check_id": name, "method": CHECKS[name], "status": "PASS", **fields}
        with pytest.raises(ValueError, match="identity-bound performance artifact"):
            _validate_pass_evidence(name, evidence, tmp_path)


def test_performance_gate_recomputes_persisted_rows_instead_of_trusting_pf(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    artifact = _write_identity_artifact(
        tmp_path,
        "full_metrics.json",
        {"rows": [{"net_bps": 10.0}, {"net_bps": -5.0}], "profit_factor": 2.0},
    )
    source = _write_identity_artifact(tmp_path, "full_source.json", {"artifact_kind": "trade_ledger", "rows": 2})
    evidence = {
        **IDENTITY,
        "check_id": "full_pf",
        "method": CHECKS["full_pf"],
        "status": "PASS",
        "profit_factor": 2.5,
        "threshold": 1.2,
        "measurement_artifact": artifact,
        "source_artifact": source,
    }
    with pytest.raises(ValueError, match="profit factor"):
        _validate_pass_evidence("full_pf", evidence, tmp_path)


def test_ledger_arithmetic_pass_cannot_be_metadata_only(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps({"trades": [{"trade_id": "t1", "net_return_bps": 10.0}]}),
        encoding="utf-8",
    )
    evidence = {
        **IDENTITY,
        "check_id": "ledger_arithmetic",
        "method": CHECKS["ledger_arithmetic"],
        "status": "PASS",
        "ledger_artifact": {"path": ledger.name, "sha256": file_hash(ledger)},
        "rows": 1,
        "max_abs_price_error_bps": 0.0,
        "max_abs_cost_error_bps": 0.0,
    }

    with pytest.raises(ValueError, match="requires LONG or SHORT side"):
        _validate_pass_evidence("ledger_arithmetic", evidence, tmp_path)


def test_performance_pass_is_bound_to_registered_ledger_and_window(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    ledger = tmp_path / "registered_ledger.json"
    ledger.write_text(json.dumps({"trades": [
        {"trade_id": "t1", "signal_available_at": "2024-02-01T00:00:00Z", "net_bps": 10.0},
        {"trade_id": "t2", "signal_available_at": "2024-03-01T00:00:00Z", "net_bps": -5.0},
    ]}), encoding="utf-8")
    ledger_ref = {"path": ledger.name, "sha256": file_hash(ledger)}
    measurement = tmp_path / "full_pf_measurement.json"
    measurement.write_text(json.dumps({
        **identity,
        "rows": [
            {"trade_id": "t1", "signal_available_at": "2024-02-01T00:00:00Z", "net_bps": 10.0},
            {"trade_id": "t2", "signal_available_at": "2024-03-01T00:00:00Z", "net_bps": -5.0},
        ],
        "profit_factor": 2.0,
        "source_artifact": ledger_ref,
        "window": {"window_id": "full_scope", "start": "2024-01-01T00:00:00Z", "end": "2025-01-01T00:00:00Z"},
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "full_pf",
        "method": CHECKS["full_pf"],
        "status": "PASS",
        "profit_factor": 2.0,
        "threshold": 1.2,
        "performance_artifact": {"path": measurement.name, "sha256": file_hash(measurement)},
        "source_artifact": ledger_ref,
        "window": {"window_id": "full_scope", "start": "2024-01-01T00:00:00Z", "end": "2025-01-01T00:00:00Z"},
    }
    context = {
        "plan": {
            "scope": {"start": "2024-01-01T00:00:00Z", "end": "2025-01-01T00:00:00Z"},
            "split": {"holdout_start": "2024-10-01T00:00:00Z"},
        },
        "registered_ledger_ref": ledger_ref,
    }
    _validate_pass_evidence("full_pf", evidence, tmp_path, context=context)

    evidence["window"]["end"] = "2024-12-31T00:00:00Z"
    with pytest.raises(ValueError, match="outside the registered window"):
        _validate_pass_evidence("full_pf", evidence, tmp_path, context=context)


def test_performance_gate_cannot_lower_canonical_thresholds(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    minimum_artifact = _write_identity_artifact(
        tmp_path,
        "minimum_rows.json",
        {"rows": [{"net_bps": 1.0} for _ in range(80)]},
    )
    minimum_source = _write_identity_artifact(tmp_path, "minimum_source.json", {"artifact_kind": "trade_ledger", "rows": 80})
    minimum = {
        **IDENTITY,
        "check_id": "minimum_closed_trades",
        "method": CHECKS["minimum_closed_trades"],
        "status": "PASS",
        "trade_count": 80,
        "required": 79,
        "performance_artifact": minimum_artifact,
        "source_artifact": minimum_source,
    }
    with pytest.raises(ValueError, match="canonical threshold"):
        _validate_pass_evidence("minimum_closed_trades", minimum, tmp_path)

    pf_artifact = _write_identity_artifact(
        tmp_path,
        "pf_rows.json",
        {"rows": [{"net_bps": 10.0}, {"net_bps": -5.0}]},
    )
    pf_source = _write_identity_artifact(tmp_path, "pf_source.json", {"artifact_kind": "trade_ledger", "rows": 2})
    full_pf = {
        **IDENTITY,
        "check_id": "full_pf",
        "method": CHECKS["full_pf"],
        "status": "PASS",
        "profit_factor": 2.0,
        "threshold": 1.19,
        "performance_artifact": pf_artifact,
        "source_artifact": pf_source,
    }
    with pytest.raises(ValueError, match="canonical threshold"):
        _validate_pass_evidence("full_pf", full_pf, tmp_path)


def test_max_drawdown_pass_requires_mark_to_market_timeline(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    artifact = _write_identity_artifact(
        tmp_path,
        "drawdown_rows.json",
        {"rows": [{"net_bps": 1.0}, {"net_bps": -1.0}]},
    )
    source = _write_identity_artifact(tmp_path, "drawdown_source.json", {"artifact_kind": "trade_ledger"})
    evidence = {
        **IDENTITY,
        "check_id": "max_drawdown",
        "method": CHECKS["max_drawdown"],
        "status": "PASS",
        "max_drawdown_bps": 0.0,
        "threshold_bps": 10.0,
        "performance_artifact": artifact,
        "source_artifact": source,
    }
    with pytest.raises(ValueError, match="mark-to-market timeline"):
        _validate_pass_evidence("max_drawdown", evidence, tmp_path)


def test_max_drawdown_pass_reconciles_timeline_to_registered_valuation_rows(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    ledger = tmp_path / "valuation_ledger.json"
    ledger.write_text(json.dumps({
        **identity,
        "trades": [
            {
                "trade_id": "t1",
                "symbol": "ETH",
                "side": "LONG",
                "signal_available_at": "2024-01-01T00:00:00Z",
                "entry_time": "2024-01-01T00:00:00Z",
                "exit_time": "2024-01-01T02:00:00Z",
                "entry_price": 100.0,
                "exit_price": 105.0,
                "quantity": 1.0,
                "notional_usdt": 100.0,
                "net_bps": 500.0,
            },
        ],
    }), encoding="utf-8")
    ledger_ref = {"path": ledger.name, "sha256": file_hash(ledger)}
    mark_source = tmp_path / "mark_source.json"
    mark_source.write_text(json.dumps({
        "rows": [
            {"timestamp": "2024-01-01T00:00:00Z", "close": 100.0},
            {"timestamp": "2024-01-01T01:00:00Z", "close": 110.0},
            {"timestamp": "2024-01-01T02:00:00Z", "close": 105.0},
        ]
    }), encoding="utf-8")
    mark_source_ref = {"path": mark_source.name, "sha256": file_hash(mark_source), "role": "context"}
    measurement = tmp_path / "drawdown_measurement.json"
    measurement.write_text(json.dumps({
        **identity,
        "source_artifact": ledger_ref,
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "mark_to_market_source_artifact": mark_source_ref,
        "timeline": [
            {"timestamp": "2024-01-01T00:00:00Z", "source_timestamp": "2024-01-01T00:00:00Z", "mark_price": 100.0, "equity": 100.0, "equity_bps": 0.0},
            {"timestamp": "2024-01-01T01:00:00Z", "source_timestamp": "2024-01-01T01:00:00Z", "mark_price": 110.0, "equity": 110.0, "equity_bps": 1000.0},
            {"timestamp": "2024-01-01T02:00:00Z", "source_timestamp": "2024-01-01T02:00:00Z", "mark_price": 105.0, "equity": 105.0, "equity_bps": 500.0},
        ],
        "max_drawdown_bps": 500.0,
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "max_drawdown",
        "method": CHECKS["max_drawdown"],
        "status": "PASS",
        "max_drawdown_bps": 500.0,
        "threshold_bps": 1000.0,
        "performance_artifact": {"path": measurement.name, "sha256": file_hash(measurement)},
        "source_artifact": ledger_ref,
        "window": {"window_id": "full_scope", "start": "2024-01-01T00:00:00Z", "end": "2024-01-03T00:00:00Z"},
    }
    context = {
        "plan": {
            "scope": {
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-01T02:00:00Z",
                "symbols": ["ETH"],
                "timeframe": "1h",
            },
            "split": {"holdout_start": "2024-01-02T00:00:00Z"},
            "execution": {"portfolio_initial_equity_usd": 100.0},
            "inputs": [mark_source_ref],
        },
        "registered_ledger_ref": ledger_ref,
    }
    _validate_pass_evidence("max_drawdown", evidence, tmp_path, context=context)

    measurement.write_text(measurement.read_text(encoding="utf-8").replace(
        '"source_timestamp": "2024-01-01T02:00:00Z"',
        '"source_timestamp": "2024-01-01T02:05:00Z"',
    ), encoding="utf-8")
    evidence["performance_artifact"]["sha256"] = file_hash(measurement)
    with pytest.raises(ValueError, match="mark timestamp"):
        _validate_pass_evidence("max_drawdown", evidence, tmp_path, context=context)

    measurement_payload = json.loads(measurement.read_text(encoding="utf-8"))
    measurement_payload["timeline"][1]["mark_price"] = 120.0
    measurement.write_text(json.dumps(measurement_payload), encoding="utf-8")
    evidence["performance_artifact"]["sha256"] = file_hash(measurement)
    with pytest.raises(ValueError, match="mark price"):
        _validate_pass_evidence("max_drawdown", evidence, tmp_path, context=context)


def test_performance_pass_rejects_reconciled_but_below_quality_threshold(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    pf_artifact = _write_identity_artifact(
        tmp_path,
        "below_threshold_pf.json",
        {"rows": [{"net_bps": 10.0}, {"net_bps": -9.0}]},
    )
    source = _write_identity_artifact(tmp_path, "below_threshold_source.json", {"artifact_kind": "trade_ledger"})
    pf_evidence = {
        **IDENTITY,
        "check_id": "full_pf",
        "method": CHECKS["full_pf"],
        "status": "PASS",
        "profit_factor": 10.0 / 9.0,
        "threshold": 1.2,
        "performance_artifact": pf_artifact,
        "source_artifact": source,
    }
    with pytest.raises(ValueError, match="below the declared threshold"):
        _validate_pass_evidence("full_pf", pf_evidence, tmp_path)

    recent_artifact = _write_identity_artifact(
        tmp_path,
        "negative_recent.json",
        {"rows": [{"net_bps": -1.0}, {"net_bps": 0.0}]},
    )
    recent_evidence = {
        **IDENTITY,
        "check_id": "recent_positive",
        "method": CHECKS["recent_positive"],
        "status": "PASS",
        "trade_count": 2,
        "net_bps": -1.0,
        "performance_artifact": recent_artifact,
        "source_artifact": source,
    }
    with pytest.raises(ValueError, match="not positive"):
        _validate_pass_evidence("recent_positive", recent_evidence, tmp_path)


def test_report_requires_performance_gates_in_fixed_check_matrix(protocol):
    root, _, _, report = protocol
    changed = deepcopy(report)
    changed["checks"].pop("holdout_positive")
    with pytest.raises(ValueError, match="fixed check matrix"):
        validate_report(changed, root)


def test_data_coverage_rejects_hash_valid_non_data_json(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    freeze = tmp_path / "pipeline_freeze.json"
    freeze.write_text(json.dumps({"status": "FROZEN"}), encoding="utf-8")
    evidence = {
        "check_id": "data_coverage",
        "method": "source_level_continuity",
        "status": "PASS",
        "scope": {"symbols": ["BTC"]},
        "inputs": [{
            "path": freeze.name,
            "sha256": file_hash(freeze),
            "role": "data",
            "status": "PASS",
            "rows": 1,
            "scope_rows": 1,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
        }],
        "failed_inputs": [],
    }

    with pytest.raises(ValueError, match="data artifact marker"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path)

    fake_parquet = tmp_path / "fake.parquet"
    fake_parquet.write_bytes(b"not parquet data")
    evidence["inputs"][0].update(path=fake_parquet.name, sha256=file_hash(fake_parquet))
    with pytest.raises(ValueError, match="parquet input is not readable"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path)


def test_data_coverage_context_binds_json_records_to_registered_scope(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    data_path = tmp_path / "ETHUSDT_1h.json"
    plan_scope = {
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-01-01T01:00:00Z",
        "symbols": ["ETH"],
        "timeframe": "1h",
    }
    data_path.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "rows": 2,
        "scope": {"start": plan_scope["start"], "end": plan_scope["end"]},
        "symbols": ["ETH"],
        "timeframe": "1h",
        "records": [
            {"timestamp": "2024-01-01T00:00:00Z", "open": 100, "high": 101, "low": 99, "close": 100},
            {"timestamp": "2024-01-01T01:00:00Z", "open": 100, "high": 101, "low": 99, "close": 100},
        ],
    }), encoding="utf-8")
    data_ref = {"path": data_path.name, "sha256": file_hash(data_path), "role": "data"}
    evidence = {
        "check_id": "data_coverage",
        "method": CHECKS["data_coverage"],
        "status": "PASS",
        "scope": plan_scope,
        "inputs": [{
            **data_ref,
            "status": "PASS",
            "rows": 2,
            "scope_rows": 2,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
            "grid_extras": 0,
        }],
        "failed_inputs": [],
    }
    context = {"plan": {"scope": plan_scope, "inputs": [data_ref]}}
    _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)

    context_path = tmp_path / "ETHUSDT_funding.json"
    context_path.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "rows": 2,
        "scope": {"start": plan_scope["start"], "end": plan_scope["end"]},
        "symbols": ["ETH"],
        "timeframe": "1h",
        "records": [
            {"timestamp": "2024-01-01T00:00:00Z", "funding_rate": 0.0},
            {"timestamp": "2024-01-01T01:00:00Z", "funding_rate": 0.0},
        ],
    }), encoding="utf-8")
    context_ref = {"path": context_path.name, "sha256": file_hash(context_path), "role": "context"}
    context["plan"]["inputs"] = [data_ref, context_ref]
    with pytest.raises(ValueError, match="every registered data/context input"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)
    context["plan"]["inputs"] = [data_ref]

    tampered = json.loads(data_path.read_text(encoding="utf-8"))
    tampered["symbols"] = ["BTC"]
    data_path.write_text(json.dumps(tampered), encoding="utf-8")
    updated_ref = {"path": data_path.name, "sha256": file_hash(data_path), "role": "data"}
    evidence["inputs"][0].update(updated_ref)
    context["plan"]["inputs"] = [updated_ref]
    with pytest.raises(ValueError, match="scope/symbol/timeframe mismatch"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)


def _scoped_context_coverage_case(tmp_path, outside_mark_price, in_scope_mark_price):
    data_path = tmp_path / "ETHUSDT_1h.json"
    path = tmp_path / "ETHUSDT_funding.json"
    scope = {
        "start": "2024-01-01T01:00:00Z",
        "end": "2024-01-01T01:00:00Z",
        "symbols": ["ETH"],
        "timeframe": "1h",
    }
    data_path.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "rows": 1,
        "scope": {"start": scope["start"], "end": scope["end"]},
        "symbols": ["ETH"],
        "timeframe": "1h",
        "records": [{
            "timestamp": scope["start"],
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
        }],
    }), encoding="utf-8")
    data_ref = {"path": data_path.name, "sha256": file_hash(data_path), "role": "data"}
    path.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "scope": {"start": scope["start"], "end": scope["end"]},
        "symbols": ["ETH"],
        "timeframe": "1h",
        "records": [
            {"timestamp": "2024-01-01T00:00:00Z", "funding_rate": 0.0, "mark_price": outside_mark_price},
            {"timestamp": scope["start"], "funding_rate": 0.0, "mark_price": in_scope_mark_price},
        ],
    }), encoding="utf-8")
    ref = {"path": path.name, "sha256": file_hash(path), "role": "context"}
    evidence = {
        "check_id": "data_coverage",
        "method": CHECKS["data_coverage"],
        "status": "PASS",
        "scope": scope,
        "inputs": [{
            **data_ref,
            "status": "PASS",
            "rows": 1,
            "scope_rows": 1,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
            "grid_extras": 0,
        }, {
            **ref,
            "status": "PASS",
            "rows": 2,
            "scope_rows": 1,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
            "grid_extras": 0,
        }],
        "failed_inputs": [],
    }
    context = {"plan": {"scope": scope, "inputs": [data_ref, ref]}}
    return evidence, context


def test_data_coverage_accepts_out_of_scope_mark_price_null(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    evidence, context = _scoped_context_coverage_case(tmp_path, None, 100.0)
    _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)


def test_data_coverage_rejects_in_scope_mark_price_null(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    evidence, context = _scoped_context_coverage_case(tmp_path, 100.0, None)
    with pytest.raises(ValueError, match="non-finite market values"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)


def test_data_coverage_rejects_out_of_scope_nonpositive_price(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    evidence, context = _scoped_context_coverage_case(tmp_path, -1.0, 100.0)
    with pytest.raises(ValueError, match="non-positive market prices"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)


def test_data_coverage_rejects_out_of_scope_ohlc_envelope_violation(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    path = tmp_path / "BTCUSDT_1h.json"
    scope = {
        "start": "2024-01-01T01:00:00Z",
        "end": "2024-01-01T01:00:00Z",
        "symbols": ["BTC"],
        "timeframe": "1h",
    }
    path.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "scope": {"start": scope["start"], "end": scope["end"]},
        "symbols": scope["symbols"],
        "timeframe": scope["timeframe"],
        "records": [
            {"timestamp": "2024-01-01T00:00:00Z", "open": 100.0, "high": 99.0, "low": 98.0, "close": 100.0},
            {"timestamp": scope["start"], "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5},
        ],
    }), encoding="utf-8")
    ref = {"path": path.name, "sha256": file_hash(path), "role": "data"}
    evidence = {
        "check_id": "data_coverage",
        "method": CHECKS["data_coverage"],
        "status": "PASS",
        "scope": scope,
        "inputs": [{
            **ref,
            "status": "PASS",
            "rows": 2,
            "scope_rows": 1,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
            "grid_extras": 0,
        }],
        "failed_inputs": [],
    }
    context = {"plan": {"scope": scope, "inputs": [ref]}}
    with pytest.raises(ValueError, match="OHLC envelope violations"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)


def test_data_coverage_reads_tabular_content_instead_of_trusting_counters(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    path = tmp_path / "BTCUSDT_1h.parquet"
    stamps = pd.to_datetime(["2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z"])
    pd.DataFrame({
        "timestamp": stamps,
        "open": [100.0, 100.0],
        "high": [101.0, 101.0],
        "low": [99.0, 99.0],
        "close": [100.5, 100.5],
    }).to_parquet(path, index=False)
    scope = {
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-01-01T00:00:00Z",
        "symbols": ["BTC"],
        "timeframe": "1h",
    }
    ref = {"path": path.name, "sha256": file_hash(path), "role": "data"}
    evidence = {
        "check_id": "data_coverage",
        "method": CHECKS["data_coverage"],
        "status": "PASS",
        "scope": scope,
        "inputs": [{
            **ref,
            "status": "PASS",
            # These values are intentionally forged; the validator must read
            # and reject the duplicate timestamp from the actual artifact.
            "rows": 2,
            "scope_rows": 2,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
            "grid_extras": 0,
        }],
        "failed_inputs": [],
    }
    context = {"plan": {"scope": scope, "inputs": [ref]}}
    with pytest.raises(ValueError, match="duplicate timestamp count"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path, context=context)


def test_data_coverage_rejects_ohlc_envelope_violation(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    path = tmp_path / "BTCUSDT_1h.json"
    scope = {
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-01-01T00:00:00Z",
        "symbols": ["BTC"],
        "timeframe": "1h",
    }
    path.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "records": [{
            "timestamp": scope["start"],
            "open": 100,
            "high": 99,
            "low": 98,
            "close": 100,
        }],
    }), encoding="utf-8")
    ref = {"path": path.name, "sha256": file_hash(path), "role": "data"}
    evidence = {
        "check_id": "data_coverage",
        "method": CHECKS["data_coverage"],
        "status": "PASS",
        "scope": scope,
        "inputs": [{
            **ref,
            "status": "PASS",
            "rows": 1,
            "scope_rows": 1,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
        }],
        "failed_inputs": [],
    }

    with pytest.raises(ValueError, match="OHLC envelope"):
        _validate_pass_evidence(
            "data_coverage",
            evidence,
            tmp_path,
            context={"plan": {"scope": scope, "inputs": [ref]}},
        )


def test_data_coverage_rejects_unimplemented_feather_format(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    path = tmp_path / "BTCUSDT_1h.feather"
    path.write_bytes(b"not a data frame")
    evidence = {
        "check_id": "data_coverage",
        "method": CHECKS["data_coverage"],
        "status": "PASS",
        "scope": {"symbols": ["BTC"], "timeframe": "1h"},
        "inputs": [{
            "path": path.name,
            "sha256": file_hash(path),
            "role": "data",
            "status": "PASS",
            "rows": 1,
            "scope_rows": 1,
            "duplicate_timestamps": 0,
            "grid_gaps": 0,
        }],
        "failed_inputs": [],
    }
    with pytest.raises(ValueError, match="supported data artifact"):
        _validate_pass_evidence("data_coverage", evidence, tmp_path)


def test_independent_signal_rejects_hash_valid_metadata_only_artifacts(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    freeze = tmp_path / "pipeline_freeze.json"
    freeze.write_text(json.dumps({"status": "FROZEN"}), encoding="utf-8")
    ref = {"path": freeze.name, "sha256": file_hash(freeze)}
    evidence = {
        "check_id": "independent_signal",
        "method": "separate_signal_implementation",
        "status": "PASS",
        "source_read_guard": "PASS",
        "parity_comparison": "PASS",
        "generated_event_count": 1,
        "implementation_artifact": ref,
        "comparison_artifact": ref,
    }

    with pytest.raises(ValueError, match="identity-bound artifact"):
        _validate_pass_evidence("independent_signal", evidence, tmp_path)


def test_independent_signal_rejects_self_consistent_but_unexecuted_implementation(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}

    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return {"path": name, "sha256": file_hash(path)}

    implementation_source = tmp_path / "second_signal.py"
    implementation_source.write_text("def signal(row):\n    return True\n", encoding="utf-8")
    implementation_source_ref = {"path": implementation_source.name, "sha256": file_hash(implementation_source)}
    event_rows = {"events": [{
        "candidate_id": identity["candidate_id"],
        "candidate_version": identity["candidate_version"],
        "symbol": "BTC", "signal_time": "2024-01-01T00:00:00Z",
        "entry_time": "2024-01-01T01:00:00Z", "outcome_available_at": "2024-01-01T02:00:00Z",
        "net_return_bps": 5.0,
    }]}
    source_ref = write("source_events.json", event_rows)
    generated_ref = write("generated_events.json", event_rows)
    implementation_ref = write("implementation.json", {
        **identity, "implementation": "second_signal.signal",
        "source_read_guard": "PASS", "generated_event_count": 1,
        "implementation_source": implementation_source_ref,
    })
    comparison_ref = write("comparison.json", {
        **identity, "status": "PASS", "expected_count": 1, "actual_count": 1,
        "mismatch_count": 0, "expected_net_bps": 5.0, "actual_net_bps": 5.0,
        "source_artifact": source_ref, "generated_artifact": generated_ref,
    })
    decisions = [{"time": "2024-01-01T00:00:00Z", "signal": True}]
    mask_hash = hashlib.sha256(b"2024-01-01T00:00:00+00:00|1").hexdigest()
    snapshot = {"symbol": "BTC", "rows": 1, "true_count": 1, "decisions": decisions, "sha256": mask_hash}
    evidence = {
        **identity, "check_id": "independent_signal",
        "method": "separate_signal_implementation", "status": "PASS",
        "source_read_guard": "PASS", "parity_comparison": "PASS",
        "generated_event_count": 1,
        "implementation_artifact": implementation_ref,
        "comparison_artifact": comparison_ref,
        "signal_mask_comparison": {
            "status": "PASS", "mismatch_count": 0,
            "by_symbol": {"BTC": {"expected": snapshot, "actual": snapshot}},
        },
    }

    with pytest.raises(ValueError, match="executing a distinct signal implementation"):
        _validate_pass_evidence("independent_signal", evidence, tmp_path)

    wrong_rows = json.loads((tmp_path / "generated_events.json").read_text(encoding="utf-8"))
    wrong_rows["events"][0]["candidate_id"] = "OTHER_CANDIDATE"
    generated_ref = write("generated_events.json", wrong_rows)
    comparison_payload = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    comparison_payload["generated_artifact"] = generated_ref
    evidence["comparison_artifact"] = write("comparison.json", comparison_payload)
    with pytest.raises(ValueError, match="not bound to registered candidate_id"):
        _validate_pass_evidence("independent_signal", evidence, tmp_path)


def test_independent_signal_rejects_contradictory_hashed_measurements(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    source = tmp_path / "signal_adapter.py"
    source.write_text("def independent_signal(frame):\n    return False\n", encoding="utf-8")
    source_events = tmp_path / "source_events.json"
    source_events.write_text(json.dumps({"events": [
        {"candidate_id": identity["candidate_id"], "candidate_version": identity["candidate_version"], "symbol": "BTC", "signal_time": f"2024-01-0{index}T00:00:00Z", "entry_time": f"2024-01-0{index}T01:00:00Z", "outcome_available_at": f"2024-01-0{index}T02:00:00Z", "net_return_bps": 10.0 / 3.0}
        for index in range(1, 4)
    ]}), encoding="utf-8")
    generated = tmp_path / "generated_events.json"
    generated.write_text(json.dumps({"events": [
        {"candidate_id": identity["candidate_id"], "candidate_version": identity["candidate_version"], "symbol": "BTC", "signal_time": f"2024-01-0{index}T00:00:00Z", "entry_time": f"2024-01-0{index}T01:00:00Z", "outcome_available_at": f"2024-01-0{index}T02:00:00Z", "net_return_bps": 10.0 / 3.0}
        for index in range(1, 4)
    ]}), encoding="utf-8")
    source_ref = {"path": source.name, "sha256": file_hash(source)}
    source_events_ref = {"path": source_events.name, "sha256": file_hash(source_events)}
    generated_ref = {"path": generated.name, "sha256": file_hash(generated)}
    implementation = tmp_path / "implementation.json"
    comparison = tmp_path / "comparison.json"
    implementation.write_text(json.dumps({
        **identity,
        "implementation": "independent.module",
        "source_read_guard": "PASS",
        "generated_event_count": 3,
        "implementation_source": source_ref,
    }), encoding="utf-8")
    comparison.write_text(json.dumps({
        **identity,
        "status": "PASS",
        "expected_count": 3,
        "actual_count": 2,
        "mismatch_count": 0,
        "expected_net_bps": 10.0,
        "actual_net_bps": 10.0,
        "source_artifact": source_events_ref,
        "generated_artifact": generated_ref,
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "independent_signal",
        "method": "separate_signal_implementation",
        "status": "PASS",
        "source_read_guard": "PASS",
        "parity_comparison": "PASS",
        "generated_event_count": 3,
        "implementation_artifact": {"path": implementation.name, "sha256": file_hash(implementation)},
        "comparison_artifact": {"path": comparison.name, "sha256": file_hash(comparison)},
    }

    with pytest.raises(ValueError, match="comparison counts disagree"):
        _validate_pass_evidence("independent_signal", evidence, tmp_path)

    comparison.write_text(json.dumps({
        **identity,
        "status": "PASS",
        "expected_count": 3,
        "actual_count": 3,
        "mismatch_count": 0,
        "expected_net_bps": 10.0,
        "actual_net_bps": 11.0,
        "source_artifact": source_events_ref,
        "generated_artifact": generated_ref,
    }), encoding="utf-8")
    evidence["comparison_artifact"]["sha256"] = file_hash(comparison)
    with pytest.raises(ValueError, match="actual net disagrees"):
        _validate_pass_evidence("independent_signal", evidence, tmp_path)


def test_research_run_rejects_absolute_artifact_outside_root(tmp_path):
    from analysis.strategy_factory.research_orchestrator import _research_run_directory, _validate_registered_scope, build_research_run

    blueprint = tmp_path / "blueprint.json"
    blueprint.write_text(json.dumps({key: "test" for key in BLUEPRINT_FIELDS}), encoding="utf-8")
    outside = tmp_path.parent / "outside_research_artifact.json"
    outside.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="outside project root"):
        build_research_run(
            root=tmp_path,
            candidate_id="CANDIDATE",
            candidate_version="v1",
            blueprint_path=outside,
            report_paths=[],
            data_snapshot_id="data",
            context_snapshot_id=None,
            execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2),
            parameters={},
        )
    with pytest.raises(ValueError, match="invalid research run id"):
        _research_run_directory(tmp_path, "../escape")
    with pytest.raises(ValueError, match="invalid research run id"):
        _research_run_directory(tmp_path, str(tmp_path / "absolute"))
    with pytest.raises(ValueError, match="narrow scope"):
        _validate_registered_scope(
            "full",
            {"start": "2026-01-01T00:00:00Z", "end": "2026-02-01T00:00:00Z"},
        )
    narrow = {
        "scope_id": "recent_270d",
        "start": "2026-01-01T00:00:00Z",
        "end": "2026-02-01T00:00:00Z",
    }
    with pytest.raises(ValueError, match="narrow scope"):
        _validate_registered_scope("recent_270d", narrow)
    with pytest.raises(ValueError, match="narrow scope"):
        _validate_registered_scope(narrow, narrow)


def test_native_report_identity_is_bound_to_research_run(protocol):
    from analysis.pipeline_contracts import canonical_hash
    from analysis.strategy_factory.research_orchestrator import build_native_report_validation, build_research_run

    root, path, _, _ = protocol
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    run, _ = build_research_run(
        root=root,
        candidate_id="CANDIDATE",
        candidate_version="v1",
        blueprint_path=root / "blueprint.json",
        report_paths=[path],
        ledger_paths=[root / "trades.json"],
        data_snapshot_id="data",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters={},
        protocol_report_path=path,
    )
    report = {
        "status": "COMPARABLE",
        "spec": {
            "candidate_id": "OTHER_CANDIDATE",
            "candidate_version": "v1",
            "execution_profile": {"profile_hash": canonical_hash(profile.to_dict())},
        },
        "lineage": {},
        "gates": {"safety_pass": {"status": "PASS"}},
    }

    snapshot = build_native_report_validation(run, report, execution_profile=profile)

    assert snapshot.gates["contract_report_identity"]["status"] == "FAIL"
    assert snapshot.shadow_observation_allowed is False


def test_research_run_freezes_nested_pass_evidence_references(protocol):
    from analysis.strategy_factory.research_orchestrator import build_research_run

    root, report_path, _, _ = protocol
    run, _ = build_research_run(
        root=root,
        candidate_id="CANDIDATE",
        candidate_version="v1",
        blueprint_path=root / "blueprint.json",
        report_paths=[report_path],
        ledger_paths=[root / "trades.json"],
        data_snapshot_id="data",
        context_snapshot_id=None,
        execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2),
        parameters={},
        protocol_report_path=report_path,
    )

    artifact_paths = {artifact.path for artifact in run.artifacts}
    assert "causality_full_mask.json" in artifact_paths
    assert "causality_outcomes.json" in artifact_paths
    # Report-level references are part of the immutable provenance graph too;
    # they are not guaranteed to be one of the three minimum run inputs.
    assert "report.md" in artifact_paths
    assert "input.json" in artifact_paths


def test_registered_caveat_only_observation_does_not_require_unresolved_evidence_files(protocol, tmp_path):
    from dataclasses import replace

    from analysis.pipeline_contracts import canonical_hash
    from analysis.strategy_factory.research_orchestrator import (
        build_research_run,
        build_shadow_bundle,
        build_validation_snapshot,
    )
    from tests.shadow_bundle_fixture import make_bundle

    root, path, _, _ = protocol
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    run, _ = build_research_run(
        root=root,
        candidate_id="CANDIDATE",
        candidate_version="v1",
        blueprint_path=root / "blueprint.json",
        report_paths=[path],
        ledger_paths=[root / "trades.json"],
        data_snapshot_id="data",
        context_snapshot_id=None,
        execution_profile=profile,
        parameters={},
        protocol_report_path=path,
    )
    _, template = make_bundle(tmp_path / "policy", "POLICY")
    parameters = template["strategy_parameters"]
    parameters["exit_policy"]["max_horizon_bars"] = 2
    parameters["exit_policy"]["time_stop_bars"] = 2
    run = replace(
        run,
        parameter_hash=canonical_hash(parameters),
        artifacts=tuple(
            artifact for artifact in run.artifacts
            if artifact.kind in {"trade_ledger", "governed_research_report", "research_registration"}
        ),
    )
    validation = build_validation_snapshot(
        run,
        {},
        {"safety_pass": {"status": "PASS"}},
        contract_ok=True,
        safety_ok=True,
    )

    bundle = build_shadow_bundle(
        run,
        validation,
        execution_profile=profile,
        symbols=["ETHUSDT"],
        sleeve="test",
        side="LONG",
        timeframe="1h",
        strategy_parameters=parameters,
    )

    assert bundle.status == "SHADOW_PAUSED"
    with pytest.raises(ValueError, match="symbols differ from the registered research scope"):
        build_shadow_bundle(
            run,
            validation,
            execution_profile=profile,
            symbols=["SOLUSDT"],
            sleeve="test",
            side="LONG",
            timeframe="1h",
            strategy_parameters=parameters,
        )


@pytest.mark.parametrize(
    ("name", "payload", "message"),
    [
        ("causality", {"real_prefix_decisions_checked": 0, "source_seed": {"path": "x"}}, "positive typed prefix"),
        ("walk_forward", {"folds": False, "windows": 1}, "non-empty typed refit folds"),
        ("monte_carlo", {"runs": 100, "seed": 0}, "persisted path results"),
        ("monte_carlo", {"runs": 1, "seed": 0, "paths": []}, "persisted path results"),
        ("monte_carlo", {"runs": 1, "seed": 0, "paths": ["arbitrary"]}, "persisted path results"),
        (
            "timing_controls",
            {"scenarios": "arbitrary", "required_scenarios": ["S0", "S1"], "control_comparison": {"status": "PASS"}},
            "typed scenario results",
        ),
        (
            "portfolio_risk",
            {"portfolio": "arbitrary", "overlap": {"checked": True}},
            "typed portfolio result",
        ),
        (
            "cost_stress",
            {"scenarios": {"S1": {"status": "PASS"}}, "required_scenarios": ["S1"]},
            "typed scenario trade counts",
        ),
        (
            "independent_signal",
            {"implementation": "module", "source_read_guard": "PASS", "parity_comparison": "PASS", "generated_event_count": 1},
            "hashed implementation_artifact",
        ),
    ],
)
def test_pass_evidence_cannot_be_reduced_to_truthy_placeholders(tmp_path, name, payload, message):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    evidence = {"check_id": name, "method": "test", "status": "PASS", **payload}
    if name in {"walk_forward", "monte_carlo", "timing_controls", "portfolio_risk"}:
        evidence.update(IDENTITY)
    with pytest.raises(ValueError, match=message):
        _validate_pass_evidence(name, evidence, tmp_path)


def test_cost_stress_pass_rejects_positive_remainder_with_incomplete_coverage(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    evidence = {
        "check_id": "cost_stress",
        "method": "frozen_cost_scenarios",
        "status": "PASS",
        "scenarios": {
            "S1": {
                "status": "PASS",
                "trade_count": 9,
                "net_bps": 100.0,
                "source_trade_count": 10,
                "total_rows": 10,
                "evaluated_trade_count": 9,
                "non_comparable_count": 1,
                "coverage_valid": False,
            }
        },
        "required_scenarios": ["S1"],
    }

    with pytest.raises(ValueError, match="complete source-trade coverage"):
        _validate_pass_evidence("cost_stress", evidence, tmp_path)


def test_walk_forward_pass_requires_selected_registered_trial_context(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    fold_result = tmp_path / "fold_result.json"
    fold_result.write_text(json.dumps({
        **identity, "status": "PASS", "fold_id": "fold-1", "train_rows": 100,
        "trades": 20, "test_rows": [{"timestamp": f"2024-05-{index + 2:02d}T00:00:00Z", "net_bps": 1.0} for index in range(20)],
    }), encoding="utf-8")
    refit_result = tmp_path / "refit.json"
    prediction_rows = [
        {"timestamp": f"2024-05-{index + 2:02d}T00:00:00Z", "prediction": 1.0}
        for index in range(20)
    ]
    prediction_hash = hashlib.sha256(
        "\n".join(
            f"{pd.Timestamp(row['timestamp']).isoformat()}|1"
            for row in prediction_rows
        ).encode()
    ).hexdigest()
    refit_result.write_text(json.dumps({
        **identity,
        "status": "PASS",
        "model_hash": "model-1",
        "train_rows": 100,
        "test_rows": 20,
        "train_features_hash": "a" * 64,
        "train_targets_hash": "b" * 64,
        "max_training_outcome": "2024-05-01T00:00:00Z",
        "prediction_count": 20,
        "prediction_hash": prediction_hash,
        "prediction_rows": prediction_rows,
    }), encoding="utf-8")
    fold_ref = {"path": fold_result.name, "sha256": file_hash(fold_result), "fold_index": 0}
    refit_ref = {"path": refit_result.name, "sha256": file_hash(refit_result), "refit_index": 0}
    evidence = {
        **identity,
        "check_id": "walk_forward",
        "method": "purged_rolling_refit",
        "status": "PASS",
        "folds": [{
            "symbol": "BTC",
            "fold_index": 0,
            "train_start": "2024-01-01T00:00:00Z",
            "train_end": "2024-05-01T00:00:00Z",
            "test_start": "2024-05-02T00:00:00Z",
            "test_end": "2024-06-01T00:00:00Z",
            "train_rows": 100,
            "trades": 20,
            "fold_id": "fold-1",
            "refit": {"status": "PASS", "model_hash": "model-1"},
        }],
        "fold_artifacts": [fold_ref],
        "refit_artifacts": [refit_ref],
        "windows": 1,
        "refit_folds": 1,
        "purge_bars": 20,
        "embargo_bars": 2,
        "label_horizon_bars": 10,
    }
    with pytest.raises(ValueError, match="CAPABILITY_REQUIRED: registered_raw_input_fold_execution_replay_v1"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path)

    fold_result.write_text(json.dumps({
        **identity, "status": "PASS", "fold_id": "fold-1", "train_rows": 100,
        "trades": 19, "test_rows": [{"timestamp": f"2024-05-{index + 2:02d}T00:00:00Z", "net_bps": 1.0} for index in range(19)],
    }), encoding="utf-8")
    evidence["fold_artifacts"][0]["sha256"] = file_hash(fold_result)
    with pytest.raises(ValueError, match="trade count"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path)
    fold_result.write_text(json.dumps({
        **identity, "status": "PASS", "fold_id": "fold-1", "train_rows": 100,
        "trades": 20, "test_rows": [{"timestamp": f"2024-05-{index + 2:02d}T00:00:00Z", "net_bps": 1.0} for index in range(20)],
    }), encoding="utf-8")
    evidence["fold_artifacts"][0]["sha256"] = file_hash(fold_result)
    evidence["folds"][0]["test_start"] = "2024-04-30T00:00:00Z"
    with pytest.raises(ValueError, match="non-chronological"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path)

    fold_result.write_text(json.dumps({
        **identity, "status": "PASS", "fold_id": "fold-1", "train_rows": 100,
        "trades": 20, "test_rows": [
            {"timestamp": f"2024-05-{index + 2:02d}T00:00:00Z", "net_bps": -1.0}
            for index in range(20)
        ],
    }), encoding="utf-8")
    evidence["fold_artifacts"][0]["sha256"] = file_hash(fold_result)
    evidence["folds"][0]["test_start"] = "2024-05-02T00:00:00Z"
    with pytest.raises(ValueError, match="OOS net return does not exceed"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path)

    fold_result.write_text(json.dumps({
        **identity, "status": "PASS", "fold_id": "fold-1", "train_rows": 100,
        "trades": 20, "test_rows": [
            {"timestamp": f"2024-05-{index + 2:02d}T00:00:00Z", "net_bps": 1.0}
            for index in range(20)
        ],
    }), encoding="utf-8")
    evidence["fold_artifacts"][0]["sha256"] = file_hash(fold_result)
    evidence["timeframe"] = "1h"
    context = {
        "plan": {
            "scope": {
                "symbols": ["BTC"], "timeframe": "1h",
                "start": "2024-01-01T00:00:00Z", "end": "2024-06-02T00:00:00Z",
            },
            "split": {
                "evaluation_start": "2024-05-02T00:00:00Z",
                "holdout_start": "2024-06-01T00:00:00Z",
                "purge_bars": 20, "embargo_bars": 2,
            },
            "execution": {
                "max_label_horizon_bars": 10,
                "walk_forward_min_net_bps": 19.0,
            },
        }
    }
    with pytest.raises(ValueError, match="end-to-end replay from registered raw inputs"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path, context=context)
    context["plan"]["execution"]["walk_forward_min_net_bps"] = 20.0
    with pytest.raises(ValueError, match="OOS net return does not exceed"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path, context=context)
    del context["plan"]["execution"]["walk_forward_min_net_bps"]
    with pytest.raises(ValueError, match="preregistered net-return threshold"):
        _validate_pass_evidence("walk_forward", evidence, tmp_path, context=context)


def test_monte_carlo_pass_requires_calendar_block_mark_to_market_paths(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_monte_carlo_derivation

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    evidence = {**identity, "check_id": "monte_carlo", "seed": 7, "block_length_bars": 24}
    with pytest.raises(ValueError, match="registered plan and ledger context"):
        _validate_monte_carlo_derivation(evidence, tmp_path, [], [], 2)


def test_monte_carlo_registered_plan_binds_window_cadence_and_horizon(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    ledger_rows = [{
        "trade_id": "t1",
        "symbol": "BTC",
        "side": "LONG",
        "signal_time": "2024-01-01T00:00:00Z",
        "entry_time": "2024-01-01T00:00:00Z",
        "exit_time": "2024-01-01T02:00:00Z",
        "entry_price": 100.0,
        "exit_price": 102.0,
        "quantity": 1.0,
        "entry_fee_usd": 0.0,
        "exit_fee_usd": 0.0,
        "funding_pnl_usd": 0.0,
    }]
    source_ledger = tmp_path / "mc_registered_ledger.json"
    source_ledger.write_text(json.dumps({**identity, "trades": ledger_rows}), encoding="utf-8")
    source_ledger_ref = {"path": source_ledger.name, "sha256": file_hash(source_ledger)}
    source_market = tmp_path / "mc_registered_market.json"
    source_market.write_text(json.dumps({
        "rows": [
            {"timestamp": "2024-01-01T00:00:00Z", "symbol": "BTC", "close": 100.0},
            {"timestamp": "2024-01-01T01:00:00Z", "symbol": "BTC", "close": 101.0},
            {"timestamp": "2024-01-01T02:00:00Z", "symbol": "BTC", "close": 102.0},
        ],
    }), encoding="utf-8")
    source_market_ref = {"path": source_market.name, "sha256": file_hash(source_market), "role": "context"}
    source_funding = tmp_path / "mc_registered_funding.json"
    source_funding.write_text(json.dumps({"events": []}), encoding="utf-8")
    source_funding_ref = {"path": source_funding.name, "sha256": file_hash(source_funding), "role": "context"}
    source_mtm = tmp_path / "mc_registered_mtm.json"
    source_mtm.write_text(json.dumps({
        **identity,
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "source_ledger_artifact": source_ledger_ref,
        "mark_to_market_source_artifact": source_market_ref,
        "funding_events_artifact": source_funding_ref,
        "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z"},
        "portfolio": {"initial_equity": 10000.0, "realized_pnl_usd": 2.0},
        "realized_pnl_usd": 2.0,
        "points": [
            {"timestamp": "2024-01-01T00:00:00Z", "source_timestamp": "2024-01-01T00:00:00Z", "mark_price": 100.0, "equity": 10000.0, "open_positions": 1, "position_marks": [{"trade_id": "t1", "symbol": "BTC", "quantity": 1.0, "mark_price": 100.0}]},
            {"timestamp": "2024-01-01T01:00:00Z", "source_timestamp": "2024-01-01T01:00:00Z", "mark_price": 101.0, "equity": 10001.0, "open_positions": 1, "position_marks": [{"trade_id": "t1", "symbol": "BTC", "quantity": 1.0, "mark_price": 101.0}]},
            {"timestamp": "2024-01-01T02:00:00Z", "source_timestamp": "2024-01-01T02:00:00Z", "mark_price": 102.0, "equity": 10002.0, "open_positions": 0, "position_marks": []},
        ],
    }), encoding="utf-8")
    source_mtm_ref = {"path": source_mtm.name, "sha256": file_hash(source_mtm)}
    source_returns = tmp_path / "mc_source_returns.json"
    source_returns.write_text(json.dumps({
        **identity,
        "artifact_kind": "mark_to_market_returns",
        "source_mtm_artifact": source_mtm_ref,
        "rows": [
            {"timestamp": "2024-01-01T00:00:00Z", "mtm_return_bps": 1.0},
            {"timestamp": "2024-01-01T01:00:00Z", "mtm_return_bps": 1.0},
        ],
    }), encoding="utf-8")
    source_returns_ref = {"path": source_returns.name, "sha256": file_hash(source_returns)}
    path = [
        {"timestamp": "2024-01-01T00:00:00Z", "equity": 0.0},
        {"timestamp": "2024-01-01T01:00:00Z", "equity": 1.0},
    ]
    paths = tmp_path / "mc_paths.json"
    paths.write_text(json.dumps({
        **identity,
        "runs": 1,
        "seed": 7,
        "resampling_unit": "calendar_block",
        "block_length_bars": 1,
        "paths": [path],
        "derivation": {
            "source_returns_artifact": source_returns_ref,
            "source_ledger_artifact": source_ledger_ref,
            "source_mtm_artifact": source_mtm_ref,
            "source_row_count": 2,
            "source_bar_seconds": 3600,
            "source_initial_equity": 10000.0,
            "source_return_unit": "initial_equity_bps",
            "sampling_algorithm": "python_random_calendar_block_v1",
            "seed": 7,
            "block_length_bars": 1,
            "source_scope": {"window_id": "full_scope", "start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z"},
            "sampled_source_indices": [[1]],
        },
    }), encoding="utf-8")
    grid = tmp_path / "mc_grid.json"
    grid.write_text(json.dumps({**identity, "status": "PASS", "points": path}), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "monte_carlo",
        "method": CHECKS["monte_carlo"],
        "status": "PASS",
        "runs": 1,
        "seed": 7,
        "resampling_unit": "calendar_block",
        "block_length_bars": 1,
        "paths_artifact": {"path": paths.name, "sha256": file_hash(paths)},
        "mark_to_market_grid_artifact": {"path": grid.name, "sha256": file_hash(grid)},
        "p05_final_bps": 1.0,
        "max_drawdown_p95": 0.0,
    }
    context = {
        "plan": {
            "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z", "timeframe": "1h", "symbols": ["BTC"]},
            "inputs": [source_market_ref, source_funding_ref],
            "split": {"evaluation_start": "2024-01-01T00:00:00Z", "holdout_start": "2024-01-01T01:00:00Z"},
            "execution": {"monte_carlo_runs": 1, "monte_carlo_block_length_bars": 1, "monte_carlo_path_length_bars": 1, "portfolio_initial_equity_usd": 10000.0, "monte_carlo_max_drawdown_p95_bps": 10.0},
            "seed": 7,
        },
        "registered_ledger_ref": source_ledger_ref,
    }
    _validate_pass_evidence("monte_carlo", evidence, tmp_path, context=context)

    altered_capital_context = json.loads(json.dumps(context))
    altered_capital_context["plan"]["execution"]["portfolio_initial_equity_usd"] = 20000.0
    with pytest.raises(ValueError, match="initial equity disagrees with the registered plan"):
        _validate_pass_evidence("monte_carlo", evidence, tmp_path, context=altered_capital_context)

    tampered = json.loads(paths.read_text(encoding="utf-8"))
    tampered["paths"][0] = [
        {"timestamp": "2024-01-01T00:00:00Z", "equity": 100.0},
        {"timestamp": "2024-01-01T01:00:00Z", "equity": 99.0},
    ]
    paths.write_text(json.dumps(tampered), encoding="utf-8")
    evidence["paths_artifact"]["sha256"] = file_hash(paths)
    with pytest.raises(ValueError, match="zero cumulative basis points"):
        _validate_pass_evidence("monte_carlo", evidence, tmp_path, context=context)

    tampered = json.loads(paths.read_text(encoding="utf-8"))
    tampered["paths"][0] = path
    tampered["derivation"]["source_scope"]["window_id"] = "evaluation"
    tampered["derivation"]["source_scope"]["start"] = "2024-01-01T00:00:00Z"
    tampered["derivation"]["source_scope"]["end"] = "2024-01-01T02:00:00Z"
    paths.write_text(json.dumps(tampered), encoding="utf-8")
    evidence["paths_artifact"]["sha256"] = file_hash(paths)
    with pytest.raises(ValueError, match="registered plan window"):
        _validate_pass_evidence("monte_carlo", evidence, tmp_path, context=context)


def test_stress_positive_recomputes_stressed_net_instead_of_copying_ordinary_net(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    model = {
        "formula": "registered_gross_plus_funding_minus_registered_fee_slippage_minus_additional_cost_v1",
        "additional_cost_bps": 2.0,
    }
    measurement = tmp_path / "stress_measurement.json"
    measurement.write_text(json.dumps({
        **identity,
        "stress_model": model,
        "rows": [{
            "trade_id": "t1",
            "timestamp": "2024-01-01T00:00:00Z",
            "gross_return_bps": 10.0,
            "fee_bps": 1.0,
            "slippage_bps": 1.0,
            "funding_pnl_bps": 0.0,
            "net_bps": 6.0,
        }],
        "net_bps": 6.0,
    }), encoding="utf-8")
    source = _write_identity_artifact(tmp_path, "stress_source.json", {"artifact_kind": "trade_ledger"})
    evidence = {
        **identity,
        "check_id": "stress_positive",
        "method": CHECKS["stress_positive"],
        "status": "PASS",
        "trade_count": 1,
        "net_bps": 6.0,
        "stress_model": model,
        "window": {"window_id": "full_scope", "start": "2024-01-01T00:00:00Z", "end": "2024-01-02T00:00:00Z"},
        "performance_artifact": {"path": measurement.name, "sha256": file_hash(measurement)},
        "source_artifact": source,
    }
    _validate_pass_evidence("stress_positive", evidence, tmp_path)

    measurement.write_text(measurement.read_text(encoding="utf-8").replace('"net_bps": 6.0', '"net_bps": 8.0'), encoding="utf-8")
    evidence["performance_artifact"]["sha256"] = file_hash(measurement)
    evidence["net_bps"] = 8.0
    with pytest.raises(ValueError, match="stressed net"):
        _validate_pass_evidence("stress_positive", evidence, tmp_path)

    registered = tmp_path / "stress_registered_ledger.json"
    registered.write_text(json.dumps({
        **identity,
        "trades": [{
            "trade_id": "t1",
            "signal_time": "2024-01-01T00:00:00Z",
            "gross_return_bps": 10.0,
            "fee_bps": 1.0,
            "slippage_bps": 1.0,
            "funding_pnl_bps": 0.0,
            "net_bps": 8.0,
        }],
    }), encoding="utf-8")
    registered_ref = {"path": registered.name, "sha256": file_hash(registered)}
    measurement.write_text(json.dumps({
        **identity,
        "source_artifact": registered_ref,
        "stress_model": model,
        "rows": [{
            "trade_id": "t1",
            "timestamp": "2024-01-01T00:00:00Z",
            "gross_return_bps": 10.0,
            "fee_bps": 1.0,
            "slippage_bps": 1.0,
            "funding_pnl_bps": 0.0,
            "net_bps": 6.0,
        }],
        "net_bps": 6.0,
    }), encoding="utf-8")
    evidence["performance_artifact"]["sha256"] = file_hash(measurement)
    evidence["source_artifact"] = registered_ref
    evidence["net_bps"] = 6.0
    evidence["window"] = {"window_id": "evaluation", "start": "2024-01-01T00:00:00Z", "end": "2024-01-02T00:00:00Z"}
    context = {
        "plan": {
            "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-02T00:00:00Z"},
            "split": {"evaluation_start": "2024-01-01T00:00:00Z", "holdout_start": "2024-01-01T00:00:00Z"},
            "execution": {"stress_additional_cost_bps": 2.0},
        },
        "registered_ledger_ref": registered_ref,
    }
    _validate_pass_evidence("stress_positive", evidence, tmp_path, context=context)

    measurement_payload = json.loads(measurement.read_text(encoding="utf-8"))
    measurement_payload["stress_model"]["additional_cost_bps"] = 3.0
    measurement.write_text(json.dumps(measurement_payload), encoding="utf-8")
    evidence["stress_model"]["additional_cost_bps"] = 3.0
    evidence["performance_artifact"]["sha256"] = file_hash(measurement)
    with pytest.raises(ValueError, match="stress cost disagrees"):
        _validate_pass_evidence("stress_positive", evidence, tmp_path, context=context)


def test_performance_rows_reject_conflicting_net_aliases(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    artifact = _write_identity_artifact(
        tmp_path,
        "conflicting_net_aliases.json",
        {"rows": [{"net_bps": 10.0, "net_return_bps": -20.0}]},
    )
    source = _write_identity_artifact(tmp_path, "conflicting_net_source.json", {"artifact_kind": "trade_ledger"})
    evidence = {
        **IDENTITY,
        "check_id": "full_pf",
        "method": CHECKS["full_pf"],
        "status": "PASS",
        "profit_factor": 2.0,
        "threshold": 1.2,
        "performance_artifact": artifact,
        "source_artifact": source,
    }
    with pytest.raises(ValueError, match="conflicting persisted net-bps aliases"):
        _validate_pass_evidence("full_pf", evidence, tmp_path)


def test_timing_and_portfolio_passes_require_common_comparable_lifecycle(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    mask_hash = "a" * 64
    scenario_artifacts = {}
    for name, latency, net, role in (("base", 0, 2.0, "base"), ("delayed", 1, 1.0, "shifted"), ("random", 0, 0.5, "random")):
        row_ids = [f"trade-{index}" for index in range(10)]
        trade_ids_sha256 = hashlib.sha256("\n".join(row_ids).encode()).hexdigest()
        source_ids = list(row_ids)
        base_execution_times = [f"2024-01-{index + 1:02d}T01:00:00+00:00" for index in range(10)]
        target_execution_times = [f"2024-01-{index + 1:02d}T{2 if role == 'shifted' else 1:02d}:00:00+00:00" for index in range(10)]
        permutation = [8, 3, 1, 4, 7, 0, 9, 6, 2, 5]
        if role == "random":
            target_execution_times = [base_execution_times[index] for index in permutation]
        derivation = tmp_path / f"{name}_derivation.json"
        derivation.write_text(json.dumps({
            **identity, "status": "PASS", "scenario_id": name, "control_kind": role,
            "source_scenario_id": "base", "source_trade_ids": source_ids,
            "target_trade_ids": row_ids, "target_trade_ids_sha256": trade_ids_sha256,
            "latency_bars": latency, "random_seed": 7 if role == "random" else None,
            "randomization_method": "python_random_permutation_v1" if role == "random" else None,
            "transform_kind": "identity" if role == "base" else "exact_entry_time_shift" if role == "shifted" else "seeded_random_permutation",
            "bar_seconds": 3600,
            "source_execution_times": base_execution_times,
            "target_execution_times": target_execution_times,
            "randomized_source_execution_times": target_execution_times if role == "random" else None,
            "random_permutation": permutation if role == "random" else None,
            "randomized_source_trade_ids": [row_ids[index] for index in permutation] if role == "random" else None,
        }), encoding="utf-8")
        rows = []
        for index, trade_id in enumerate(row_ids):
            row = {
                "trade_id": trade_id,
                "signal_time": f"2024-01-{index + 1:02d}T00:00:00Z",
                "entry_time": target_execution_times[index],
                "actual_exit_time": "2024-02-01T00:00:00+00:00",
                "outcome_available_at": "2024-02-01T00:00:00+00:00",
                "net_bps": net / 10.0,
            }
            if role == "random":
                row["randomized_source_trade_id"] = row_ids[permutation[index]]
            rows.append(row)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({
            **identity, "status": "PASS", "scenario_id": name, "latency_bars": latency, "control_kind": role,
            "non_comparable_count": 0, "signal_mask_sha256": mask_hash, "trade_ids_sha256": trade_ids_sha256,
            "derivation_artifact": {"path": derivation.name, "sha256": file_hash(derivation)},
            "rows": rows,
        }), encoding="utf-8")
        scenario_artifacts[name] = {"path": path.name, "sha256": file_hash(path)}
    comparison_path = tmp_path / "timing_comparison.json"
    comparison_path.write_text(json.dumps({
        **identity, "status": "PASS", "required_scenarios": ["base", "delayed", "random"],
        "base_scenario_id": "base", "comparison_basis": "persisted_scenario_rows",
        "comparisons": [
            {"scenario_id": "base", "trade_count": 10, "net_bps": 2.0, "base_net_bps": 2.0, "delta_vs_base_bps": 0.0, "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest()},
            {"scenario_id": "delayed", "trade_count": 10, "net_bps": 1.0, "base_net_bps": 2.0, "delta_vs_base_bps": -1.0, "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest()},
            {"scenario_id": "random", "trade_count": 10, "net_bps": 0.5, "base_net_bps": 2.0, "delta_vs_base_bps": -1.5, "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest()},
        ],
    }), encoding="utf-8")
    timing = {
        **identity,
        "check_id": "timing_controls",
        "method": "same_scope_shifted_random_latency",
        "status": "PASS",
        "required_scenarios": ["base", "delayed", "random"],
        "bar_seconds": 3600,
        "random_seed": 7,
        "scenarios": {
            "base": {"control_kind": "base", "latency_bars": 0, "trade_count": 10, "net_bps": 2.0, "non_comparable_count": 0, "signal_mask_sha256": mask_hash, "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest()},
            "delayed": {"control_kind": "shifted", "latency_bars": 1, "trade_count": 10, "net_bps": 1.0, "non_comparable_count": 0, "signal_mask_sha256": mask_hash, "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest()},
            "random": {"control_kind": "random", "latency_bars": 0, "trade_count": 10, "net_bps": 0.5, "non_comparable_count": 0, "signal_mask_sha256": mask_hash, "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest()},
        },
        "control_comparison_artifact": {"path": comparison_path.name, "sha256": file_hash(comparison_path)},
        "scenario_artifacts": scenario_artifacts,
    }
    with pytest.raises(ValueError, match="end-to-end raw-price replay"):
        _validate_pass_evidence("timing_controls", timing, tmp_path)
    timing_ledger = tmp_path / "timing_registered_ledger.json"
    timing_ledger.write_text(json.dumps({
        **identity,
        "trades": [
            {"trade_id": f"trade-{index}", "signal_time": f"2024-01-{index + 1:02d}T00:00:00Z", "entry_time": base_execution_times[index], "actual_exit_time": "2024-02-01T00:00:00+00:00", "outcome_available_at": "2024-02-01T00:00:00+00:00", "net_bps": 0.2}
            for index in range(10)
        ],
    }), encoding="utf-8")
    timing_ledger_ref = {"path": timing_ledger.name, "sha256": file_hash(timing_ledger)}
    timing["timing_scope"] = {
        "window_id": "full_scope",
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-02-02T00:00:00Z",
    }
    timing_context = {
        "plan": {
            "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-02-02T00:00:00Z", "timeframe": "1h"},
            "split": {"evaluation_start": "2024-01-01T00:00:00Z", "holdout_start": "2024-01-01T00:00:00Z"},
            "execution": {"entry_latency_bars": 0},
            "seed": 7,
        },
        "registered_ledger_ref": timing_ledger_ref,
    }
    with pytest.raises(ValueError, match="end-to-end raw-price replay"):
        _validate_pass_evidence("timing_controls", timing, tmp_path, context=timing_context)
    base_path = tmp_path / "base.json"
    base_payload = json.loads(base_path.read_text(encoding="utf-8"))
    base_payload["rows"][0]["outcome_available_at"] = "2024-02-03T00:00:00Z"
    base_path.write_text(json.dumps(base_payload), encoding="utf-8")
    timing["scenario_artifacts"]["base"]["sha256"] = file_hash(base_path)
    with pytest.raises(ValueError, match="scenario outcome availability is outside"):
        _validate_pass_evidence("timing_controls", timing, tmp_path, context=timing_context)
    base_payload["rows"][0]["outcome_available_at"] = "2024-02-01T00:00:00+00:00"
    base_path.write_text(json.dumps(base_payload), encoding="utf-8")
    timing["scenario_artifacts"]["base"]["sha256"] = file_hash(base_path)

    late_ledger = json.loads(timing_ledger.read_text(encoding="utf-8"))
    late_ledger["trades"][0]["outcome_available_at"] = "2024-02-03T00:00:00Z"
    timing_ledger.write_text(json.dumps(late_ledger), encoding="utf-8")
    timing_context["registered_ledger_ref"]["sha256"] = file_hash(timing_ledger)
    with pytest.raises(ValueError, match="registered execution/outcome is outside"):
        _validate_pass_evidence("timing_controls", timing, tmp_path, context=timing_context)
    late_ledger["trades"][0]["outcome_available_at"] = "2024-02-01T00:00:00+00:00"
    timing_ledger.write_text(json.dumps(late_ledger), encoding="utf-8")
    timing_context["registered_ledger_ref"]["sha256"] = file_hash(timing_ledger)
    timing["timing_scope"]["end"] = "2024-01-10T00:00:00Z"
    with pytest.raises(ValueError, match="outside the registered plan window"):
        _validate_pass_evidence("timing_controls", timing, tmp_path, context=timing_context)
    timing["timing_scope"]["end"] = "2024-02-02T00:00:00Z"
    delayed_path = tmp_path / "delayed.json"
    delayed_path.write_text(json.dumps({
        **identity, "status": "PASS", "scenario_id": "delayed", "latency_bars": 1, "control_kind": "shifted",
        "non_comparable_count": 0, "signal_mask_sha256": mask_hash,
        "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest(),
        "derivation_artifact": {"path": "delayed_derivation.json", "sha256": file_hash(tmp_path / "delayed_derivation.json")},
        "rows": [{"trade_id": f"trade-{index}", "signal_time": f"2024-01-{index + 1:02d}T00:00:00Z", "entry_time": f"2024-01-{index + 1:02d}T02:00:00+00:00", "actual_exit_time": "2024-02-01T00:00:00+00:00", "outcome_available_at": "2024-02-01T00:00:00+00:00", "net_bps": 0.2} for index in range(10)],
    }), encoding="utf-8")
    timing["scenario_artifacts"]["delayed"]["sha256"] = file_hash(delayed_path)
    with pytest.raises(ValueError, match="net bps"):
        _validate_pass_evidence("timing_controls", timing, tmp_path)
    delayed_path.write_text(json.dumps({
        **identity, "status": "PASS", "scenario_id": "delayed", "latency_bars": 1, "control_kind": "shifted",
        "non_comparable_count": 0, "signal_mask_sha256": mask_hash,
        "trade_ids_sha256": hashlib.sha256("\n".join(f"trade-{index}" for index in range(10)).encode()).hexdigest(),
        "derivation_artifact": {"path": "delayed_derivation.json", "sha256": file_hash(tmp_path / "delayed_derivation.json")},
        "rows": [{"trade_id": f"trade-{index}", "signal_time": f"2024-01-{index + 1:02d}T00:00:00Z", "entry_time": f"2024-01-{index + 1:02d}T02:00:00+00:00", "actual_exit_time": "2024-02-01T00:00:00+00:00", "outcome_available_at": "2024-02-01T00:00:00+00:00", "net_bps": 0.1} for index in range(10)],
    }), encoding="utf-8")
    timing["scenario_artifacts"]["delayed"]["sha256"] = file_hash(delayed_path)
    timing["scenarios"]["delayed"]["signal_mask_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="signal-mask identity"):
        _validate_pass_evidence("timing_controls", timing, tmp_path)

    timeline = [
        {"timestamp": "2024-01-01T00:00:00Z", "equity": 100.0, "exposure_pct": 0.0, "open_positions": 0},
        {"timestamp": "2024-01-01T01:00:00Z", "equity": 101.0, "exposure_pct": 10.0, "open_positions": 1},
    ]
    portfolio_ledger_path = tmp_path / "portfolio_registered_ledger.json"
    portfolio_ledger_path.write_text(json.dumps({
        **identity,
        "trades": [{"trade_id": "portfolio-trade-1", "signal_time": "2024-01-01T00:00:00Z", "net_bps": 1.0}],
    }), encoding="utf-8")
    portfolio_ledger_ref = {"path": portfolio_ledger_path.name, "sha256": file_hash(portfolio_ledger_path)}
    portfolio_artifact_path = tmp_path / "portfolio.json"
    portfolio_artifact_path.write_text(json.dumps({
        **identity,
        "source_ledger_artifact": portfolio_ledger_ref,
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"},
        "initial_equity": 100.0,
        "timeline": timeline,
        "coverage": {"grid_rows": 2, "positions_marked": 2, "expected_positions": 2},
    }), encoding="utf-8")
    portfolio = {
        **identity,
        "check_id": "portfolio_risk",
        "method": "synchronous_mark_to_market_overlap",
        "status": "PASS",
        "portfolio": {"initial_equity": 100.0, "max_drawdown_bps": 0.0},
        "overlap": {"timeline": timeline, "coverage": {"grid_rows": 2, "positions_marked": 2, "expected_positions": 2}},
        "overlap_artifact": {"path": portfolio_artifact_path.name, "sha256": file_hash(portfolio_artifact_path)},
    }
    with pytest.raises(ValueError, match="end-to-end sized-fill risk replay"):
        _validate_pass_evidence("portfolio_risk", portfolio, tmp_path)
    portfolio_context = {
        "plan": {
            "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z", "timeframe": "1h"},
            "execution": {"portfolio_initial_equity_usd": 100.0},
        },
        "registered_ledger_ref": portfolio_ledger_ref,
    }
    with pytest.raises(ValueError, match="identity-bound market mark source"):
        _validate_pass_evidence("portfolio_risk", portfolio, tmp_path, context=portfolio_context)

    portfolio_ledger_path.write_text(json.dumps({
        **identity,
        "trades": [{"trade_id": "portfolio-trade-1", "signal_time": "2023-01-01T00:00:00Z", "net_bps": 1.0}],
    }), encoding="utf-8")
    stale_ledger_ref = {"path": portfolio_ledger_path.name, "sha256": file_hash(portfolio_ledger_path)}
    portfolio_ledger_ref.update(stale_ledger_ref)
    portfolio_artifact_path.write_text(json.dumps({
        **identity,
        "source_ledger_artifact": stale_ledger_ref,
        "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"},
        "timeline": timeline,
        "coverage": {"grid_rows": 2, "positions_marked": 2, "expected_positions": 2},
    }), encoding="utf-8")
    portfolio["overlap_artifact"]["sha256"] = file_hash(portfolio_artifact_path)
    with pytest.raises(ValueError, match="outside the registered plan scope"):
        _validate_pass_evidence("portfolio_risk", portfolio, tmp_path, context=portfolio_context)


def test_portfolio_risk_rejects_zero_marked_against_positive_expected_coverage(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    timeline = [
        {"timestamp": "2024-01-01T00:00:00Z", "equity": 100.0, "exposure_pct": 5.0, "open_positions": 1},
        {"timestamp": "2024-01-01T01:00:00Z", "equity": 100.0, "exposure_pct": 5.0, "open_positions": 1},
    ]
    artifact_path = tmp_path / "portfolio.json"
    artifact_path.write_text(json.dumps({
        **identity,
        "timeline": timeline,
        "coverage": {"grid_rows": 2, "positions_marked": 0, "expected_positions": 2},
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "portfolio_risk",
        "method": CHECKS["portfolio_risk"],
        "status": "PASS",
        "portfolio": {"max_drawdown_bps": 0.0},
        "overlap": {
            "timeline": timeline,
            "coverage": {"grid_rows": 2, "positions_marked": 0, "expected_positions": 2},
        },
        "overlap_artifact": {"path": artifact_path.name, "sha256": file_hash(artifact_path)},
    }
    with pytest.raises(ValueError, match="incomplete position coverage"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path)


def test_portfolio_risk_rejects_fabricated_zero_drawdown(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    timeline = [
        {"timestamp": "2024-01-01T00:00:00Z", "equity": 100.0, "exposure_pct": 10.0, "open_positions": 1},
        {"timestamp": "2024-01-01T01:00:00Z", "equity": 90.0, "exposure_pct": 10.0, "open_positions": 1},
        {"timestamp": "2024-01-01T02:00:00Z", "equity": 95.0, "exposure_pct": 10.0, "open_positions": 1},
    ]
    artifact_path = tmp_path / "portfolio.json"
    artifact_path.write_text(json.dumps({
        **identity,
        "timeline": timeline,
        "coverage": {"grid_rows": 3, "positions_marked": 3, "expected_positions": 3},
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "portfolio_risk",
        "method": CHECKS["portfolio_risk"],
        "status": "PASS",
        "portfolio": {"max_drawdown_bps": 0.0},
        "overlap": {
            "timeline": timeline,
            "coverage": {"grid_rows": 3, "positions_marked": 3, "expected_positions": 3},
        },
        "overlap_artifact": {"path": artifact_path.name, "sha256": file_hash(artifact_path)},
    }
    with pytest.raises(ValueError, match="max drawdown"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path)


def test_portfolio_risk_rejects_flat_equity_against_losing_sized_ledger(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    ledger_path = tmp_path / "portfolio_loss_ledger.json"
    ledger_path.write_text(json.dumps({
        **identity,
        "trades": [{
            "trade_id": "loss-1",
            "symbol": "BTC",
            "side": "LONG",
            "signal_time": "2024-01-01T00:00:00Z",
            "entry_time": "2024-01-01T00:00:00Z",
            "exit_time": "2024-01-01T01:00:00Z",
            "entry_price": 100.0,
            "exit_price": 95.0,
            "quantity": 1.0,
            "entry_fee_usd": 0.0,
            "exit_fee_usd": 0.0,
            "funding_pnl_usd": 0.0,
        }],
    }), encoding="utf-8")
    ledger_ref = {"path": ledger_path.name, "sha256": file_hash(ledger_path)}
    market_path = tmp_path / "portfolio_loss_market.json"
    market_path.write_text(json.dumps({
        "rows": [
            {"timestamp": "2024-01-01T00:00:00Z", "symbol": "BTC", "close": 100.0},
            {"timestamp": "2024-01-01T01:00:00Z", "symbol": "BTC", "close": 95.0},
            {"timestamp": "2024-01-01T02:00:00Z", "symbol": "BTC", "close": 95.0},
        ],
    }), encoding="utf-8")
    market_ref = {"path": market_path.name, "sha256": file_hash(market_path), "role": "context"}
    funding_path = tmp_path / "portfolio_loss_funding.json"
    funding_path.write_text(json.dumps({"events": []}), encoding="utf-8")
    funding_ref = {"path": funding_path.name, "sha256": file_hash(funding_path), "role": "context"}
    timeline = [
        {"timestamp": "2024-01-01T00:00:00Z", "source_timestamp": "2024-01-01T00:00:00Z", "mark_price": 100.0, "equity": 100.0, "open_positions": 1, "exposure_pct": 5.0, "position_marks": [{"trade_id": "loss-1", "quantity": 1.0, "mark_price": 100.0}]},
        {"timestamp": "2024-01-01T01:00:00Z", "source_timestamp": "2024-01-01T01:00:00Z", "mark_price": 95.0, "equity": 100.0, "open_positions": 0, "exposure_pct": 0.0, "position_marks": []},
        {"timestamp": "2024-01-01T02:00:00Z", "source_timestamp": "2024-01-01T02:00:00Z", "mark_price": 95.0, "equity": 100.0, "open_positions": 0, "exposure_pct": 0.0, "position_marks": []},
    ]
    artifact_path = tmp_path / "portfolio_loss.json"
    artifact_path.write_text(json.dumps({
        **identity,
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "source_ledger_artifact": ledger_ref,
        "mark_to_market_source_artifact": market_ref,
        "funding_events_artifact": funding_ref,
        "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z"},
        "initial_equity": 100.0,
        "realized_pnl_usd": -5.0,
        "timeline": timeline,
        "coverage": {"grid_rows": 3, "positions_marked": 3, "expected_positions": 3},
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "portfolio_risk",
        "method": CHECKS["portfolio_risk"],
        "status": "PASS",
        "portfolio": {"initial_equity": 100.0, "realized_pnl_usd": -5.0, "max_drawdown_bps": 500.0},
        "overlap": {"timeline": timeline, "coverage": {"grid_rows": 3, "positions_marked": 3, "expected_positions": 3}},
        "overlap_artifact": {"path": artifact_path.name, "sha256": file_hash(artifact_path)},
    }
    context = {
        "plan": {"scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z", "timeframe": "1h"}, "execution": {"portfolio_initial_equity_usd": 100.0}, "inputs": [market_ref, funding_ref]},
        "registered_ledger_ref": ledger_ref,
    }

    altered_capital_context = json.loads(json.dumps(context))
    altered_capital_context["plan"]["execution"]["portfolio_initial_equity_usd"] = 200.0
    with pytest.raises(ValueError, match="initial equity disagrees with the registered plan"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path, context=altered_capital_context)

    with pytest.raises(ValueError, match="equity disagrees"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path, context=context)


def test_portfolio_risk_reconciles_zero_net_timestamped_funding_path(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    ledger_path = tmp_path / "funding_ledger.json"
    ledger_path.write_text(json.dumps({**identity, "trades": [{
        "trade_id": "funded-position", "symbol": "BTC", "side": "LONG",
        "signal_time": "2024-01-01T00:00:00Z", "entry_time": "2024-01-01T00:00:00Z",
        "exit_time": "2024-01-01T02:00:00Z", "entry_price": 100.0,
        "exit_price": 100.0, "quantity": 1.0, "entry_fee_usd": 0.0,
        "exit_fee_usd": 0.0, "funding_pnl_usd": 0.0,
    }]}), encoding="utf-8")
    ledger_ref = {"path": ledger_path.name, "sha256": file_hash(ledger_path)}
    market_path = tmp_path / "funding_market.json"
    market_path.write_text(json.dumps({"rows": [
        {"timestamp": stamp, "symbol": "BTC", "close": 100.0}
        for stamp in (
            "2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z", "2024-01-01T02:00:00Z",
        )
    ]}), encoding="utf-8")
    market_ref = {"path": market_path.name, "sha256": file_hash(market_path), "role": "context"}
    funding_path = tmp_path / "funding_events.json"
    funding_path.write_text(json.dumps({"events": [
        {"trade_id": "funded-position", "time": "2024-01-01T01:00:00Z", "cash_delta_usd": -10.0},
        {"trade_id": "funded-position", "time": "2024-01-01T02:00:00Z", "cash_delta_usd": 10.0},
    ]}), encoding="utf-8")
    funding_ref = {"path": funding_path.name, "sha256": file_hash(funding_path), "role": "context"}
    timeline = [
        {"timestamp": "2024-01-01T00:00:00Z", "source_timestamp": "2024-01-01T00:00:00Z", "mark_price": 100.0, "equity": 100.0, "open_positions": 1, "exposure_pct": 0.0, "position_marks": [{"trade_id": "funded-position", "symbol": "BTC", "quantity": 1.0, "mark_price": 100.0}]},
        # A debit followed by an equal credit nets to zero, but this interim
        # wallet drawdown must remain visible in the bar-level MTM path.
        {"timestamp": "2024-01-01T01:00:00Z", "source_timestamp": "2024-01-01T01:00:00Z", "mark_price": 100.0, "equity": 100.0, "open_positions": 1, "exposure_pct": 0.0, "position_marks": [{"trade_id": "funded-position", "symbol": "BTC", "quantity": 1.0, "mark_price": 100.0}]},
        {"timestamp": "2024-01-01T02:00:00Z", "source_timestamp": "2024-01-01T02:00:00Z", "mark_price": 100.0, "equity": 100.0, "open_positions": 0, "exposure_pct": 0.0, "position_marks": []},
    ]
    artifact_path = tmp_path / "funding_mtm.json"
    artifact_path.write_text(json.dumps({
        **identity, "artifact_kind": "mark_to_market_timeline", "valuation_basis": "bar_level_mark_to_market",
        "source_ledger_artifact": ledger_ref, "mark_to_market_source_artifact": market_ref,
        "funding_events_artifact": funding_ref,
        "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z"},
        "initial_equity": 100.0, "realized_pnl_usd": 0.0, "timeline": timeline,
        "coverage": {"grid_rows": 3, "positions_marked": 2, "expected_positions": 2},
    }), encoding="utf-8")
    evidence = {
        **identity, "check_id": "portfolio_risk", "method": CHECKS["portfolio_risk"], "status": "PASS",
        "portfolio": {"initial_equity": 100.0, "realized_pnl_usd": 0.0, "max_drawdown_bps": 0.0},
        "overlap": {"timeline": timeline, "coverage": {"grid_rows": 3, "positions_marked": 2, "expected_positions": 2}},
        "overlap_artifact": {"path": artifact_path.name, "sha256": file_hash(artifact_path)},
    }
    context = {
        "plan": {
            "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z", "timeframe": "1h", "symbols": ["BTC"]},
            "execution": {"portfolio_initial_equity_usd": 100.0}, "inputs": [market_ref, funding_ref],
        },
        "registered_ledger_ref": ledger_ref,
    }

    with pytest.raises(ValueError, match="equity disagrees"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path, context=context)


def test_portfolio_risk_pass_recomputes_registered_sized_fill_replay(tmp_path):
    from analysis.strategy_factory.portfolio_mtm import replay_sized_fills
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    start = pd.Timestamp("2024-01-01T00:00:00Z")
    marks = pd.DataFrame(
        {"BTC": [100.0, 100.0, 90.0]},
        index=pd.date_range(start, periods=3, freq="1h"),
    )
    trade = {
        "trade_id": "risk-pass-1", "candidate_id": IDENTITY["candidate_id"],
        "symbol": "BTC", "side": "LONG", "entry_time": start.isoformat(),
        "exit_time": (start + pd.Timedelta(2, unit="h")).isoformat(),
        "entry_price": 100.0, "exit_price": 100.0, "quantity": 1.0,
        "leverage": 2.0, "stop_price": 80.0, "entry_fee_usd": 0.0,
        "exit_fee_usd": 0.0, "close_cost_reserve_usd": 0.0,
        "funding_pnl_usd": 0.0,
    }
    ledger_ref = _write_identity_artifact(tmp_path, "sized_ledger.json", {"trades": [trade]})
    mark_ref = _write_identity_artifact(
        tmp_path, "market_marks.json", {"rows": [
            {"timestamp": stamp.isoformat(), "symbol": "BTC", "close": float(price)}
            for stamp, price in zip(marks.index, marks["BTC"])
        ]},
    )
    funding_schedule_ref = _write_identity_artifact(tmp_path, "funding_schedule.json", {"events": []})
    actual_funding_ref = _write_identity_artifact(tmp_path, "actual_funding.json", {"events": []})
    limits = {
        "model": "explicit_cross_margin_maintenance_rates_v1",
        "maintenance_rates": {"BTC": 0.005},
        "max_drawdown_pct": 20.0, "max_margin_pct": 85.0,
        "max_maintenance_utilization_pct": 10.0, "max_gross_exposure_pct": 200.0,
        "global_risk_pct": 20.0, "symbol_risk_pct": 10.0,
        "direction_risk_pct": 15.0, "max_funding_debit_pct": 1.0,
        "expected_funding_schedule_artifact": funding_schedule_ref,
    }
    execution = {"portfolio_initial_equity_usd": 1000.0, "portfolio_risk_limits": limits}
    plan = {
        "candidate_id": IDENTITY["candidate_id"],
        "scope": {"start": start.isoformat(), "end": (start + pd.Timedelta(2, unit="h")).isoformat(),
                  "timeframe": "1h", "symbols": ["BTC"]},
        "execution": execution,
        "inputs": [
            {**mark_ref, "role": "context"},
            {**funding_schedule_ref, "role": "context"},
            {**actual_funding_ref, "role": "context"},
        ],
    }
    replay = replay_sized_fills(
        [trade], marks, [], initial_equity=1000.0, maintenance_rates={"BTC": 0.005},
        expected_funding_events=[], max_dd_pct=20.0, max_margin_pct=85.0,
        max_maintenance_utilization_pct=10.0, max_gross_exposure_pct=200.0,
        global_risk_pct=20.0, symbol_risk_pct=10.0, direction_risk_pct=15.0,
        max_funding_debit_pct=1.0, frequency="1h",
    )
    assert replay["status"] == "PASS"
    assert replay["max_drawdown_pct"] == pytest.approx(1.0)
    assert replay["max_bar_end_drawdown_pct"] == pytest.approx(0.0)
    marked = sum(len(row["position_marks"]) for row in replay["path"])
    artifact_ref = _write_identity_artifact(tmp_path, "risk_replay.json", {
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "source_ledger_artifact": ledger_ref,
        "mark_to_market_source_artifact": mark_ref,
        "funding_events_artifact": actual_funding_ref,
        "scope": plan["scope"],
        "initial_equity": replay["initial_equity"],
        "final_equity": replay["final_equity"],
        "realized_pnl_usd": replay["realized_pnl_usd"],
        "max_drawdown_pct": replay["max_drawdown_pct"],
        "max_bar_end_drawdown_pct": replay["max_bar_end_drawdown_pct"],
        "status": replay["status"], "rejected": replay["rejected"],
        "violations": replay["violations"],
        "timeline": replay["path"], "event_path": replay["event_path"],
        "coverage": {"grid_rows": len(replay["path"]), "positions_marked": marked,
                     "expected_positions": marked},
    })
    evidence = {
        **IDENTITY, "check_id": "portfolio_risk", "method": CHECKS["portfolio_risk"],
        "status": "PASS", "overlap_artifact": artifact_ref,
        "portfolio": {
            "initial_equity": replay["initial_equity"],
            "realized_pnl_usd": replay["realized_pnl_usd"],
            "max_drawdown_bps": 0.0,
            "max_drawdown_pct": replay["max_drawdown_pct"],
            "max_bar_end_drawdown_pct": replay["max_bar_end_drawdown_pct"],
            "max_margin_pct": replay["max_margin_pct"],
            "max_gross_exposure_pct": replay["max_gross_exposure_pct"],
            "max_maintenance_utilization_pct": replay["max_maintenance_utilization_pct"],
            "max_open_risk_pct": replay["max_open_risk_pct"],
            "max_funding_debit_pct": replay["max_funding_debit_pct"],
        },
        "overlap": {"timeline": replay["path"], "coverage": {
            "grid_rows": len(replay["path"]), "positions_marked": marked,
            "expected_positions": marked,
        }},
    }
    context = {"plan": plan, "registered_ledger_ref": ledger_ref}

    _validate_pass_evidence("portfolio_risk", evidence, tmp_path, context=context)

    artifact_path = tmp_path / "risk_replay.json"
    original_artifact = artifact_path.read_text(encoding="utf-8")
    altered = json.loads(original_artifact)
    altered["event_path"][2]["gross_exposure_pct"] += 1.0
    (tmp_path / "risk_replay.json").write_text(json.dumps(altered), encoding="utf-8")
    evidence["overlap_artifact"]["sha256"] = file_hash(tmp_path / "risk_replay.json")
    with pytest.raises(ValueError, match="gross_exposure_pct"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path, context=context)

    altered = json.loads(original_artifact)
    altered["max_bar_end_drawdown_pct"] = 0.5
    artifact_path.write_text(json.dumps(altered), encoding="utf-8")
    evidence["overlap_artifact"]["sha256"] = file_hash(artifact_path)
    with pytest.raises(ValueError, match="max_bar_end_drawdown_pct"):
        _validate_pass_evidence("portfolio_risk", evidence, tmp_path, context=context)


def test_random_p90_pass_requires_same_lifecycle_and_equal_sample_count(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    random_artifact = tmp_path / "random.json"
    random_artifact.write_text(json.dumps({
        **identity, "runs": 100, "seed": 9, "lifecycle": "first_signal_wins_non_overlapping",
        "real_event_count": 5, "random_event_count": 5,
        "actual_rows": [{"net_bps": 4.0} for _ in range(5)],
        "random_results": [{
            "net_bps": 0.1,
            "event_count": 5,
            "lifecycle": "first_signal_wins_non_overlapping",
        } | {"run_id": run_id} for run_id in range(100)],
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "random_p90_beaten",
        "method": "same_lifecycle_randomized_signal_control",
        "status": "PASS",
        "actual_net_bps": 20.0,
        "p90_net_bps": 0.1,
        "runs": 100,
        "seed": 9,
        "lifecycle": "first_signal_wins_non_overlapping",
        "real_event_count": 5,
        "random_event_count": 5,
        "random_artifact": {"path": random_artifact.name, "sha256": file_hash(random_artifact)},
    }
    with pytest.raises(ValueError, match="raw-bar random signal generation"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path)
    random_artifact.write_text(json.dumps({
        **identity, "runs": 100, "seed": 9, "lifecycle": "first_signal_wins_non_overlapping",
        "real_event_count": 5, "random_event_count": 5,
        "actual_rows": [{"net_bps": 5.0} for _ in range(5)],
        "random_results": [{
            "net_bps": 0.1,
            "event_count": 5,
            "lifecycle": "first_signal_wins_non_overlapping",
        } | {"run_id": run_id} for run_id in range(100)],
    }), encoding="utf-8")
    evidence["random_artifact"]["sha256"] = file_hash(random_artifact)
    with pytest.raises(ValueError, match="actual net"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path)
    random_artifact.write_text(json.dumps({
        **identity, "runs": 100, "seed": 9, "lifecycle": "first_signal_wins_non_overlapping",
        "real_event_count": 5, "random_event_count": 5,
        "actual_rows": [{"net_bps": 4.0} for _ in range(5)],
        "random_results": [{
            "net_bps": 0.1,
            "event_count": 5,
            "lifecycle": "first_signal_wins_non_overlapping",
        } | {"run_id": run_id} for run_id in range(100)],
    }), encoding="utf-8")
    evidence["random_artifact"]["sha256"] = file_hash(random_artifact)
    evidence["random_event_count"] = 4
    with pytest.raises(ValueError, match="equal real/random event counts"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path)


def test_random_p90_governed_pass_binds_actual_sample_to_registered_ledger(tmp_path):
    from analysis.strategy_factory.research_governance import _validate_pass_evidence

    identity = {"candidate_id": "CANDIDATE", "candidate_version": "v1", "registration_hash": "a" * 64}
    registered = tmp_path / "random_registered_ledger.json"
    registered.write_text(json.dumps({
        **identity,
        "trades": [
            {
                "trade_id": f"t{index}", "symbol": "BTC",
                "signal_time": f"2024-01-01T0{index * 2}:00:00Z",
                "entry_time": f"2024-01-01T0{index * 2}:00:00Z",
                "exit_time": f"2024-01-01T0{index * 2}:00:00Z",
                "net_bps": 4.0,
            }
            for index in range(5)
        ],
    }), encoding="utf-8")
    registered_ref = {"path": registered.name, "sha256": file_hash(registered)}
    universe = tmp_path / "random_universe.json"
    universe.write_text(json.dumps({
        "rows": [
            {
                "event_id": f"u{index}", "symbol": "BTC",
                "signal_time": f"2024-01-02T0{index}:00:00Z",
                "entry_time": f"2024-01-02T0{index}:00:00Z",
                "exit_time": f"2024-01-02T0{index}:00:00Z",
                "net_bps": float(index + 1),
            }
            for index in range(5)
        ],
    }), encoding="utf-8")
    universe_ref = {"path": universe.name, "sha256": file_hash(universe), "role": "context"}
    random_artifact = tmp_path / "random_governed.json"
    actual_rows = [
        {
            "trade_id": f"t{index}", "symbol": "BTC",
            "signal_time": f"2024-01-01T0{index * 2}:00:00Z",
            "entry_time": f"2024-01-01T0{index * 2}:00:00Z",
            "exit_time": f"2024-01-01T0{index * 2}:00:00Z",
            "net_bps": 4.0,
        }
        for index in range(5)
    ]
    random_artifact.write_text(json.dumps({
        **identity,
        "runs": 2,
        "seed": 9,
        "lifecycle": "first_signal_wins_non_overlapping",
        "real_event_count": 5,
        "random_event_count": 5,
        "randomization_method": "python_random_sample_without_replacement_v1",
        "random_universe_artifact": universe_ref,
        "random_universe_count": 5,
        "actual_rows": actual_rows,
        "random_results": [
            {"run_id": index, "run_index": index, "net_bps": 15.0, "event_count": 5, "lifecycle": "first_signal_wins_non_overlapping",
             "sampled_source_indices": [3, 2, 1, 0, 4] if index == 0 else [0, 2, 3, 1, 4],
             "sampled_source_ids": ["id:u3", "id:u2", "id:u1", "id:u0", "id:u4"] if index == 0 else ["id:u0", "id:u2", "id:u3", "id:u1", "id:u4"]}
            for index in range(2)
        ],
    }), encoding="utf-8")
    evidence = {
        **identity,
        "check_id": "random_p90_beaten",
        "method": "same_lifecycle_randomized_signal_control",
        "status": "PASS",
        "actual_net_bps": 20.0,
        "p90_net_bps": 15.0,
        "runs": 2,
        "seed": 9,
        "lifecycle": "first_signal_wins_non_overlapping",
        "real_event_count": 5,
        "random_event_count": 5,
        "random_artifact": {"path": random_artifact.name, "sha256": file_hash(random_artifact)},
    }
    context = {"registered_ledger_ref": registered_ref}
    with pytest.raises(ValueError, match="registered report ledger"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path, context=context)

    random_payload = json.loads(random_artifact.read_text(encoding="utf-8"))
    random_payload["actual_source_artifact"] = registered_ref
    random_artifact.write_text(json.dumps(random_payload), encoding="utf-8")
    evidence["random_artifact"]["sha256"] = file_hash(random_artifact)
    context["plan"] = {
        "inputs": [universe_ref],
        "scope": {"symbols": ["BTC"], "timeframe": "1h"},
    }
    with pytest.raises(ValueError, match="raw-bar random signal generation"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path, context=context)

    random_payload = json.loads(random_artifact.read_text(encoding="utf-8"))
    random_payload["actual_rows"][0]["entry_time"] = "2024-01-01T01:00:00Z"
    random_artifact.write_text(json.dumps(random_payload), encoding="utf-8")
    evidence["random_artifact"]["sha256"] = file_hash(random_artifact)
    with pytest.raises(ValueError, match="execution timestamps disagree"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path, context=context)

    random_payload["actual_rows"] = actual_rows
    random_artifact.write_text(json.dumps(random_payload), encoding="utf-8")
    evidence["random_artifact"]["sha256"] = file_hash(random_artifact)
    universe_payload = json.loads(universe.read_text(encoding="utf-8"))
    universe_payload["rows"][1]["entry_time"] = "2024-01-02T00:30:00Z"
    universe.write_text(json.dumps(universe_payload), encoding="utf-8")
    universe_ref["sha256"] = file_hash(universe)
    random_payload = json.loads(random_artifact.read_text(encoding="utf-8"))
    random_payload["random_universe_artifact"] = universe_ref
    random_artifact.write_text(json.dumps(random_payload), encoding="utf-8")
    evidence["random_artifact"]["sha256"] = file_hash(random_artifact)
    with pytest.raises(ValueError, match="violates first-signal-wins non-overlap"):
        _validate_pass_evidence("random_p90_beaten", evidence, tmp_path, context=context)


def test_random_lifecycle_accepts_entry_bar_close_labels_but_rejects_overlap():
    from analysis.strategy_factory.research_governance import _assert_non_overlapping_lifecycle

    same_bar_close = [{
        "symbol": "BTC", "entry_time": "2024-01-01T00:00:00Z",
        "exit_time": "2024-01-01T00:00:00Z",
    }]
    _assert_non_overlapping_lifecycle(same_bar_close, "same-bar ledger", bar_seconds=3600)
    _assert_non_overlapping_lifecycle([
        same_bar_close[0],
        {"symbol": "BTC", "entry_time": "2024-01-01T01:00:00Z", "exit_time": "2024-01-01T01:00:00Z"},
    ], "next-bar ledger", bar_seconds=3600)

    same_bar_and_long = [
        {"trade_id": "instant", "symbol": "BTC", "entry_time": "2024-01-01T00:00:00Z", "exit_time": "2024-01-01T00:00:00Z"},
        {"trade_id": "long", "symbol": "BTC", "entry_time": "2024-01-01T00:00:00Z", "exit_time": "2024-01-01T02:00:00Z"},
    ]
    for rows in (same_bar_and_long, list(reversed(same_bar_and_long))):
        with pytest.raises(ValueError, match="non-overlap"):
            _assert_non_overlapping_lifecycle(rows, "same-candle overlap", bar_seconds=3600)
    with pytest.raises(ValueError, match="non-overlap"):
        _assert_non_overlapping_lifecycle([
            {"trade_id": "a", "symbol": "BTC", "entry_time": "2024-01-01T00:00:00Z", "exit_time": "2024-01-01T00:00:00Z"},
            {"trade_id": "b", "symbol": "BTC", "entry_time": "2024-01-01T00:00:00Z", "exit_time": "2024-01-01T00:00:00Z"},
        ], "duplicate same-candle positions", bar_seconds=3600)
    with pytest.raises(ValueError, match="invalid lifecycle interval"):
        _assert_non_overlapping_lifecycle([
            {"symbol": "BTC", "entry_time": "2024-01-01T01:00:00Z", "exit_time": "2024-01-01T00:00:00Z"},
        ], "reversed ledger", bar_seconds=3600)
    with pytest.raises(ValueError, match="non-overlap"):
        _assert_non_overlapping_lifecycle([
            {"symbol": "BTC", "entry_time": "2024-01-01T00:00:00Z", "exit_time": "2024-01-01T02:00:00Z"},
            {"symbol": "BTC", "entry_time": "2024-01-01T01:00:00Z", "exit_time": "2024-01-01T03:00:00Z"},
        ], "overlapping ledger", bar_seconds=3600)


def test_registration_is_immutable_and_idempotent(protocol):
    root, _, plan, _ = protocol
    assert register(plan, root) == register(plan, root)
    altered = deepcopy(plan)
    altered["hypothesis"] = "changed after seeing results"
    with pytest.raises(ValueError, match="immutable"):
        register(altered, root)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(candidate_id="OTHER"),
    lambda r: r.update(training_pnl_included_in_headline=True),
    lambda r: r.update(started_at="2020-01-01T00:00:00Z"),
    lambda r: r["checks"].pop("walk_forward"),
    lambda r: r["checks"]["monte_carlo"].update(status="UNKNOWN"),
    lambda r: r["metrics"]["evaluation"].update(net_bps=float("nan")),
    lambda r: r["metrics"]["evaluation"].update(return_basis="leveraged_wallet_pct"),
    lambda r: r["trials"].append({"trial_id": "unbudgeted", "status": "FAIL"}),
])
def test_invalid_reports_fail_closed(protocol, mutation):
    root, _, _, report = protocol
    changed = deepcopy(report)
    mutation(changed)
    with pytest.raises((ValueError, KeyError)):
        validate_report(changed, root)


def test_changed_evidence_is_rejected(protocol):
    root, _, _, report = protocol
    (root / report["checks"]["causality"]["evidence"]["path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_report(report, root)


def test_same_code_replay_cannot_claim_independent_signal(protocol):
    root, _, _, report = protocol
    evidence = root / "not_independent.json"
    evidence.write_text(json.dumps({"check_id": "independent_signal", "method": "same_implementation_reproducibility", "status": "PASS"}), encoding="utf-8")
    report["checks"]["independent_signal"] = {"status": "PASS", "evidence": {"path": evidence.name, "sha256": file_hash(evidence)}}
    with pytest.raises(ValueError, match="method/identity"):
        validate_report(report, root)


def test_plan_purge_cannot_be_relaxed(protocol):
    from analysis.strategy_factory.research_governance import validate_plan

    root, _, plan, _ = protocol
    changed = deepcopy(plan)
    changed["experiment_id"] = "purge_violation"
    changed["split"]["purge_bars"] = 0
    with pytest.raises(ValueError, match="purge"):
        validate_plan(changed, root)


def test_templates_cannot_accidentally_register_as_valid():
    from analysis.strategy_factory.research_governance import ROOT, read, validate_plan
    with pytest.raises((ValueError, KeyError, TypeError)):
        validate_plan(read(ROOT / "analysis/strategy_factory/templates/research_plan.template.json"), ROOT)


def test_legacy_output_can_be_audited_but_cannot_package(protocol):
    from analysis.strategy_factory.research_orchestrator import build_research_run, build_validation_snapshot, build_shadow_bundle
    root, path, _, _ = protocol
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    run, _ = build_research_run(root=root, candidate_id="CANDIDATE", candidate_version="v1", blueprint_path=root / "blueprint.json", report_paths=[path], ledger_paths=[root / "trades.json"], data_snapshot_id="data", context_snapshot_id=None, execution_profile=profile, parameters={})
    validation = build_validation_snapshot(run, {}, {"contract_pass": {"status": "PASS"}}, contract_ok=True, safety_ok=True)
    with pytest.raises(ValueError, match="registered research report"):
        build_shadow_bundle(run, validation, execution_profile=profile, symbols=["ETH"], sleeve="test", side="LONG", timeframe="1h")


def test_registered_run_rejects_parameter_drift(protocol):
    from analysis.strategy_factory.research_orchestrator import build_research_run
    root, path, _, _ = protocol
    with pytest.raises(ValueError, match="parameter hash"):
        build_research_run(root=root, candidate_id="CANDIDATE", candidate_version="v1", blueprint_path=root / "blueprint.json", report_paths=[path], ledger_paths=[root / "trades.json"], data_snapshot_id="data", context_snapshot_id=None, execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2), parameters={"changed": True}, protocol_report_path=path)


def test_snapshot_metadata_and_unknown_status_do_not_pass(protocol):
    from analysis.strategy_factory.research_orchestrator import build_research_run, build_validation_snapshot
    root, path, _, _ = protocol
    run, _ = build_research_run(root=root, candidate_id="CANDIDATE", candidate_version="v1", blueprint_path=root / "blueprint.json", report_paths=[path], ledger_paths=[root / "trades.json"], data_snapshot_id="data", context_snapshot_id=None, execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2), parameters={})
    assert build_validation_snapshot(run, {}, {"accepted": True}).shadow_observation_allowed is False
    assert build_validation_snapshot(run, {}, {"walk_forward": {"value": "PASS"}}).shadow_observation_allowed is False
