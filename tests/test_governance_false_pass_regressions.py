"""Regression cases for governance evidence that currently admits false PASSes."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory import research_governance as gov
from tests.research_governance_fixture import registered_report


def _registered_fixture(root):
    from tests.test_research_governance import protocol
    _, _, plan, report = protocol.__wrapped__(root)
    report["checks"]["data_coverage"]["evidence"] = {
        "path": "data_coverage.json", "sha256": gov.file_hash(root / "data_coverage.json")}
    return plan, report


def _check_evidence(root, report, name):
    ref = report["checks"][name]["evidence"]
    return json.loads((root / ref["path"]).read_text(encoding="utf-8"))


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return {"path": path.name, "sha256": gov.file_hash(path)}


def _validate(name, evidence, root, context):
    gov._validate_pass_evidence(name, evidence, root, context=context)


def test_causality_rejects_vacuous_early_prefixes(tmp_path):
    plan, report = _registered_fixture(tmp_path)
    evidence = _check_evidence(tmp_path, report, "causality")
    full_ref = evidence["prefix_checks"][0]["full_signal_mask"]
    full = json.loads((tmp_path / full_ref["path"]).read_text(encoding="utf-8"))

    assert len(full["decisions"]) == 8784
    assert [item["prefix_bars"] for item in evidence["prefix_checks"]] == [2, 4]

    from research.validation.correctness import _validate_legacy_causality_consistency
    context = {"plan": plan, "registered_ledger_ref": report["artifacts"]["ledger"]}
    _validate_legacy_causality_consistency(evidence, tmp_path, context)
    with pytest.raises(ValueError, match="requires selected v2 native raw-prefix execution"):
        _validate("causality", evidence, tmp_path, context)


def test_causality_rejects_receipt_trade_ids_unrelated_to_selected_ledger(tmp_path):
    plan, report = _registered_fixture(tmp_path)
    evidence = _check_evidence(tmp_path, report, "causality")
    ledger_ref = report["artifacts"]["ledger"]
    ledger = json.loads((tmp_path / ledger_ref["path"]).read_text(encoding="utf-8"))
    receipt_ref = evidence["outcome_availability_artifact"]
    receipt = json.loads((tmp_path / receipt_ref["path"]).read_text(encoding="utf-8"))
    from research.validation.correctness import _validate_legacy_causality_consistency
    context = {"plan": plan, "registered_ledger_ref": ledger_ref}
    _validate_legacy_causality_consistency(evidence, tmp_path, context)
    for row in receipt["rows"]:
        row["trade_id"] = "unrelated-" + row["trade_id"]
    evidence["outcome_availability_artifact"] = _write_json(tmp_path / receipt_ref["path"], receipt)

    ledger_ids = {row["trade_id"] for row in ledger["trades"]}
    receipt_ids = {row["trade_id"] for row in receipt["rows"]}
    assert ledger_ids.isdisjoint(receipt_ids)

    with pytest.raises(ValueError, match="not the matching registered signal/trade identity"):
        _validate(
            "causality",
            evidence,
            tmp_path,
            {"plan": plan, "registered_ledger_ref": ledger_ref},
        )


def test_causality_rejects_outcome_available_at_signal(tmp_path):
    plan, report = _registered_fixture(tmp_path)
    evidence = _check_evidence(tmp_path, report, "causality")
    receipt_ref = evidence["outcome_availability_artifact"]
    receipt_path = tmp_path / receipt_ref["path"]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    from research.validation.correctness import _validate_legacy_causality_consistency
    context = {"plan": plan, "registered_ledger_ref": report["artifacts"]["ledger"]}
    _validate_legacy_causality_consistency(evidence, tmp_path, context)
    receipt["rows"][0]["outcome_available_at"] = receipt["rows"][0]["signal_available_at"]
    updated_ref = _write_json(receipt_path, receipt)
    evidence["outcome_availability_artifact"]["sha256"] = updated_ref["sha256"]

    with pytest.raises(ValueError, match="strictly later than its signal"):
        _validate("causality", evidence, tmp_path, context)


def test_data_coverage_rejects_registered_symbol_missing_from_records(tmp_path):
    plan, report = _registered_fixture(tmp_path)
    evidence = _check_evidence(tmp_path, report, "data_coverage")
    input_item = evidence["inputs"][0]
    data_path = tmp_path / input_item["path"]
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    for row in payload["records"]:
        row["symbol"] = plan["scope"]["symbols"][0]
    updated_ref = _write_json(data_path, payload)
    input_item["sha256"] = updated_ref["sha256"]
    for ref in plan["inputs"]:
        if ref["path"] == updated_ref["path"]:
            ref["sha256"] = updated_ref["sha256"]
    _validate("data_coverage", evidence, tmp_path, {"plan": plan})

    plan["scope"]["symbols"] = ["ETH", "BTC"]
    evidence["scope"] = plan["scope"]
    payload["symbols"] = ["ETH", "BTC"]
    for row in payload["records"]:
        row["symbol"] = "ETH"
    updated_ref = _write_json(data_path, payload)
    input_item["sha256"] = updated_ref["sha256"]
    for ref in plan["inputs"]:
        if ref["path"] == updated_ref["path"]:
            ref["sha256"] = updated_ref["sha256"]
    if plan["baseline"]["path"] == updated_ref["path"]:
        plan["baseline"]["sha256"] = updated_ref["sha256"]

    with pytest.raises(ValueError, match="OHLC for every registered symbol"):
        _validate("data_coverage", evidence, tmp_path, {"plan": plan})


def test_data_coverage_rejects_close_only_registered_price_data(tmp_path):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(hours=1)
    scope = {
        "start": start.isoformat().replace("+00:00", "Z"),
        "end": end.isoformat().replace("+00:00", "Z"),
        "symbols": ["ETH"],
        "timeframe": "1h",
    }
    data_path = tmp_path / "ETHUSDT_1h.csv"
    data_path.write_text(
        "timestamp,close\n"
        "2024-01-01T00:00:00Z,100\n"
        "2024-01-01T01:00:00Z,101\n",
        encoding="utf-8",
    )
    data_ref = {"path": data_path.name, "sha256": gov.file_hash(data_path), "role": "data"}
    plan = {"scope": scope, "inputs": [data_ref]}
    evidence = {
        "check_id": "data_coverage",
        "method": gov.CHECKS["data_coverage"],
        "status": "PASS",
        "scope": scope,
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

    with pytest.raises(ValueError, match="cannot prove usable OHLC"):
        _validate("data_coverage", evidence, tmp_path, {"plan": plan})


def _cost_stress_case(root, *, source_trade_id="selected-trade", funding_pnl_bps=5000.0):
    source_path = root / "source_trades.csv"
    source_path.write_text(
        "trade_id,scenario,net_return_bps\n"
        f"{source_trade_id},raw_reference,978\n",
        encoding="utf-8",
    )
    source_ref = {"path": source_path.name, "sha256": gov.file_hash(source_path)}
    scenario_rows = []
    scenarios = {}
    for scenario_id in gov.COST_STRESS_SCENARIO_ROSTER:
        definition = gov.COST_STRESS_SCENARIO_DEFINITIONS[scenario_id]
        entry_fee = definition["fee_bps_per_side"]
        exit_fee = entry_fee * 1.1
        entry_slippage = 1.0
        exit_slippage = 1.0
        execution_cost = entry_fee + exit_fee + entry_slippage + exit_slippage
        stress_extra = max(0.0, definition["minimum_round_trip_cost_bps"] - execution_cost)
        net = 1000.0 - execution_cost - stress_extra + funding_pnl_bps
        scenario_rows.append({
            "candidate_id": "CANDIDATE",
            "scenario_id": scenario_id,
            "trade_id": source_trade_id,
            "status": "OK",
            "gross_return_bps": 1000.0,
            "entry_fee_bps": entry_fee,
            "exit_fee_bps": exit_fee,
            "entry_slippage_bps": entry_slippage,
            "exit_slippage_bps": exit_slippage,
            "funding_pnl_bps": funding_pnl_bps,
            "funding_covered": True,
            "minimum_round_trip_cost_bps": definition["minimum_round_trip_cost_bps"],
            "net_return_bps": net,
            "side": "LONG",
            "entry_price": 100.0,
            "exit_price": 110.0,
            "fill_fraction": definition["partial_fill_fraction"],
            "latency_5m_bars": definition["latency_5m_bars"],
            "funding_enabled": definition["funding"],
            "source_net_return_bps": 978.0,
        })
        scenarios[scenario_id] = {
            "status": "PASS",
            "trade_count": 1,
            "net_bps": net,
            "source_trade_count": 1,
            "total_rows": 1,
            "evaluated_trade_count": 1,
            "non_comparable_count": 0,
            "coverage_valid": True,
            "ledger_reconciled": True,
        }

    scenario_path = root / "scenario_ledger.json"
    scenario_ref = _write_json(scenario_path, {"rows": scenario_rows})
    evidence = {
        "check_id": "cost_stress",
        "method": gov.CHECKS["cost_stress"],
        "status": "PASS",
        "candidate_id": "CANDIDATE",
        "scenarios": scenarios,
        "required_scenarios": list(gov.COST_STRESS_SCENARIO_ROSTER),
        "scenario_definitions": gov.COST_STRESS_SCENARIO_DEFINITIONS,
        "source_artifacts": {
            "scenario_ledger": scenario_ref,
            "source_trade_artifact": source_ref,
        },
        "source_selector": {"format": "csv", "scenario": "raw_reference"},
    }
    context = {
        "plan": {"baseline": source_ref, "inputs": [{**source_ref, "role": "data"}]},
        "registered_ledger_ref": source_ref,
    }
    return evidence, context, source_ref


def test_cost_stress_rejects_arithmetic_without_raw_funding_and_slippage_sources(tmp_path):
    evidence, context, source_ref = _cost_stress_case(tmp_path)
    context["plan"]["inputs"][0].update(source_ref)

    with pytest.raises(ValueError, match="requires registered raw execution inputs"):
        _validate("cost_stress", evidence, tmp_path, context)


def test_cost_stress_rejects_source_trades_unrelated_to_selected_ledger(tmp_path):
    evidence, context, _ = _cost_stress_case(
        tmp_path, source_trade_id="unrelated-source-trade", funding_pnl_bps=0.0
    )
    selected_ledger_path = tmp_path / "selected_ledger.json"
    selected_ledger_ref = _write_json(selected_ledger_path, {
        "trades": [{"trade_id": "selected-ledger-trade", "net_return_bps": -100.0}],
    })
    context["registered_ledger_ref"] = selected_ledger_ref

    with pytest.raises(ValueError, match="not the exact registered report ledger"):
        _validate("cost_stress", evidence, tmp_path, context)


def test_max_drawdown_rejects_flat_incomplete_path_against_losing_ledger(tmp_path):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    middle = start + timedelta(hours=1)
    end = start + timedelta(hours=2)
    stamps = [value.isoformat().replace("+00:00", "Z") for value in (start, middle, end)]
    ledger_path = tmp_path / "selected_ledger.json"
    ledger_ref = _write_json(ledger_path, {
        "trades": [{
            "trade_id": "losing-trade",
            "symbol": "ETH", "side": "LONG", "entry_price": 100.0,
            "exit_price": 99.0, "quantity": 1.0, "notional_usdt": 100.0,
            "signal_available_at": stamps[0],
            "entry_time": stamps[1],
            "exit_time": stamps[2],
            "net_return_bps": -100.0,
        }],
    })
    mark_path = tmp_path / "ETHUSDT_marks.json"
    mark_ref = _write_json(mark_path, {"rows": [
        {"timestamp": stamps[0], "symbol": "ETH", "close": 100.0},
        {"timestamp": stamps[1], "symbol": "ETH", "close": 100.0},
        {"timestamp": stamps[2], "symbol": "ETH", "close": 99.0},
    ]})
    measurement_path = tmp_path / "drawdown_measurement.json"
    measurement_ref = _write_json(measurement_path, {
        "candidate_id": "CANDIDATE",
        "candidate_version": "v1",
        "registration_hash": "r" * 64,
        "source_artifact": ledger_ref,
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "mark_to_market_source_artifact": mark_ref,
        "timeline": [{"timestamp": stamp, "source_timestamp": stamp,
            "mark_price": price, "equity": price, "equity_bps": bps}
            for stamp, price, bps in zip(stamps, (100.0, 100.0, 99.0), (0.0, 0.0, -100.0))],
        "max_drawdown_bps": 100.0,
    })
    scope = {
        "start": stamps[0], "end": stamps[2], "symbols": ["ETH"], "timeframe": "1h",
    }
    evidence = {
        "check_id": "max_drawdown",
        "method": gov.CHECKS["max_drawdown"],
        "status": "PASS",
        "candidate_id": "CANDIDATE",
        "candidate_version": "v1",
        "registration_hash": "r" * 64,
        "max_drawdown_bps": 100.0,
        "threshold_bps": 200.0,
        "performance_artifact": measurement_ref,
        "source_artifact": ledger_ref,
        "window": {"window_id": "full_scope", "start": stamps[0], "end": stamps[2]},
    }
    context = {
        "plan": {"scope": scope, "inputs": [{**mark_ref, "role": "context"}],
                 "execution": {"portfolio_initial_equity_usd": 100.0}},
        "registered_ledger_ref": ledger_ref,
    }

    _validate("max_drawdown", evidence, tmp_path, context)
    measurement = json.loads(measurement_path.read_text(encoding="utf-8"))
    measurement["timeline"][2]["equity"] = 100.0
    evidence["performance_artifact"] = _write_json(measurement_path, measurement)
    with pytest.raises(ValueError, match="timeline USD equity"):
        _validate("max_drawdown", evidence, tmp_path, context)
    measurement["timeline"].pop(1)
    evidence["performance_artifact"] = _write_json(measurement_path, measurement)
    with pytest.raises(ValueError, match="full registered bar grid"):
        _validate("max_drawdown", evidence, tmp_path, context)
