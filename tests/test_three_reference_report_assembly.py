import json
import sqlite3
from datetime import datetime, timedelta

import pandas as pd
import pytest

import analysis.strategy_factory.assemble_three_reference_reports as assembler
from analysis.strategy_factory.assemble_three_reference_reports import assess_cost_stress, assess_data_coverage
from analysis.strategy_factory.ledger_reconciliation import reconcile_ledger
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import three_reference_forward_evidence as forward
from live_trading.core.config import BotConfig
from live_trading.core.entry_schedule import VERSION as ENTRY_VERSION
from live_trading.core.reference_decision_evidence import encode as encode_feature_evidence
from live_trading.core.reference_exit import VERSION as EXIT_VERSION
from live_trading.core.reference_market_store import ReferenceMarketStore
from live_trading.core.research_paper import ResearchPaperBroker
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.runtime_store import RuntimeStore
from test_three_reference_forward_evidence import (
    _freeze_and_build_forward_capture,
    _registered_forward_claim,
)


def _diagnostics(*, positive=True, funding=100.0):
    scenarios = {}
    for scenario_id in (
        "S1_ACCOUNT_REALISTIC",
        "S2_OPERATIONAL_P75",
        "S3_HOSTILE_100",
        "S4_TAIL_200",
    ):
        scenarios[scenario_id] = {
            "status": "POSITIVE_REFERENCE" if positive else "NEGATIVE_REFERENCE",
            "funding_coverage_pct": funding,
            "path_coverage_pct": None,
            "source_trade_count": 10,
            "total_rows": 10,
            "evaluated_trade_count": 10,
            "non_comparable_count": 0,
            "metrics": {"trade_count": 10, "net_bps": 10.0 if positive else -10.0},
        }
    return {
        "source": {},
        "stop_declared": False,
        "scenarios": scenarios,
    }


def _scenario_rows(candidate_id):
    definitions = {
        "S1_ACCOUNT_REALISTIC": (0, 0.0, 1.0, 980.5),
        "S2_OPERATIONAL_P75": (3, 0.0, 1.0, 980.5),
        "S3_HOSTILE_100": (1, 100.0, 1.0, 899.0),
        "S4_TAIL_200": (2, 200.0, 0.5, 799.0),
    }
    rows = []
    for scenario_id, (latency, minimum_cost, fill_fraction, net) in definitions.items():
        for index in range(10):
            rows.append({
                "candidate_id": candidate_id,
                "scenario_id": scenario_id,
                "status": "OK",
                "symbol": "BTC",
                "side": "LONG",
                "signal_time": f"2024-01-{index + 1:02d}T00:00:00Z",
                "entry_price": 100.0,
                "exit_price": 110.0,
                "gross_return_bps": 1000.0,
                "entry_fee_bps": 5.0,
                "exit_fee_bps": 5.5,
                "entry_slippage_bps": 4.0,
                "exit_slippage_bps": 4.0,
                "funding_pnl_bps": -1.0,
                "funding_covered": True,
                "funding_enabled": True,
                "latency_5m_bars": latency,
                "fill_fraction": fill_fraction,
                "minimum_round_trip_cost_bps": minimum_cost,
                "source_net_return_bps": 1.0,
                "net_return_bps": net,
            })
    return pd.DataFrame(rows)


def test_ledger_arithmetic_is_recomputed_before_evidence_can_pass() -> None:
    ledger = pd.DataFrame([
        {
            "side": "LONG",
            "entry_price": 100.0,
            "exit_price": 101.0,
            "gross_return_bps": 100.0,
            "fee_bps": 10.0,
            "slippage_bps": 5.0,
            "funding_pnl_bps": -2.0,
            "net_return_bps": 83.0,
        }
    ])

    result = assembler.audit_ledger_arithmetic(ledger)

    assert result["status"] == "PASS"
    assert result["max_abs_price_error_bps"] < 1e-6
    assert result["max_abs_cost_error_bps"] < 1e-6

    mixed_ledger = pd.concat(
        [
            ledger,
            pd.DataFrame(
                [
                    {
                        "side": "LONG",
                        "entry_price": 0.0,
                        "exit_price": 101.0,
                        "gross_return_bps": 100.0,
                        "fee_bps": 10.0,
                        "slippage_bps": 5.0,
                        "funding_pnl_bps": -2.0,
                        "net_return_bps": 83.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    mixed_result = assembler.audit_ledger_arithmetic(mixed_ledger)
    assert mixed_result["status"] == "FAIL"
    assert mixed_result["invalid_rows"] == [1]

    ledger.loc[0, "net_return_bps"] = 999.0
    assert assembler.audit_ledger_arithmetic(ledger)["status"] == "FAIL"


def _prepare_cost_case(tmp_path, *, positive=True, funding=100.0):
    candidate = "SHORT_CAUSAL_RANKER_SIDEWAYS_H96"
    diagnostics = _diagnostics(positive=positive, funding=funding)
    source_path = tmp_path / assembler.EXPECTED_SOURCE_PATHS[candidate]
    source_path.parent.mkdir(parents=True)
    source_path.write_text(json.dumps({"canonical_validation": [{
        "spec": {"experiment_id": assembler.SOURCE_SELECTORS[candidate]["experiment_id"]},
        "trades": [
            {
                "symbol": "BTC",
                "signal_time": f"2024-01-{index + 1:02d}T00:00:00Z",
                "net_return_bps": 1.0,
            }
            for index in range(10)
        ],
    }]}), encoding="utf-8")
    diagnostics["source"] = {"path": assembler.EXPECTED_SOURCE_PATHS[candidate], "sha256": assembler.digest(source_path)}
    diagnostic_path = tmp_path / f"{candidate.lower()}_diagnostic.json"
    diagnostic_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    scenario_path = tmp_path / "scenario_trades.parquet"
    rows = _scenario_rows(candidate)
    if positive:
        for scenario_id in diagnostics["scenarios"]:
            diagnostics["scenarios"][scenario_id]["metrics"]["net_bps"] = float(
                rows.loc[rows["scenario_id"] == scenario_id, "net_return_bps"].sum()
            )
    rows.to_parquet(scenario_path, index=False)
    lineage_path = tmp_path / "lineage.json"
    lineage_path.write_text(json.dumps({"source_artifacts": {candidate: diagnostics["source"]}}), encoding="utf-8")
    (tmp_path / "execution_cost_snapshot.json").write_text("{}", encoding="utf-8")
    execution_path = tmp_path / "execution.json"
    execution_path.write_text("{}", encoding="utf-8")
    if not positive:
        rows["exit_price"] = 99.0
        rows["gross_return_bps"] = -100.0
        rows["exit_fee_bps"] = 4.95
        for scenario_id in diagnostics["scenarios"]:
            selected = rows.loc[rows["scenario_id"] == scenario_id]
            execution_cost = (
                selected["entry_fee_bps"]
                + selected["exit_fee_bps"]
                + selected["entry_slippage_bps"]
                + selected["exit_slippage_bps"]
            )
            extra = (
                selected["minimum_round_trip_cost_bps"] - execution_cost
            ).clip(lower=0.0)
            rows.loc[selected.index, "net_return_bps"] = (
                selected["gross_return_bps"]
                - execution_cost
                - extra
                + selected["funding_pnl_bps"]
            )
            diagnostics["scenarios"][scenario_id]["metrics"]["net_bps"] = float(
                rows.loc[rows["scenario_id"] == scenario_id, "net_return_bps"].sum()
            )
        rows.to_parquet(scenario_path, index=False)
        diagnostic_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    plan = {"inputs": [
        {
            "role": "data",
            "path": assembler.EXPECTED_SOURCE_PATHS[candidate],
            "sha256": diagnostics["source"]["sha256"],
        },
        {"role": "execution", "path": execution_path.name, "sha256": assembler.digest(execution_path)},
    ]}
    return candidate, diagnostics, rows, plan


def _bind_minimal_cost_stress_provenance(tmp_path, plan):
    execution_path = tmp_path / "execution.json"
    execution_path.write_text(
        json.dumps({
            "schema_version": "five_strategy_execution_stress_profile_v2",
            "slippage_calibration": "causal_5m_range_participation_v1",
            "notional_usdt": 1000.0,
        }),
        encoding="utf-8",
    )
    for item in plan["inputs"]:
        if item.get("role") == "execution":
            item["sha256"] = assembler.digest(execution_path)
    plan["execution"] = {"scenario_notional_usdt": 1000.0}

    context_refs = {}
    funding_refs = {}
    for symbol in ("BTC",):
        market_path = tmp_path / f"data/historical/{symbol}USDT_5m.parquet"
        market_path.parent.mkdir(parents=True, exist_ok=True)
        market_times = pd.date_range("2023-12-31T23:55:00Z", periods=3000, freq="5min")
        market = pd.DataFrame({
            "timestamp": market_times,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "quote_volume": 100000.0,
        })
        market.to_parquet(market_path, index=False)
        funding_path = tmp_path / f"data/futures_context/{symbol}USDT_funding.parquet"
        funding_path.parent.mkdir(parents=True, exist_ok=True)
        funding = pd.DataFrame({
            "timestamp": pd.date_range("2023-12-31T16:00:00Z", periods=31, freq="8h"),
            "funding_rate": 0.0,
        })
        funding.to_parquet(funding_path, index=False)
        for kind, path, target in (
            ("context_5m", market_path, context_refs),
            ("funding", funding_path, funding_refs),
        ):
            relative = path.relative_to(tmp_path).as_posix()
            reference = {
                "path": relative,
                "sha256": assembler.digest(path),
                "role": "context",
                "input_kind": kind,
                "symbol": symbol,
            }
            plan["inputs"].append(reference)
            target[symbol] = reference

    lineage_path = tmp_path / "lineage.json"
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    lineage["context_5m"] = context_refs
    lineage["funding"] = funding_refs
    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")


def _registered_cost_source_ref(tmp_path, candidate):
    relative = assembler.EXPECTED_SOURCE_PATHS[candidate]
    path = tmp_path / relative
    return {"path": relative, "sha256": assembler.digest(path)}


def test_cost_stress_evidence_is_identity_bound_and_persisted(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path)
    registered_ledger_ref = _registered_cost_source_ref(tmp_path, candidate)
    evidence, path = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=registered_ledger_ref,
    )

    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["method"] == "frozen_cost_scenarios"
    assert evidence["candidate_id"] == candidate
    assert evidence["candidate_version"] == "v1"
    assert evidence["registration_hash"] == "a" * 64
    assert set(evidence["required_scenarios"]) == set(evidence["scenarios"])
    assert evidence["source_artifacts"]["source_trade_artifact"] == registered_ledger_ref
    assert "execution_contract" in evidence["provenance_failures"]
    assert "raw_5m_inputs" in evidence["provenance_failures"]
    assert all(item["status"] == "NOT_VALIDATED" for item in evidence["scenarios"].values())
    forged_pass = json.loads(json.dumps(evidence))
    forged_pass["status"] = "PASS"
    for scenario in forged_pass["scenarios"].values():
        scenario["status"] = "PASS"
    from analysis.strategy_factory.research_governance import _validate_pass_evidence
    with pytest.raises(ValueError, match="registered raw execution inputs"):
        _validate_pass_evidence(
            "cost_stress", forged_pass, tmp_path,
            context={"registered_ledger_ref": registered_ledger_ref, "plan": plan},
        )
    assert json.loads(path.read_text(encoding="utf-8")) == evidence


def test_cost_stress_pass_recomputes_each_scenario_net_from_fill_components(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path)
    registered_ledger_ref = _registered_cost_source_ref(tmp_path, candidate)
    _bind_minimal_cost_stress_provenance(tmp_path, plan)
    evidence, _ = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=registered_ledger_ref,
    )

    rows.loc[
        (rows["scenario_id"] == "S1_ACCOUNT_REALISTIC") & (rows.index == rows.index[0]),
        "net_return_bps",
    ] = 999.0
    scenario_path = tmp_path / "scenario_trades.parquet"
    rows.to_parquet(scenario_path, index=False)
    evidence["source_artifacts"]["scenario_ledger"]["sha256"] = assembler.digest(scenario_path)
    with pytest.raises(ValueError, match="net return"):
        from analysis.strategy_factory.research_governance import _validate_pass_evidence
        _validate_pass_evidence(
            "cost_stress", evidence, tmp_path,
            context={
                "registered_ledger_ref": registered_ledger_ref,
                "plan": plan,
            },
        )


def test_cost_stress_missing_funding_coverage_is_not_validated(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path, positive=True, funding=98.0)
    evidence, _ = assess_cost_stress(candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path)

    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["failed_scenarios"] == []
    assert set(evidence["not_validated_scenarios"]) == set(evidence["required_scenarios"])


def test_cost_stress_preserves_fully_measured_negative_scenario_as_fail(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path, positive=False, funding=100.0)
    _bind_minimal_cost_stress_provenance(tmp_path, plan)
    evidence, _ = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=_registered_cost_source_ref(tmp_path, candidate),
    )

    assert evidence["status"] == "FAIL"
    assert set(evidence["failed_scenarios"]) == set(evidence["required_scenarios"])
    assert evidence["not_validated_scenarios"] == []


def test_cost_stress_rejects_wrong_source_identity(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path)
    diagnostics["source"]["path"] = "wrong/source.json"
    evidence, _ = assess_cost_stress(candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path)

    assert evidence["status"] == "NOT_VALIDATED"
    assert "source_artifact" in evidence["provenance_failures"]
    assert evidence["failed_scenarios"] == []


def test_cost_stress_producer_rejects_row_arithmetic_drift_when_report_totals_match(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path)
    _bind_minimal_cost_stress_provenance(tmp_path, plan)
    changed_index = rows.index[rows["scenario_id"].eq("S1_ACCOUNT_REALISTIC")][0]
    rows.loc[changed_index, "net_return_bps"] = 100.0
    diagnostics["scenarios"]["S1_ACCOUNT_REALISTIC"]["metrics"]["net_bps"] = float(
        rows.loc[rows["scenario_id"].eq("S1_ACCOUNT_REALISTIC"), "net_return_bps"].sum()
    )
    rows.to_parquet(tmp_path / "scenario_trades.parquet", index=False)
    (tmp_path / f"{candidate.lower()}_diagnostic.json").write_text(
        json.dumps(diagnostics), encoding="utf-8"
    )

    evidence, _ = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=_registered_cost_source_ref(tmp_path, candidate),
    )

    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["scenarios"]["S1_ACCOUNT_REALISTIC"]["arithmetic_valid"] is False
    assert "S1_ACCOUNT_REALISTIC" in evidence["invalid_arithmetic_scenarios"]
    assert evidence["failed_scenarios"] == []


def test_cost_stress_invalid_arithmetic_cannot_be_reported_as_economic_fail(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path, positive=False)
    _bind_minimal_cost_stress_provenance(tmp_path, plan)
    rows["net_return_bps"] = 100.0
    rows.to_parquet(tmp_path / "scenario_trades.parquet", index=False)
    for scenario_id in diagnostics["scenarios"]:
        diagnostics["scenarios"][scenario_id]["metrics"]["net_bps"] = 1000.0
    (tmp_path / f"{candidate.lower()}_diagnostic.json").write_text(
        json.dumps(diagnostics), encoding="utf-8"
    )

    evidence, _ = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=_registered_cost_source_ref(tmp_path, candidate),
    )

    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["failed_scenarios"] == []
    assert set(evidence["invalid_arithmetic_scenarios"]) == set(evidence["required_scenarios"])


def test_cost_stress_unknown_scenario_prevents_aggregate_fail_but_keeps_measured_failure(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path, positive=False)
    _bind_minimal_cost_stress_provenance(tmp_path, plan)
    changed_index = rows.index[rows["scenario_id"].eq("S2_OPERATIONAL_P75")][0]
    rows.loc[changed_index, "net_return_bps"] = 100.0
    diagnostics["scenarios"]["S2_OPERATIONAL_P75"]["metrics"]["net_bps"] = float(
        rows.loc[rows["scenario_id"].eq("S2_OPERATIONAL_P75"), "net_return_bps"].sum()
    )
    rows.to_parquet(tmp_path / "scenario_trades.parquet", index=False)
    (tmp_path / f"{candidate.lower()}_diagnostic.json").write_text(
        json.dumps(diagnostics), encoding="utf-8"
    )

    evidence, evidence_path = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=_registered_cost_source_ref(tmp_path, candidate),
    )
    report_check = assembler.cost_stress_report_check(evidence, evidence_path)

    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["scenarios"]["S1_ACCOUNT_REALISTIC"]["status"] == "FAIL"
    assert evidence["scenarios"]["S2_OPERATIONAL_P75"]["status"] == "NOT_VALIDATED"
    assert evidence["failed_scenarios"] == ["S1_ACCOUNT_REALISTIC", "S3_HOSTILE_100", "S4_TAIL_200"]
    assert evidence["invalid_arithmetic_scenarios"] == ["S2_OPERATIONAL_P75"]
    assert report_check["status"] == "NOT_VALIDATED"
    assert "measured_economic_failure:S1_ACCOUNT_REALISTIC" in report_check["reason"]


def test_cost_stress_unbound_negative_result_is_not_an_economic_fail(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path, positive=False)
    _bind_minimal_cost_stress_provenance(tmp_path, plan)
    wrong_ledger_ref = {"path": "some/other/ledger.json", "sha256": "0" * 64}

    evidence, _ = assess_cost_stress(
        candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path,
        registered_ledger_ref=wrong_ledger_ref,
    )

    assert evidence["status"] == "NOT_VALIDATED"
    assert "registered_report_ledger_binding_mismatch" in evidence["provenance_failures"]
    assert evidence["failed_scenarios"] == []
    assert set(evidence["not_validated_scenarios"]) == set(evidence["required_scenarios"])


def test_cost_stress_rejects_positive_remainder_when_latency_row_is_not_comparable(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path)
    scenario_mask = rows["scenario_id"].eq("S2_OPERATIONAL_P75")
    rows.loc[scenario_mask & (rows.groupby("scenario_id").cumcount() == 0), "status"] = "NON_COMPARABLE"

    evidence, _ = assess_cost_stress(candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path)

    assert evidence["status"] == "NOT_VALIDATED"
    assert "S2_OPERATIONAL_P75" in evidence["not_validated_scenarios"]
    assert evidence["scenarios"]["S2_OPERATIONAL_P75"]["coverage_valid"] is False


def test_cost_stress_rejects_missing_source_trade_even_when_remaining_rows_reconcile(tmp_path):
    assembler.ROOT = tmp_path
    candidate, diagnostics, rows, plan = _prepare_cost_case(tmp_path)
    diagnostics["scenarios"]["S3_HOSTILE_100"]["metrics"] = {"trade_count": 9, "net_bps": 9.0}
    rows = rows.loc[~(rows["scenario_id"].eq("S3_HOSTILE_100") & (rows.groupby("scenario_id").cumcount() == 0))].copy()

    evidence, _ = assess_cost_stress(candidate, "v1", "a" * 64, diagnostics, rows, plan, tmp_path)

    assert evidence["status"] == "NOT_VALIDATED"
    assert "S3_HOSTILE_100" in evidence["not_validated_scenarios"]
    assert evidence["scenarios"]["S3_HOSTILE_100"]["coverage_valid"] is False


def test_cost_stress_report_check_preserves_not_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(assembler, "ROOT", tmp_path)
    evidence_path = tmp_path / "cost_stress.json"
    evidence_path.write_text(json.dumps({"status": "NOT_VALIDATED"}), encoding="utf-8")

    check = assembler.cost_stress_report_check(
        {
            "status": "NOT_VALIDATED",
            "provenance_failures": ["raw_5m_inputs"],
            "not_validated_scenarios": ["S2_OPERATIONAL_P75"],
        },
        evidence_path,
    )

    assert check["status"] == "NOT_VALIDATED"
    assert "provenance:raw_5m_inputs" in check["reason"]
    assert "scenario:S2_OPERATIONAL_P75" in check["reason"]
    assert check["evidence"]["sha256"] == assembler.digest(evidence_path)


def test_data_coverage_checks_registered_grid_and_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(assembler, "ROOT", tmp_path)
    sources = {
        "BTCUSDT_1h.parquet": ("data", pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")),
        "BTCUSDT_5m.parquet": ("context", pd.date_range("2026-01-01", periods=37, freq="5min", tz="UTC")),
        "BTCUSDT_funding.parquet": ("context", pd.date_range("2025-12-31 20:00", periods=3, freq="8h", tz="UTC")),
    }
    inputs = []
    for name, (role, timestamps) in sources.items():
        directory = "data/historical" if "funding" not in name else "data/futures_context"
        source = tmp_path / directory / name
        source.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"timestamp": timestamps}).to_parquet(source, index=False)
        inputs.append({"role": role, "path": str(source.relative_to(tmp_path)).replace("\\", "/"), "sha256": assembler.digest(source)})
    plan = {
        "scope": {"symbols": ["BTC"], "start": "2026-01-01T00:00:00Z", "end": "2026-01-01T03:00:00Z"},
        "inputs": inputs,
    }

    evidence, _ = assess_data_coverage("CANDIDATE", "v1", "a" * 64, plan, tmp_path)

    assert evidence["status"] == "PASS"
    assert evidence["failed_inputs"] == []


def test_data_coverage_rejects_missing_inventory_and_incomplete_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(assembler, "ROOT", tmp_path)
    source = tmp_path / "data" / "historical" / "BTCUSDT_1h.parquet"
    source.parent.mkdir(parents=True)
    pd.DataFrame({"timestamp": [pd.Timestamp("2026-01-01T00:00:00Z")]}).to_parquet(source, index=False)
    plan = {
        "scope": {"symbols": ["BTC"], "start": "2026-01-01T00:00:00Z", "end": "2026-01-01T03:00:00Z"},
        "inputs": [{"role": "data", "path": "data/historical/BTCUSDT_1h.parquet", "sha256": assembler.digest(source)}],
    }

    evidence, _ = assess_data_coverage("CANDIDATE", "v1", "a" * 64, plan, tmp_path)

    assert evidence["status"] == "FAIL"
    assert any(item.startswith("missing_expected_input:") for item in evidence["failed_inputs"])
    assert evidence["inputs"][0]["grid_gaps"] == 3


def test_ledger_reconciliation_marks_mixed_regime_as_unresolved_not_false_attributed(tmp_path):
    path = tmp_path / "ledger.parquet"
    row = {
        "trade_id": "t1",
        "candidate_id": "CANDIDATE",
        "candidate_version": "v1",
        "regime": "DECLARED_SCOPE_MIXED_UNATTRIBUTED",
        "timeframe": "1h",
        "side": "LONG",
        "symbol": "BTC",
        "signal_available_at": "2026-01-01T00:00:00Z",
        "entry_time": "2026-01-01T00:00:00Z",
        "outcome_available_at": "2026-01-01T01:00:00Z",
        "entry_price": 100.0,
        "exit_price": 101.0,
        "gross_return_bps": 100.0,
        "fee_bps": 0.0,
        "slippage_bps": 0.0,
        "funding_pnl_bps": 0.0,
        "net_return_bps": 100.0,
        "scenario_id": "S1_ACCOUNT_REALISTIC",
        "engine": "independent_economic_replay_v1",
    }
    pd.DataFrame([row]).to_parquet(path, index=False)
    plan = {
        "candidate_id": "CANDIDATE",
        "candidate_version": "v1",
        "scope": {
            "symbols": ["BTC"],
            "regimes": ["SIDEWAYS_LOWVOL", "TRANSITION"],
            "timeframe": "1h",
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-01-01T02:00:00Z",
        },
        "split": {
            "train_end": "2026-01-01T01:30:00Z",
            "evaluation_start": "2026-01-01T01:30:00Z",
            "holdout_start": "2026-01-01T01:30:00Z",
        },
    }
    reported = {
        window: {"return_basis": "unlevered_fixed_notional_bps", "trade_count": count, "net_bps": net,
                 "gross_winner_bps": gross_winner, "gross_loser_bps": gross_loser, "max_dd_bps": dd}
        for window, count, net, gross_winner, gross_loser, dd in (
            ("train_diagnostic", 1, 100.0, 100.0, 0.0, 0.0),
            ("evaluation", 0, 0.0, 0.0, 0.0, 0.0),
            ("holdout", 0, 0.0, 0.0, 0.0, 0.0),
            ("recent_120d", 0, 0.0, 0.0, 0.0, 0.0),
        )
    }

    result = reconcile_ledger(path, plan, reported, {"scenario_id": "S1_ACCOUNT_REALISTIC", "engine": "independent_economic_replay_v1"})

    assert result["status"] == "PASS"


def _finalize_forward_observation(tmp_path, monkeypatch):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    evidence = _freeze_and_build_forward_capture(
        tmp_path, monkeypatch, registration, registration_path, start, end
    )
    captured_at = datetime.fromisoformat(
        evidence["summary"]["captured_at"].replace("Z", "+00:00")
    )
    from analysis.strategy_factory import trial_receipts

    class ObservationClock(datetime):
        @classmethod
        def now(cls, tz=None):
            value = captured_at + timedelta(minutes=1)
            return value if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr(trial_receipts, "datetime", ObservationClock)
    registration_ref = {
        "path": registration_path.relative_to(tmp_path).as_posix(),
        "sha256": forward._sha256_file(registration_path),
    }
    manifest_path = tmp_path / evidence["snapshot_manifest"]["path"]
    manifest_ref = {
        "path": evidence["snapshot_manifest"]["path"],
        "sha256": forward._sha256_file(manifest_path),
    }
    output_dir = f"analysis/reports/forward_assembly_test/{registration['plan']['experiment_id']}"
    finalized = forward.finalize_fixed_candidate_observation(
        tmp_path,
        registration_ref,
        manifest_ref,
        output_dir=output_dir,
    )
    return finalized, registration, registration_ref, manifest_ref, output_dir, writer


def test_finalized_forward_sqlite_evidence_assembles_registered_run_and_paused_snapshot(
    tmp_path, monkeypatch
):
    finalized, registration, _registration_ref, manifest_ref, output_dir, writer = (
        _finalize_forward_observation(tmp_path, monkeypatch)
    )
    try:
        run_path = tmp_path / finalized["research_run"]["path"]
        snapshot_path = tmp_path / finalized["validation_snapshot"]["path"]
        run = json.loads(run_path.read_text(encoding="utf-8"))
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        report = json.loads(
            (tmp_path / finalized["research_report"]["path"]).read_text(encoding="utf-8")
        )
        plan = registration["plan"]
        provenance = snapshot["metrics"]["forward_observation"]

        assert run["candidate_id"] == plan["candidate_id"]
        assert run["candidate_version"] == plan["candidate_version"]
        assert run["blueprint_hash"] == plan["strategy_identity"]["blueprint_hash"]
        assert run["execution_profile_hash"] == plan["execution"]["profile_hash"]
        assert run["parameter_hash"] == plan["selection"]["parameter_hash"]
        assert run["registered_scope"] == plan["scope"]
        artifact_kinds = {item["kind"] for item in run["artifacts"]}
        assert {
            "governed_research_report",
            "research_registration",
            "trial_receipt_manifest",
            "trial_execution_outcomes",
            "trial_receipt_seal",
        }.issubset(artifact_kinds)

        assert provenance["registration_hash"] == registration["registration_hash"]
        assert provenance["trial_execution_seal_hash"] == finalized["seal"]["seal_hash"]
        assert provenance["selected_trial_id"] == report["selected_trial_id"]
        assert provenance["selected_receipt_hash"] == finalized["receipt"]["receipt_hash"]
        assert provenance["selected_result_sha256"] == finalized["result"]["sha256"]
        assert provenance["strategy_identity_hash"] == plan["strategy_identity"]["identity_hash"]
        assert provenance["forward_capture_evidence_artifact"] == finalized["capture"]
        assert provenance["ledger_artifact"] == finalized["ledger"]

        for key, report_gate in report["checks"].items():
            assert snapshot["gates"][key] == report_gate
            assert run["governance_gates"][key] == report_gate
            assert report_gate["status"] == "NOT_VALIDATED"
        assert snapshot["gates"]["forward_observation_integrity"]["status"] == "PASS"
        assert snapshot["gates"]["contract_pass"]["status"] == "PASS"
        assert snapshot["gates"]["safety_pass"]["status"] == "FAIL"
        assert snapshot["shadow_observation_allowed"] is False
        assert snapshot["live_eligibility"] == "LIVE_INELIGIBLE"
        assert finalized["shadow_observation_allowed"] is False
        assert finalized["live_eligibility"] == "BLOCKED"

        retry = forward.finalize_fixed_candidate_observation(
            tmp_path,
            _registration_ref,
            manifest_ref,
            output_dir=output_dir,
        )
        assert retry["research_run"] == finalized["research_run"]
        assert retry["validation_snapshot"] == finalized["validation_snapshot"]
    finally:
        writer.close()


def test_observed_quote_identity_survives_restart_sqlite_capture_and_report_sidecars(
    tmp_path, monkeypatch
):
    registration, registration_path, start, end, writer = _registered_forward_claim(tmp_path)
    candidate = forward._CANDIDATES[0]
    component = candidate["runtime_component"]
    symbol = "BTCUSDT"
    run_id = f"run-{candidate['run_index']}"
    capture_time = end + timedelta(minutes=5)
    stored_at = (end + timedelta(minutes=1)).isoformat()

    import live_trading.core.runtime_store as runtime_store_module

    monkeypatch.setattr(runtime_store_module, "_now", lambda: stored_at)
    runtime_dir = tmp_path / "observed-worker"

    def new_broker():
        config = BotConfig()
        config.research_paper_components = [component]
        store = RuntimeStore(runtime_dir, runtime_id="worker")
        instance = ResearchPaperBroker(
            runtime_dir,
            RiskEngine(config, state_file=runtime_dir / "risk.json"),
            quote_observation=True,
            runtime_store=store,
            project_root=tmp_path,
        )
        instance.bundles_by_component[component] = {
            "candidate_id": candidate["candidate_id"],
            "candidate_version": forward.EXPECTED_VERSION,
            "component": component,
            "run_id": run_id,
            "strategy_parameters": {
                "entry_schedule_version": ENTRY_VERSION,
                "exit_policy": {"reference_exit": {"version": EXIT_VERSION}},
            },
            "execution_profile": {
                "timeframe": "1h",
                "entry_latency_bars": 0,
                "horizon_bars": 1,
                "leverage": 1,
            },
        }
        return instance

    signal_time = pd.Timestamp(start)
    entry_ready = start + timedelta(hours=1, seconds=5)
    frame = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]},
        index=pd.DatetimeIndex([signal_time]),
    )
    frame.attrs["three_reference_feature_contract"] = {
        "decision_available_at": entry_ready.isoformat()
    }
    feature_evidence = encode_feature_evidence(frame)
    decision = {
        "signal": "LONG",
        "reason": "frozen_reference_setup",
        "metadata": {
            "shadow_only": True,
            "candidate_id": candidate["candidate_id"],
            "candidate_version": forward.EXPECTED_VERSION,
            "component": component,
            "run_id": run_id,
            "decision_available_at": entry_ready.isoformat(),
            "exit_bars": 1,
        },
    }

    market = ReferenceMarketStore(tmp_path / "observed-market.sqlite3")

    def observe_quote(at, bid, ask):
        stamp = at.isoformat()
        market.health(
            f"quote:{symbol}",
            stamp,
            {"event_time": stamp, "received_at": stamp,
             "bids": [[bid, 10.0]], "asks": [[ask, 10.0]]},
        )
        return market.status(f"quote:{symbol}")["payload"]

    try:
        broker = new_broker()
        broker.process("BTC/USDT", signal_time, frame, decision)
        pending = next(iter(broker.state["lifecycles"].values()))["pending"]
        decision_id = pending["decision_id"]
        paper_intent_id = pending["paper_intent_id"]

        # Simulate restart/recovery while still queued, then replay the exact
        # candidate-symbol-candle. Both semantic identities must be unchanged.
        broker = new_broker()
        broker.process("BTC/USDT", signal_time, frame, decision)
        pending = next(iter(broker.state["lifecycles"].values()))["pending"]
        assert (pending["decision_id"], pending["paper_intent_id"]) == (
            decision_id, paper_intent_id
        )

        entry_at = start + timedelta(hours=1, seconds=6)
        entry_events = broker.process_observed_quotes(
            {symbol: observe_quote(entry_at, 99.0, 100.0)}, now=entry_at.isoformat()
        )
        assert len(entry_events) == 1
        assert entry_events[0]["event_type"] == "research_paper_entry"
        assert entry_events[0]["decision_id"] == decision_id
        assert entry_events[0]["paper_intent_id"] == paper_intent_id
        assert entry_events[0]["exchange_execution"] is False

        # A second recovery/replay after the entry cannot create another fill.
        broker = new_broker()
        broker.process("BTC/USDT", signal_time, frame, decision)
        assert broker.process_observed_quotes(
            {symbol: observe_quote(entry_at + timedelta(seconds=1), 99.0, 100.0)},
            now=(entry_at + timedelta(seconds=1)).isoformat(),
        ) == []
        open_position = next(iter(broker.state["lifecycles"].values()))["open"]
        assert open_position["decision_id"] == decision_id
        assert open_position["paper_intent_id"] == paper_intent_id

        exit_candle = start + timedelta(hours=1)
        next_frame = pd.DataFrame(
            {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]},
            index=pd.DatetimeIndex([pd.Timestamp(exit_candle)]),
        )
        next_frame.attrs["three_reference_feature_contract"] = {
            "decision_available_at": (end + timedelta(seconds=5)).isoformat()
        }
        broker.process("BTC/USDT", exit_candle, next_frame, None)
        exit_at = end + timedelta(seconds=6)
        exit_events = broker.process_observed_quotes(
            {symbol: observe_quote(exit_at, 100.0, 101.0)}, now=exit_at.isoformat()
        )
        assert len(exit_events) == 1
        assert exit_events[0]["event_type"] == "research_paper_exit"
        assert exit_events[0]["decision_id"] == decision_id
        assert exit_events[0]["paper_intent_id"] == paper_intent_id
        assert exit_events[0]["observed_entry_fill"] == entry_events[0]["observed_entry_fill"]
        assert exit_events[0]["exchange_execution"] is False

        source = broker.runtime_store._connect()
        try:
            runtime_events = [tuple(row) for row in source.execute(
                "SELECT * FROM runtime_events WHERE runtime_id=? ORDER BY monotonic_sequence",
                (broker.runtime_store.runtime_id,),
            ).fetchall()]
            lifecycle_states = [tuple(row) for row in source.execute(
                "SELECT * FROM lifecycle_state WHERE runtime_id=?",
                (broker.runtime_store.runtime_id,),
            ).fetchall()]
            quote_snapshots = [tuple(row) for row in source.execute(
                "SELECT * FROM candle_input_snapshots WHERE runtime_id=? AND candle_time LIKE 'quote-source:%'",
                (broker.runtime_store.runtime_id,),
            ).fetchall()]
        finally:
            source.close()

        target_decisions = writer.execute(
            "SELECT event_id FROM runtime_events WHERE runtime_id='worker' AND candidate_version=? "
            "AND sleeve=? AND symbol=? AND signal_candle_time=? AND event_type='reference_setup_decision'",
            (forward.EXPECTED_VERSION, component, symbol, start.isoformat()),
        ).fetchall()
        assert len(target_decisions) == 1
        writer.execute("DELETE FROM runtime_events WHERE event_id=?", (target_decisions[0][0],))
        current_sequence = writer.execute(
            "SELECT COALESCE(MAX(monotonic_sequence),0) FROM runtime_events WHERE runtime_id='worker'"
        ).fetchone()[0]
        for offset, row in enumerate(runtime_events, start=1):
            values = list(row)
            values[11] = current_sequence + offset
            writer.execute(
                "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values
            )
        for row in lifecycle_states:
            writer.execute(
                "INSERT OR REPLACE INTO lifecycle_state VALUES(?,?,?,?,?,?,?,?,?,?)", row
            )
        for row in quote_snapshots:
            writer.execute(
                "INSERT INTO candle_input_snapshots VALUES(?,?,?,?,?,?,?)", row
            )
        writer.execute(
            "UPDATE candle_input_snapshots SET input_hash=?,payload_json=? "
            "WHERE runtime_id='worker' AND symbol=? AND candle_time=?",
            (feature_evidence["sha256"], json.dumps(feature_evidence, sort_keys=True),
             symbol, start.isoformat()),
        )
        shared_decisions = writer.execute(
            "SELECT event_id,payload_json FROM runtime_events WHERE runtime_id='worker' "
            "AND symbol=? AND signal_candle_time=? AND event_type='reference_setup_decision'",
            (symbol, start.isoformat()),
        ).fetchall()
        assert len(shared_decisions) == 3
        for event_id, payload_json in shared_decisions:
            payload = json.loads(payload_json)
            payload["feature_snapshot_sha256"] = feature_evidence["sha256"]
            writer.execute(
                "UPDATE runtime_events SET payload_hash=?,payload_json=? WHERE event_id=?",
                (forward._sha256_bytes(forward._canonical_bytes(payload)),
                 json.dumps(payload, sort_keys=True), event_id),
            )
        writer.commit()

        evidence = _freeze_and_build_forward_capture(
            tmp_path, monkeypatch, registration, registration_path, start, end
        )
        ledger = gov.read(tmp_path / evidence["ledger"]["path"])
        assert len(ledger["lifecycle_decisions"]) == 1
        assert ledger["lifecycle_decisions"][0]["payload"]["decision_id"] == decision_id
        lifecycle = ledger["lifecycle_rows"]
        entry = next(row for row in lifecycle if row["event_type"] == "research_paper_entry")
        exit_row = next(row for row in lifecycle if row["event_type"] == "research_paper_exit")
        assert entry["payload"]["decision_id"] == exit_row["payload"]["decision_id"] == decision_id
        assert entry["payload"]["paper_intent_id"] == exit_row["payload"]["paper_intent_id"] == paper_intent_id
        assert len(ledger["quote_evidence"]) == 2
        assert {
            fill["source_quote_snapshot_id"]
            for row in (entry, exit_row)
            for fill in (row["payload"].get("observed_entry_fill"),
                         row["payload"].get("observed_exit_fill"))
            if isinstance(fill, dict) and fill.get("fill_type") == "OBSERVED_QUOTE_PAPER"
        } == {item["snapshot_id"] for item in ledger["quote_evidence"]}

        captured_at = datetime.fromisoformat(
            evidence["summary"]["captured_at"].replace("Z", "+00:00")
        )
        from analysis.strategy_factory import trial_receipts

        class ObservationClock(datetime):
            @classmethod
            def now(cls, tz=None):
                value = captured_at + timedelta(minutes=1)
                return value if tz is not None else value.replace(tzinfo=None)

        monkeypatch.setattr(trial_receipts, "datetime", ObservationClock)
        registration_ref = {
            "path": registration_path.relative_to(tmp_path).as_posix(),
            "sha256": forward._sha256_file(registration_path),
        }
        manifest_path = tmp_path / evidence["snapshot_manifest"]["path"]
        manifest_ref = {
            "path": evidence["snapshot_manifest"]["path"],
            "sha256": forward._sha256_file(manifest_path),
        }
        output_dir = f"analysis/reports/forward_identity_e2e/{registration['plan']['experiment_id']}"
        finalized = forward.finalize_fixed_candidate_observation(
            tmp_path, registration_ref, manifest_ref, output_dir=output_dir
        )
        run = json.loads((tmp_path / finalized["research_run"]["path"]).read_text())
        snapshot = json.loads((tmp_path / finalized["validation_snapshot"]["path"]).read_text())
        report = json.loads((tmp_path / finalized["research_report"]["path"]).read_text())
        provenance = snapshot["metrics"]["forward_observation"]
        assert provenance["forward_capture_evidence_artifact"] == finalized["capture"]
        assert provenance["ledger_artifact"] == finalized["ledger"]
        assert report["forward_observation"]["forward_capture_evidence_artifact"] == finalized["capture"]
        assert report["forward_observation"]["ledger_artifact"] == finalized["ledger"]
        assert any(item.get("sha256") == finalized["ledger"]["sha256"] for item in run["artifacts"])
        assert snapshot["live_eligibility"] == "LIVE_INELIGIBLE"
        assert finalized["live_eligibility"] == "BLOCKED"
        assert finalized["shadow_observation_allowed"] is False
    finally:
        writer.close()


def test_finalized_forward_restart_rejects_tampered_sqlite_snapshot(tmp_path, monkeypatch):
    finalized, _registration, registration_ref, manifest_ref, output_dir, writer = (
        _finalize_forward_observation(tmp_path, monkeypatch)
    )
    try:
        capture = gov.read(tmp_path / finalized["capture"]["path"])
        manifest = gov.read(tmp_path / capture["snapshot_manifest"]["path"])
        sqlite_path = tmp_path / manifest["snapshot"]["path"]
        sqlite_path.write_bytes(sqlite_path.read_bytes() + b"tampered")

        with pytest.raises(ValueError, match="snapshot missing or hash mismatch"):
            forward.finalize_fixed_candidate_observation(
                tmp_path,
                registration_ref,
                manifest_ref,
                output_dir=output_dir,
            )
        assert json.loads(
            (tmp_path / finalized["research_run"]["path"]).read_text(encoding="utf-8")
        )["run_id"].startswith("forward_")
    finally:
        writer.close()
