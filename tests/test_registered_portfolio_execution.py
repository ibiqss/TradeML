from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_portfolio_execution import (
    SCHEMA_VERSION,
    _digest,
    build_registered_portfolio_execution_evidence,
    decode_registered_portfolio_snapshot_source,
)
from analysis.strategy_factory.registered_portfolio_replay import replay_registered_portfolio
from analysis.strategy_factory.trial_receipts import ArtifactIntegrityError


IDENTITY_HASH = "1" * 64
ENGINE_INPUT_HASH = "2" * 64
RECEIPT_HASH = "3" * 64
PARAMETER_HASH = "4" * 64
_ENGINE_FILL_FIELDS = (
    "symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price",
)


def _artifact_payload_sha256(payload):
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def _refresh_registered_artifact_refs(args):
    args["ledger_artifact_ref"]["sha256"] = _artifact_payload_sha256(args["ledger"])
    execution = args["execution"]
    execution["ledger_artifact"] = dict(args["ledger_artifact_ref"])
    execution["input_artifacts"] = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in args["plan"]["inputs"]),
        key=lambda item: (item["path"], item["sha256"]),
    )
    execution.pop("execution_hash", None)
    execution["execution_hash"] = _digest(execution)
    args["execution_artifact_ref"]["sha256"] = _artifact_payload_sha256(execution)


def _sync_execution_trade_fills(args):
    execution = args["execution"]
    execution["engine_trades"] = [
        {field: row[field] for field in _ENGINE_FILL_FIELDS}
        for row in args["ledger"]["rows"]
    ]
    execution["trade_count"] = len(execution["engine_trades"])


def _fixture():
    mark_ref = {
        "path": "data/historical/BTCUSDT_1h.parquet",
        "sha256": "a" * 64,
        "role": "data",
        "input_kind": "ohlcv_1h",
    }
    schedule_ref = {
        "path": "data/futures_context/expected_funding.csv",
        "sha256": "b" * 64,
        "role": "context",
        "input_kind": "expected_funding_schedule",
    }
    identity = {
        "candidate_id": "LONG_TEST_CANDIDATE",
        "candidate_version": "long_test_v1",
        "identity_hash": IDENTITY_HASH,
    }
    common = {
        "experiment_id": "portfolio-bridge-test",
        "trial_id": "trial_001",
        "receipt_hash": RECEIPT_HASH,
        "parameter_hash": PARAMETER_HASH,
        "candidate_id": identity["candidate_id"],
        "candidate_version": identity["candidate_version"],
        "strategy_identity_hash": IDENTITY_HASH,
    }
    plan = {
        "experiment_id": common["experiment_id"],
        "candidate_id": common["candidate_id"],
        "candidate_version": common["candidate_version"],
        "strategy_identity": identity,
        "scope": {
            "start": "2025-01-01T00:00:00+00:00",
            "end": "2025-01-01T02:00:00+00:00",
            "timeframe": "1h",
            "symbols": ["BTC"],
        },
        "inputs": [mark_ref, schedule_ref],
        "execution": {
            "portfolio_initial_equity_usd": 10000.0,
            "portfolio_risk_limits": {
                "model": "explicit_cross_margin_maintenance_rates_v1",
                "maintenance_rates": {"BTC": 0.01},
                "expected_funding_schedule_artifact": {
                    "path": schedule_ref["path"],
                    "sha256": schedule_ref["sha256"],
                },
            },
        },
    }
    receipt = {
        "trial_id": common["trial_id"],
        "receipt_hash": common["receipt_hash"],
        "parameter_hash": common["parameter_hash"],
    }
    ledger = {
        "artifact_kind": "registered_long_trade_ledger",
        "schema_version": "registered_long_trade_ledger_v1",
        **common,
        # An engine unit fill is deliberately not promoted to strategy sizing.
        "rows": [{"trade_id": "trade-1", "symbol": "BTC", "side": "LONG", "size": 1.0}],
    }
    ledger["ledger_hash"] = _digest(ledger)
    ledger_ref = {
        "path": "ledger.json",
        "sha256": _artifact_payload_sha256(ledger),
    }
    execution = {
        "artifact_kind": "registered_long_execution",
        "schema_version": "long_test_v1",
        **common,
        "ledger_artifact": ledger_ref,
        "input_artifacts": sorted(
            ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
            key=lambda item: (item["path"], item["sha256"]),
        ),
        "engine_input_hash": ENGINE_INPUT_HASH,
        "decision_trace_hash": "5" * 64,
        "execution_contract": {"funding_model": "excluded_raw_diagnostic"},
    }
    execution["execution_hash"] = _digest(execution)
    execution_ref = {
        "path": "execution.json",
        "sha256": _artifact_payload_sha256(execution),
    }

    def snapshot(schema, sources, rows, *, engine_hash=ENGINE_INPUT_HASH):
        value = {
            "schema_version": schema,
            "strategy_identity_hash": IDENTITY_HASH,
            "engine_input_hash": engine_hash,
            "source_artifacts": sources,
            "rows": rows,
        }
        value["snapshot_sha256"] = _digest(value)
        return value

    times = [
        "2025-01-01T00:00:00+00:00",
        "2025-01-01T01:00:00+00:00",
        "2025-01-01T02:00:00+00:00",
    ]
    marks = snapshot(
        "registered_portfolio_mark_snapshot_v1",
        [{"path": mark_ref["path"], "sha256": mark_ref["sha256"]}],
        [{"symbol": "BTC", "time": stamp, "mark_price": 100000.0 + index}
         for index, stamp in enumerate(times)],
    )
    funding = snapshot(
        "registered_portfolio_funding_snapshot_v1",
        [{"path": schedule_ref["path"], "sha256": schedule_ref["sha256"]}],
        [{"symbol": "BTC", "time": "2025-01-01T01:00:00+00:00", "funding_rate": 0.0001}],
    )
    schedule = snapshot(
        "registered_portfolio_funding_schedule_snapshot_v1",
        [{"path": schedule_ref["path"], "sha256": schedule_ref["sha256"]}],
        [{"symbol": "BTC", "time": "2025-01-01T01:00:00+00:00", "funding_rate": 0.0001}],
    )
    args = {
        "plan": plan,
        "receipt": receipt,
        "execution": execution,
        "ledger": ledger,
        "execution_artifact_ref": execution_ref,
        "ledger_artifact_ref": ledger_ref,
        "mark_snapshot": marks,
        "funding_snapshot": funding,
        "expected_funding_schedule": schedule,
    }
    return args


def test_registered_portfolio_evidence_is_identity_bound_and_stays_unvalidated():
    args = _fixture()

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["schema_version"] == SCHEMA_VERSION
    assert evidence["status"] == "NON_COMPARABLE"
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert evidence["identity"]["strategy_identity_hash"] == IDENTITY_HASH
    assert evidence["execution_binding"]["execution_hash"] == args["execution"]["execution_hash"]
    assert evidence["snapshots"]["marks"]["coverage"]["coverage_valid"] is True
    assert evidence["sizing_stop_cost_maintenance_funding_contract"]["missing_fields"]
    assert evidence["evidence_hash"] == _digest(
        {key: value for key, value in evidence.items() if key != "evidence_hash"}
    )


def _decode_source(source_kind, source_schema, rows, *, availability="available", symbols=None):
    source_bytes = json.dumps(
        {"schema_version": source_schema, "rows": rows},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    source_ref = {
        "path": "data/registered_source.json",
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
    }
    return decode_registered_portfolio_snapshot_source(
        source_bytes,
        source_artifact_ref=source_ref,
        registered_source_artifacts=[{**source_ref, "role": "data"}],
        source_kind=source_kind,
        source_schema=source_schema,
        availability=availability,
        symbols=symbols or ["BTC", "ETH"],
    )


@pytest.mark.parametrize(
    ("source_kind", "source_schema", "rows", "expected_rows"),
    [
        (
            "mark_price",
            "registered_mark_price_rows_v1",
            [
                {"symbol": "ETH", "time": "2025-01-01T02:00:00+00:00", "mark_price": 200.0},
                {"symbol": "BTC", "time": "2025-01-01T02:00:00+00:00", "mark_price": 102.0},
                {"symbol": "BTC", "time": "2025-01-01T01:00:00+00:00", "mark_price": 101.0},
            ],
            [
                {"symbol": "BTC", "time": "2025-01-01T01:00:00+00:00", "mark_price": 101.0},
                {"symbol": "BTC", "time": "2025-01-01T02:00:00+00:00", "mark_price": 102.0},
                {"symbol": "ETH", "time": "2025-01-01T02:00:00+00:00", "mark_price": 200.0},
            ],
        ),
        (
            "actual_funding",
            "registered_actual_funding_events_v1",
            [
                {"symbol": "ETH", "time": "2025-01-01T08:00:00+00:00", "funding_rate": -0.0002},
                {"symbol": "BTC", "time": "2025-01-01T00:00:00+00:00", "funding_rate": 0.0001},
            ],
            [
                {"symbol": "BTC", "time": "2025-01-01T00:00:00+00:00", "funding_rate": 0.0001},
                {"symbol": "ETH", "time": "2025-01-01T08:00:00+00:00", "funding_rate": -0.0002},
            ],
        ),
    ],
)
def test_registered_source_decoder_emits_deterministic_canonical_rows(
    source_kind, source_schema, rows, expected_rows
):
    first = _decode_source(source_kind, source_schema, rows)
    second = _decode_source(source_kind, source_schema, list(reversed(rows)))

    assert first["rows"] == expected_rows
    assert second["rows"] == expected_rows
    assert first["provenance"]["status"] == "DERIVED"
    assert first["provenance"]["verified_registered_source_bytes"] is True
    assert first["provenance"]["source_bytes_sha256"] == first["provenance"]["source_artifact"]["sha256"]
    assert first["provenance"]["row_count"] == len(expected_rows)


@pytest.mark.parametrize(
    ("rows", "symbols", "reason"),
    [
        (
            [
                {"symbol": "BTC", "time": "2025-01-01T00:00:00+00:00", "mark_price": 100.0},
                {"symbol": "BTC", "time": "2025-01-01T00:00:00Z", "mark_price": 101.0},
            ],
            ["BTC"],
            "source_row_1_timestamp_duplicated",
        ),
        (
            [{"symbol": "ETH", "time": "2025-01-01T00:00:00+00:00", "mark_price": 100.0}],
            ["BTC"],
            "source_row_0_symbol_conflicts_with_registered_scope",
        ),
        (
            [{"symbol": "BTC", "time": "2025-01-01 00:00:00", "mark_price": 100.0}],
            ["BTC"],
            "source_row_0_timestamp_invalid",
        ),
    ],
)
def test_registered_source_decoder_fails_closed_for_duplicate_or_conflicting_rows(
    rows, symbols, reason
):
    decoded = _decode_source(
        "mark_price", "registered_mark_price_rows_v1", rows, symbols=symbols
    )

    assert decoded["rows"] == []
    assert decoded["provenance"]["status"] == "NOT_VALIDATED"
    assert decoded["provenance"]["reason"] == reason


def test_registered_source_decoder_does_not_infer_mark_from_ohlcv_close():
    decoded = _decode_source(
        "mark_price",
        "ohlcv_1h",
        [{
            "symbol": "BTC", "time": "2025-01-01T00:00:00+00:00",
            "open": 99.0, "high": 102.0, "low": 98.0, "close": 101.0,
        }],
        symbols=["BTC"],
    )

    assert decoded["rows"] == []
    assert decoded["provenance"]["status"] == "NOT_VALIDATED"
    assert decoded["provenance"]["reason"] == "source_schema_unsupported_for_kind"


def test_actual_funding_events_do_not_validate_expected_schedule():
    decoded = _decode_source(
        "expected_funding_schedule",
        "registered_actual_funding_events_v1",
        [{"symbol": "BTC", "time": "2025-01-01T08:00:00+00:00", "funding_rate": 0.0001}],
        symbols=["BTC"],
    )

    assert decoded["rows"] == []
    assert decoded["provenance"]["status"] == "NOT_VALIDATED"
    assert decoded["provenance"]["reason"] == "source_schema_unsupported_for_kind"


def test_explicitly_registered_expected_schedule_uses_its_own_schema():
    decoded = _decode_source(
        "expected_funding_schedule",
        "registered_expected_funding_schedule_rows_v1",
        [{"symbol": "BTC", "time": "2025-01-01T08:00:00+00:00", "funding_rate": 0.0001}],
        symbols=["BTC"],
    )

    assert decoded["rows"] == [
        {"symbol": "BTC", "time": "2025-01-01T08:00:00+00:00", "funding_rate": 0.0001}
    ]
    assert decoded["provenance"]["status"] == "DERIVED"
    assert decoded["provenance"]["derived_row_kind"] == "expected_funding_schedule"


@pytest.mark.parametrize(
    ("availability", "expected_reason"),
    [("unavailable", "source_unavailable"), ("unknown", "source_availability_unknown")],
)
def test_registered_source_decoder_fails_closed_for_unavailable_or_unknown_source(
    availability, expected_reason
):
    decoded = _decode_source(
        "actual_funding",
        "registered_actual_funding_events_v1",
        [{"symbol": "BTC", "time": "2025-01-01T08:00:00+00:00", "funding_rate": 0.0001}],
        availability=availability,
        symbols=["BTC"],
    )

    assert decoded["rows"] == []
    assert decoded["provenance"]["status"] == "NOT_VALIDATED"
    assert decoded["provenance"]["reason"] == expected_reason


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda args: args["mark_snapshot"].update(snapshot_sha256="f" * 64), "marks_snapshot_hash_mismatch"),
        (lambda args: args["funding_snapshot"].update(engine_input_hash="9" * 64), "funding_snapshot_engine_input_hash_mismatch"),
        (lambda args: args["mark_snapshot"]["source_artifacts"][0].update(sha256="e" * 64), "marks_source_artifact_0_not_registered"),
    ],
)
def test_registered_portfolio_evidence_marks_hash_or_source_mismatch_non_comparable(mutate, expected_reason):
    args = _fixture()
    mutate(args)
    # Recompute the source snapshot hash only for the source-ref case. A wrong
    # source registration remains independently detectable after rehashing.
    if expected_reason.endswith("not_registered"):
        snapshot = args["mark_snapshot"]
        snapshot["snapshot_sha256"] = _digest(
            {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
        )

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["status"] == "NON_COMPARABLE"
    assert expected_reason in evidence["coverage_defects"]
    assert evidence["replay_status"] == "NOT_VALIDATED"


def test_registered_portfolio_evidence_marks_incomplete_clock_coverage():
    args = _fixture()
    args["mark_snapshot"]["rows"].pop(1)
    args["mark_snapshot"]["snapshot_sha256"] = _digest(
        {key: value for key, value in args["mark_snapshot"].items() if key != "snapshot_sha256"}
    )

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["status"] == "NON_COMPARABLE"
    coverage = evidence["snapshots"]["marks"]["coverage"]
    assert coverage["expected_rows"] == 3
    assert coverage["observed_rows"] == 2
    assert coverage["missing_rows"] == 1
    assert coverage["first_missing"] == {
        "symbol": "BTC",
        "time": "2025-01-01T01:00:00+00:00",
    }


def test_registered_portfolio_evidence_enumerates_absent_sized_fill_contract():
    args = _fixture()

    evidence = build_registered_portfolio_execution_evidence(**args)

    missing = evidence["sizing_stop_cost_maintenance_funding_contract"]["missing_fields"]
    assert "ledger.trade[trade-1].quantity" in missing
    assert "ledger.trade[trade-1].leverage" in missing
    assert "ledger.trade[trade-1].stop_price" in missing
    assert "ledger.trade[trade-1].entry_fee_usd" in missing
    assert "plan.execution.exchange_liquidation_model" in missing
    assert "plan.execution.depth_capacity_source" in missing
    assert "execution.actual_cash_timed_funding_events_artifact" in missing
    assert evidence["status"] == "NON_COMPARABLE"
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert evidence["replay_status"] != "PASS"
    assert any(
        "portfolio_risk_limits:complete_registered_contract_required" in reason
        for reason in evidence["replay"]["reasons"]
    )


def _rehash_snapshot(snapshot):
    snapshot["snapshot_sha256"] = _digest(
        {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
    )


def _replayable_args():
    args = _fixture()
    plan = args["plan"]
    plan["scope"]["symbols"] = ["BTC", "ETH"]
    schedule_ref = plan["inputs"][1]
    plan["execution"]["portfolio_initial_equity_usd"] = 1000.0
    plan["execution"]["portfolio_risk_limits"] = {
        "model": "explicit_cross_margin_maintenance_rates_v1",
        "maintenance_rates": {"BTC": 0.005, "ETH": 0.005},
        "max_drawdown_pct": 20.0,
        "max_margin_pct": 85.0,
        "max_maintenance_utilization_pct": 10.0,
        "max_gross_exposure_pct": 200.0,
        "global_risk_pct": 50.0,
        "symbol_risk_pct": 50.0,
        "direction_risk_pct": 50.0,
        "max_funding_debit_pct": 2.0,
        "expected_funding_schedule_artifact": {
            "path": schedule_ref["path"],
            "sha256": schedule_ref["sha256"],
        },
    }
    common = {key: args["ledger"][key] for key in (
        "experiment_id", "trial_id", "receipt_hash", "parameter_hash",
        "candidate_id", "candidate_version", "strategy_identity_hash",
    )}
    times = [
        "2025-01-01T00:00:00+00:00",
        "2025-01-01T01:00:00+00:00",
        "2025-01-01T02:00:00+00:00",
    ]
    args["ledger"] = {
        "artifact_kind": "registered_long_trade_ledger",
        "schema_version": "registered_long_trade_ledger_v1",
        **common,
        "rows": [
            {
                "trade_id": "btc-long", "candidate_id": common["candidate_id"],
                "symbol": "BTC", "side": "LONG", "entry_time": times[0],
                "exit_time": times[2], "entry_price": 100.0, "exit_price": 105.0,
                "quantity": 1.0, "leverage": 1.0, "stop_price": 80.0,
                "entry_fee_usd": 1.0, "exit_fee_usd": 0.5,
                "close_cost_reserve_usd": 2.0,
            },
            {
                "trade_id": "eth-short", "candidate_id": common["candidate_id"],
                "symbol": "ETH", "side": "SHORT", "entry_time": times[0],
                "exit_time": times[2], "entry_price": 100.0, "exit_price": 100.0,
                "quantity": 1.0, "leverage": 4.0, "stop_price": 120.0,
                "entry_fee_usd": 1.0, "exit_fee_usd": 0.5,
                "close_cost_reserve_usd": 2.0,
            },
        ],
    }
    args["ledger"]["ledger_hash"] = _digest(args["ledger"])
    _sync_execution_trade_fills(args)
    _refresh_registered_artifact_refs(args)
    source = [{"path": plan["inputs"][0]["path"], "sha256": plan["inputs"][0]["sha256"]}]
    args["mark_snapshot"]["rows"] = [
        {"symbol": symbol, "time": stamp, "mark_price": price}
        for symbol, prices in (("BTC", [100.0, 110.0, 105.0]), ("ETH", [100.0, 95.0, 100.0]))
        for stamp, price in zip(times, prices, strict=True)
    ]
    args["mark_snapshot"]["source_artifacts"] = source
    _rehash_snapshot(args["mark_snapshot"])
    funding_rows = [
        {"symbol": "BTC", "time": times[1], "funding_rate": 0.01},
        {"symbol": "ETH", "time": times[1], "funding_rate": -0.01},
    ]
    for key in ("funding_snapshot", "expected_funding_schedule"):
        args[key]["rows"] = copy.deepcopy(funding_rows)
        _rehash_snapshot(args[key])
    return args


def _bind_replayable_snapshots_to_exact_registered_bytes(args):
    """Build the positive provenance path from plan-pinned JSON source bytes."""
    specs = [
        (
            "marks",
            "data/registered/marks.json",
            "data",
            "ohlcv_1h",
            "mark_price",
            "registered_mark_price_rows_v1",
            [
                {"symbol": symbol, "time": stamp, "mark_price": price}
                for stamp, btc, eth in (
                    ("2025-01-01T00:00:00+00:00", 100.0, 100.0),
                    ("2025-01-01T01:00:00+00:00", 110.0, 95.0),
                    ("2025-01-01T02:00:00+00:00", 105.0, 100.0),
                )
                for symbol, price in (("BTC", btc), ("ETH", eth))
            ],
        ),
        (
            "funding",
            "data/registered/actual_funding.json",
            "context",
            "actual_funding",
            "actual_funding",
            "registered_actual_funding_events_v1",
            [
                {"symbol": "BTC", "time": "2025-01-01T01:00:00+00:00", "funding_rate": 0.01},
                {"symbol": "ETH", "time": "2025-01-01T01:00:00+00:00", "funding_rate": -0.01},
            ],
        ),
        (
            "expected_funding_schedule",
            "data/registered/expected_funding.json",
            "context",
            "expected_funding_schedule",
            "expected_funding_schedule",
            "registered_expected_funding_schedule_rows_v1",
            [
                {"symbol": "BTC", "time": "2025-01-01T01:00:00+00:00", "funding_rate": 0.01},
                {"symbol": "ETH", "time": "2025-01-01T01:00:00+00:00", "funding_rate": -0.01},
            ],
        ),
    ]
    source_bytes = {}
    refs = {}
    for label, path, role, input_kind, source_kind, source_schema, rows in specs:
        raw = json.dumps(
            {"schema_version": source_schema, "rows": rows},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        ref = {
            "path": path,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "role": role,
            "input_kind": input_kind,
            "portfolio_source_kind": source_kind,
            "portfolio_source_schema": source_schema,
            "portfolio_source_availability": "available",
        }
        refs[label] = {"path": path, "sha256": ref["sha256"]}
        source_bytes[(path, ref["sha256"])] = raw
        snapshot_key = {
            "marks": "mark_snapshot",
            "funding": "funding_snapshot",
            "expected_funding_schedule": "expected_funding_schedule",
        }[label]
        snapshot = args[snapshot_key]
        snapshot["rows"] = rows
        snapshot["source_artifacts"] = [refs[label]]
        _rehash_snapshot(snapshot)

    args["plan"]["inputs"] = [
        {
            "path": path,
            "sha256": digest,
            "role": role,
            "input_kind": input_kind,
            "portfolio_source_kind": source_kind,
            "portfolio_source_schema": source_schema,
            "portfolio_source_availability": "available",
        }
        for _label, path, role, input_kind, source_kind, source_schema, _rows in specs
        for digest in [refs[_label]["sha256"]]
    ]
    args["plan"]["execution"]["portfolio_risk_limits"][
        "expected_funding_schedule_artifact"
    ] = refs["expected_funding_schedule"]
    args["registered_source_bytes"] = source_bytes
    _refresh_registered_artifact_refs(args)
    return args


def _register_execution_payload(args, *, path, kind, schema, rows):
    payload = {"schema_version": schema, "rows": rows}
    reference = {"path": path, "sha256": _artifact_payload_sha256(payload)}
    args["plan"]["inputs"].append({
        **reference,
        "role": "context",
        "input_kind": kind,
        "economic_input_kind": kind,
        "economic_input_schema": schema,
        "economic_input_availability": "available",
    })
    envelope = {**reference, "schema_version": schema, "rows": rows}
    if kind == "depth_capacity":
        args["plan"]["execution"]["depth_capacity_source"] = reference
        args["execution"]["depth_capacity_artifact"] = envelope
    else:
        args["execution"]["actual_cash_timed_funding_events_artifact"] = reference
        args["execution"]["actual_cash_timed_funding_events_payload"] = envelope
    return reference


def _cash_event_rows(args):
    positions = args["ledger"]["rows"]
    rates = {
        (row["symbol"], row["time"]): row["funding_rate"]
        for row in args["funding_snapshot"]["rows"]
    }
    marks = {
        (row["symbol"], row["time"]): row["mark_price"]
        for row in args["mark_snapshot"]["rows"]
    }
    events = []
    for position in positions:
        direction = 1.0 if position["side"] == "LONG" else -1.0
        for (symbol, stamp), rate in rates.items():
            if symbol == position["symbol"] and position["entry_time"] < stamp <= position["exit_time"]:
                events.append({
                    "trade_id": position["trade_id"], "symbol": symbol,
                    "time": stamp,
                    "cash_delta_usd": -direction * position["quantity"] * marks[(symbol, stamp)] * rate,
                })
    return sorted(events, key=lambda row: (row["time"], row["trade_id"], row["symbol"]))


def _replace_snapshot_source_rows(args, label, rows):
    snapshot_key = {
        "marks": "mark_snapshot",
        "funding": "funding_snapshot",
        "expected_funding_schedule": "expected_funding_schedule",
    }[label]
    snapshot = args[snapshot_key]
    old_ref = snapshot["source_artifacts"][0]
    plan_input = next(
        item for item in args["plan"]["inputs"]
        if item["path"] == old_ref["path"] and item["sha256"] == old_ref["sha256"]
    )
    schema = plan_input["portfolio_source_schema"]
    raw = json.dumps(
        {"schema_version": schema, "rows": rows}, ensure_ascii=False,
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    new_ref = {"path": old_ref["path"], "sha256": hashlib.sha256(raw).hexdigest()}
    plan_input["sha256"] = new_ref["sha256"]
    snapshot["source_artifacts"] = [new_ref]
    snapshot["rows"] = copy.deepcopy(rows)
    _rehash_snapshot(snapshot)
    source_bytes = args["registered_source_bytes"]
    source_bytes.pop((old_ref["path"], old_ref["sha256"]))
    source_bytes[(new_ref["path"], new_ref["sha256"])] = raw
    if label == "expected_funding_schedule":
        args["plan"]["execution"]["portfolio_risk_limits"][
            "expected_funding_schedule_artifact"
        ] = new_ref
    _refresh_registered_artifact_refs(args)


def _rehash_execution_economic_input(args, *, kind, rows):
    execution = args["execution"]
    if kind == "depth_capacity":
        path = execution["depth_capacity_artifact"]["path"]
        schema = "registered_depth_capacity_rows_v1"
    else:
        path = execution["actual_cash_timed_funding_events_payload"]["path"]
        schema = "registered_actual_cash_timed_funding_events_v1"
    args["plan"]["inputs"] = [
        item for item in args["plan"]["inputs"]
        if not (item.get("economic_input_kind") == kind and item.get("path") == path)
    ]
    _register_execution_payload(args, path=path, kind=kind, schema=schema, rows=rows)
    _refresh_registered_artifact_refs(args)


def _economic_replay_args():
    args = _bind_replayable_snapshots_to_exact_registered_bytes(_replayable_args())
    execution_plan = args["plan"]["execution"]
    execution_plan["sizing_policy"] = {
        "model": "shared_wallet_stop_risk_sizing_v1",
        "risk_per_trade_pct": 2.0,
        "max_notional_pct_equity": 20.0,
        "quantity_step_by_symbol": {"BTC": 0.001, "ETH": 0.001},
    }
    execution_plan["leverage_policy"] = {
        "model": "fixed_by_symbol_v1", "leverage_by_symbol": {"BTC": 1.0, "ETH": 4.0},
    }
    execution_plan["cost_policy"] = {
        "model": "notional_basis_points_v1", "entry_fee_bps": 100.0,
        "exit_fee_bps": 50.0, "close_cost_reserve_bps": 200.0,
    }
    execution_plan["stop_model"] = {"model": "mark_cross_hard_fail_no_synthetic_fill_v1"}
    execution_plan["exchange_liquidation_model"] = {
        "model": "cross_margin_liquidation_stress_v1",
        "liquidation_fee_bps": 50.0, "liquidation_slippage_bps": 50.0,
    }
    execution_plan["market_impact_model"] = {
        "model": "linear_depth_participation_v1", "max_participation_pct": 10.0,
        "impact_bps_per_1pct": 1.0, "max_impact_bps": 25.0,
    }
    # Same-clock entries are processed in trade_id order. The second size uses
    # wallet equity after the first fill's fee and modeled impact.
    args["ledger"]["rows"][1]["quantity"] = 0.998
    for row in args["ledger"]["rows"]:
        row["entry_fee_usd"] = row["quantity"] * row["entry_price"] * 100.0 / 10000.0
        row["exit_fee_usd"] = row["quantity"] * row["exit_price"] * 50.0 / 10000.0
        row["close_cost_reserve_usd"] = row["quantity"] * row["entry_price"] * 200.0 / 10000.0
    args["ledger"].pop("ledger_hash")
    args["ledger"]["ledger_hash"] = _digest(args["ledger"])
    times = [
        "2025-01-01T00:00:00+00:00", "2025-01-01T01:00:00+00:00",
        "2025-01-01T02:00:00+00:00",
    ]
    depth_rows = [
        {"symbol": symbol, "time": stamp, "bid_capacity_usd": 10000.0, "ask_capacity_usd": 10000.0}
        for stamp in times for symbol in ("BTC", "ETH")
    ]
    _register_execution_payload(
        args, path="data/registered/depth.json", kind="depth_capacity",
        schema="registered_depth_capacity_rows_v1", rows=depth_rows,
    )
    _register_execution_payload(
        args, path="data/registered/cash_funding.json", kind="actual_cash_timed_funding",
        schema="registered_actual_cash_timed_funding_events_v1", rows=_cash_event_rows(args),
    )
    _refresh_registered_artifact_refs(args)
    return args


def test_registered_portfolio_with_unverified_snapshot_rows_emits_no_economics():
    args = _replayable_args()

    evidence = build_registered_portfolio_execution_evidence(**args)

    replay = evidence["replay"]
    assert evidence["status"] == "NON_COMPARABLE"
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert replay["status"] == "NOT_VALIDATED"
    assert "final_equity_usd" not in replay
    assert evidence["snapshots"]["marks"]["row_count"] == 6
    assert evidence["snapshots"]["marks"]["source_artifacts"] == [
        {
            "path": args["plan"]["inputs"][0]["path"],
            "sha256": args["plan"]["inputs"][0]["sha256"],
        }
    ]
    assert "snapshot_rows_not_derived_from_verified_registered_source_bytes" in replay["reasons"]
    assert evidence["snapshot_row_provenance"]["status"] == "NOT_VALIDATED"
    assert "PASS" not in json.dumps(replay)


def test_registered_portfolio_snapshot_provenance_requires_and_accepts_exact_pinned_bytes():
    args = _bind_replayable_snapshots_to_exact_registered_bytes(_replayable_args())

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["snapshot_row_provenance"]["status"] == "PASS"
    assert evidence["snapshot_row_provenance"]["verified_from_registered_source_bytes"] is True
    assert {
        key: item["status"]
        for key, item in evidence["snapshot_row_provenance"]["snapshots"].items()
    } == {
        "marks": "PASS",
        "funding": "PASS",
        "expected_funding_schedule": "PASS",
    }
    # Provenance success is not an economic/shadow acceptance.
    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "plan.execution.sizing_policy:complete_registered_contract_required" in evidence["replay"]["reasons"]


def test_registered_portfolio_snapshot_rows_cannot_diverge_from_pinned_bytes():
    args = _bind_replayable_snapshots_to_exact_registered_bytes(_replayable_args())
    args["mark_snapshot"]["rows"][2]["mark_price"] = 999.0
    _rehash_snapshot(args["mark_snapshot"])

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["snapshot_row_provenance"]["status"] == "NOT_VALIDATED"
    assert evidence["snapshot_row_provenance"]["snapshots"]["marks"]["status"] == "NOT_VALIDATED"
    assert "snapshot_rows_not_derived_from_verified_registered_source_bytes" in evidence["replay"]["reasons"]
    assert evidence["replay_status"] == "NOT_VALIDATED"


def test_registered_portfolio_replay_missing_mark_stays_not_validated():
    args = _replayable_args()
    args["mark_snapshot"]["rows"].pop()
    _rehash_snapshot(args["mark_snapshot"])

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "marks_snapshot_incomplete_or_extra_clock_coverage" in evidence["replay"]["reasons"]
    assert "mark_path" not in evidence["replay"]
    assert evidence["replay"]["status"] == "NOT_VALIDATED"


def test_raw_portfolio_replay_requires_explicit_comparable_snapshot_evidence():
    args = _replayable_args()

    replay = replay_registered_portfolio(
        args["plan"],
        args["ledger"],
        args["mark_snapshot"]["rows"],
        args["funding_snapshot"]["rows"],
        args["expected_funding_schedule"]["rows"],
    )

    assert replay["replay_status"] == "NOT_VALIDATED"
    assert "mark_path" not in replay
    assert "registered_mark_funding_snapshots:incomplete_or_non_comparable" in replay["reasons"]


def test_unverified_snapshot_rows_prevent_leverage_and_stop_economic_assessment():
    args = _replayable_args()
    args["ledger"]["rows"][0]["leverage"] = 0.0
    args["ledger"].pop("ledger_hash")
    args["ledger"]["ledger_hash"] = _digest(args["ledger"])
    _refresh_registered_artifact_refs(args)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "final_equity_usd" not in evidence["replay"]
    assert "snapshot_rows_not_derived_from_verified_registered_source_bytes" in evidence["replay"]["reasons"]

    args = _replayable_args()
    args["mark_snapshot"]["rows"] = [
        dict(row, mark_price=70.0) if row["symbol"] == "BTC" and row["time"].endswith("01:00:00+00:00") else row
        for row in args["mark_snapshot"]["rows"]
    ]
    _rehash_snapshot(args["mark_snapshot"])
    evidence = build_registered_portfolio_execution_evidence(**args)

    replay = evidence["replay"]
    assert replay["replay_status"] == "NOT_VALIDATED"
    assert "violations" not in replay
    assert "final_equity_usd" not in replay
    assert "PASS" not in json.dumps(replay)


def test_registered_portfolio_evidence_rejects_execution_hash_tampering():
    args = _fixture()
    args["execution"]["decision_trace_hash"] = "8" * 64

    with pytest.raises(ValueError, match="execution hash is invalid"):
        build_registered_portfolio_execution_evidence(**args)


def test_registered_portfolio_evidence_rejects_artifact_reference_content_mismatch():
    args = _fixture()
    args["ledger"]["rows"][0]["size"] = 2.0
    args["ledger"].pop("ledger_hash")
    args["ledger"]["ledger_hash"] = _digest(args["ledger"])

    with pytest.raises(ValueError, match="ledger reference content hash mismatch"):
        build_registered_portfolio_execution_evidence(**args)


def _refresh_economic_ledger(args):
    rows = args["ledger"]["rows"]
    for row in rows:
        row["entry_fee_usd"] = row["quantity"] * row["entry_price"] / 100.0
        row["exit_fee_usd"] = row["quantity"] * row["exit_price"] / 200.0
        row["close_cost_reserve_usd"] = row["quantity"] * row["entry_price"] / 50.0
    args["ledger"].pop("ledger_hash", None)
    args["ledger"]["ledger_hash"] = _digest(args["ledger"])
    _rehash_execution_economic_input(
        args, kind="actual_cash_timed_funding", rows=_cash_event_rows(args),
    )


def test_rehashed_execution_fill_cannot_disagree_with_the_replay_ledger():
    args = _economic_replay_args()
    args["execution"]["engine_trades"][0]["exit_price"] = 500.0
    # Recompute every dependent execution/artifact hash: hashes alone must not
    # let the altered engine fill disagree with the independently bound ledger.
    _refresh_registered_artifact_refs(args)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["execution_ledger_fill_binding"]["status"] == "NOT_VALIDATED"
    assert "ledger.trade[btc-long]:differs_from_execution.engine_trades" in evidence["execution_ledger_fill_binding"]["reasons"]
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "final_equity_usd" not in evidence["replay"]


def test_rehashed_ledger_fill_cannot_disagree_with_the_execution_engine_output():
    args = _economic_replay_args()
    args["ledger"]["rows"][0]["exit_price"] = 500.0
    _refresh_economic_ledger(args)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["execution_ledger_fill_binding"]["status"] == "NOT_VALIDATED"
    assert "ledger.trade[btc-long]:differs_from_execution.engine_trades" in evidence["execution_ledger_fill_binding"]["reasons"]
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "final_equity_usd" not in evidence["replay"]


def test_complete_registered_common_wallet_replay_can_pass():
    args = _economic_replay_args()

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["status"] == "PASS"
    assert evidence["replay_status"] == "PASS"
    replay = evidence["replay"]
    assert replay["status"] == "PASS"
    assert replay["unresolved_dimensions"] == []
    overlap = next(
        row for row in replay["event_path"]
        if row["time"] == "2025-01-01T01:00:00+00:00" and row["stage"] == "pre_exit"
    )
    assert overlap["open_positions"] == 2
    assert {row["symbol"] for row in overlap["position_marks"]} == {"BTC", "ETH"}
    assert overlap["equity"] == pytest.approx(
        overlap["wallet"] + overlap["unrealized_pnl_usd"]
    )
    assert overlap["margin"] == pytest.approx(110.0 + 95.0 * 0.998 / 4.0)
    assert replay["funding_cash_delta_usd"] == pytest.approx(-1.1 - 0.9481)
    assert replay["market_impact_cost_usd"] > 0.0
    assert evidence["economic_input_provenance"]["status"] == "PASS"
    assert evidence["sizing_stop_cost_maintenance_funding_contract"]["missing_fields"] == []
    assert "not strategy quality" in replay["warnings"][0]


def test_cash_timed_funding_must_match_the_expected_settlement_clock():
    args = _economic_replay_args()
    event_rows = copy.deepcopy(
        args["execution"]["actual_cash_timed_funding_events_payload"]["rows"]
    )
    event_rows[0]["time"] = "2025-01-01T02:00:00+00:00"
    event_rows.sort(key=lambda row: (row["time"], row["trade_id"], row["symbol"]))
    _rehash_execution_economic_input(
        args, kind="actual_cash_timed_funding", rows=event_rows,
    )

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "actual_cash_funding:coverage_differs_from_expected_schedule" in evidence["replay"]["reasons"]
    assert "final_equity_usd" not in evidence["replay"]


def test_invented_ledger_quantity_is_rejected_after_cash_events_are_reconciled():
    args = _economic_replay_args()
    args["ledger"]["rows"][0]["quantity"] = 1.1
    _refresh_economic_ledger(args)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert any(
        reason.startswith("ledger.trade[btc-long].quantity:does_not_match_registered_shared_wallet_sizing")
        for reason in evidence["replay"]["reasons"]
    )
    assert "final_equity_usd" not in evidence["replay"]


def test_depth_capacity_breach_fails_the_economic_replay():
    args = _economic_replay_args()
    depth_rows = copy.deepcopy(args["execution"]["depth_capacity_artifact"]["rows"])
    target = next(
        row for row in depth_rows
        if row["symbol"] == "BTC" and row["time"] == "2025-01-01T02:00:00+00:00"
    )
    target["bid_capacity_usd"] = 100.0
    _rehash_execution_economic_input(args, kind="depth_capacity", rows=depth_rows)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "FAIL"
    assert any(
        "DEPTH_CAPACITY_LIMIT_BREACH" in violation["reasons"]
        for violation in evidence["replay"]["violations"]
    )
    assert evidence["status"] == "FAIL"


def test_rehashed_execution_cannot_rewrite_a_plan_pinned_capacity_source():
    args = _economic_replay_args()
    args["execution"]["depth_capacity_artifact"]["rows"][0]["ask_capacity_usd"] = 1.0
    _refresh_registered_artifact_refs(args)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "execution.depth_capacity_artifact:registered_payload_hash_mismatch" in evidence["replay"]["reasons"]
    assert "final_equity_usd" not in evidence["replay"]


def test_liquidation_stress_is_computed_from_the_aggregate_wallet():
    args = _economic_replay_args()
    execution_plan = args["plan"]["execution"]
    execution_plan["sizing_policy"]["risk_per_trade_pct"] = 100.0
    execution_plan["sizing_policy"]["max_notional_pct_equity"] = 100.0
    execution_plan["exchange_liquidation_model"]["liquidation_fee_bps"] = 1000.0
    execution_plan["exchange_liquidation_model"]["liquidation_slippage_bps"] = 1000.0
    args["ledger"]["rows"][0]["stop_price"] = 0.1
    args["ledger"]["rows"][0]["quantity"] = 10.0
    # At the first entry BTC uses the full 100% notional sizing cap. ETH then
    # sizes from the same wallet after BTC entry fee and depth impact.
    args["ledger"]["rows"][1]["quantity"] = 9.89
    _refresh_economic_ledger(args)
    mark_rows = copy.deepcopy(args["mark_snapshot"]["rows"])
    for row in mark_rows:
        if row["symbol"] == "BTC" and row["time"] == "2025-01-01T01:00:00+00:00":
            row["mark_price"] = 0.001
    _replace_snapshot_source_rows(args, "marks", mark_rows)
    _rehash_execution_economic_input(
        args, kind="actual_cash_timed_funding", rows=_cash_event_rows(args),
    )

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "FAIL"
    assert evidence["replay"]["liquidation_stress"]
    assert any(
        "EXCHANGE_LIQUIDATION_STRESS_BREACH" in violation["reasons"]
        for violation in evidence["replay"]["violations"]
    )


def test_entry_only_liquidation_stress_breach_is_checked_before_later_recovery():
    args = _economic_replay_args()
    execution_plan = args["plan"]["execution"]
    execution_plan["sizing_policy"]["risk_per_trade_pct"] = 100.0
    execution_plan["sizing_policy"]["max_notional_pct_equity"] = 500.0
    execution_plan["leverage_policy"]["leverage_by_symbol"] = {"BTC": 10.0, "ETH": 100.0}
    execution_plan["market_impact_model"].update({
        "max_participation_pct": 100.0,
        "impact_bps_per_1pct": 0.0,
        "max_impact_bps": 0.0,
    })
    execution_plan["exchange_liquidation_model"].update({
        "liquidation_fee_bps": 1000.0,
        "liquidation_slippage_bps": 1000.0,
    })
    limits = execution_plan["portfolio_risk_limits"]
    limits.update({
        "max_drawdown_pct": 100.0,
        "max_margin_pct": 100.0,
        "max_maintenance_utilization_pct": 90.0,
        "max_gross_exposure_pct": 5000.0,
        "global_risk_pct": 100.0,
        "symbol_risk_pct": 100.0,
        "direction_risk_pct": 100.0,
    })
    btc, eth = args["ledger"]["rows"]
    btc.update({"quantity": 50.0, "leverage": 10.0, "stop_price": 99.0, "exit_price": 200.0})
    eth.update({"quantity": 47.5, "leverage": 100.0, "stop_price": 101.0, "exit_price": 50.0})

    mark_rows = copy.deepcopy(args["mark_snapshot"]["rows"])
    for row in mark_rows:
        if row["time"] in {"2025-01-01T01:00:00+00:00", "2025-01-01T02:00:00+00:00"}:
            row["mark_price"] = 200.0 if row["symbol"] == "BTC" else 50.0
    _replace_snapshot_source_rows(args, "marks", mark_rows)
    for label in ("funding", "expected_funding_schedule"):
        zero_funding = [
            dict(row, funding_rate=0.0)
            for row in args["funding_snapshot" if label == "funding" else "expected_funding_schedule"]["rows"]
        ]
        _replace_snapshot_source_rows(args, label, zero_funding)
    _refresh_economic_ledger(args)
    _sync_execution_trade_fills(args)
    _refresh_registered_artifact_refs(args)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "FAIL", evidence["replay"]
    stress_events = evidence["replay"]["liquidation_stress"]
    assert stress_events
    assert {event["evaluation_stage"] for event in stress_events} == {"post_entry"}
    assert {event["time"] for event in stress_events} == {"2025-01-01T00:00:00+00:00"}
    assert any(
        "EXCHANGE_LIQUIDATION_STRESS_BREACH" in violation["reasons"]
        and violation.get("evaluation_stage") == "post_entry"
        for violation in evidence["replay"]["violations"]
    )


def test_missing_mark_from_exact_source_bytes_blocks_economic_replay():
    args = _economic_replay_args()
    rows = [
        row for row in args["mark_snapshot"]["rows"]
        if not (row["symbol"] == "BTC" and row["time"] == "2025-01-01T01:00:00+00:00")
    ]
    _replace_snapshot_source_rows(args, "marks", rows)

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["snapshot_row_provenance"]["status"] == "PASS"
    assert evidence["replay_status"] == "NOT_VALIDATED"
    assert "marks_snapshot_incomplete_or_extra_clock_coverage" in evidence["replay"]["reasons"]
    assert evidence["status"] == "NON_COMPARABLE"


def test_max_drawdown_limit_is_checked_on_the_synchronized_path():
    args = _economic_replay_args()
    args["plan"]["execution"]["portfolio_risk_limits"]["max_drawdown_pct"] = 0.05

    evidence = build_registered_portfolio_execution_evidence(**args)

    assert evidence["replay_status"] == "FAIL"
    assert evidence["replay"]["max_drawdown_pct"] > 0.05
    assert any(
        "DRAWDOWN_LIMIT_BREACH" in violation["reasons"]
        for violation in evidence["replay"]["violations"]
    )


def _write_json_artifact(root: Path, relative: str, payload):
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}


def _governance_fixture(root: Path):
    args = _fixture()
    plan, receipt = args["plan"], args["receipt"]
    parent = (
        Path("analysis/research_protocol/trial_results_v2")
        / plan["experiment_id"]
        / receipt["receipt_hash"]
    )
    ledger_ref = _write_json_artifact(root, (parent / "ledger.json").as_posix(), args["ledger"])
    execution = args["execution"]
    execution["ledger_artifact"] = ledger_ref
    execution.pop("execution_hash")
    execution["execution_hash"] = _digest(execution)
    execution_ref = _write_json_artifact(
        root, (parent / "execution.json").as_posix(), execution
    )
    trace_ref = _write_json_artifact(root, (parent / "decision_trace.json").as_posix(), {})
    evidence = build_registered_portfolio_execution_evidence(
        plan,
        receipt,
        execution,
        args["ledger"],
        execution_artifact_ref=execution_ref,
        ledger_artifact_ref=ledger_ref,
    )
    diagnostic_ref = _write_json_artifact(
        root, (parent / "portfolio_diagnostic.json").as_posix(), evidence
    )
    result = {
        "execution_artifacts": {
            "execution": execution_ref,
            "decision_trace": trace_ref,
            "ledger": ledger_ref,
            "portfolio_diagnostic": diagnostic_ref,
        }
    }
    return result, receipt, plan, evidence


def test_governance_recomputes_exact_identity_and_execution_hash_binding(tmp_path):
    result, receipt, plan, expected = _governance_fixture(tmp_path)

    gov._validate_registered_portfolio_diagnostic(tmp_path, result, receipt, plan)

    published = gov._read_verified_json(
        tmp_path, result["execution_artifacts"]["portfolio_diagnostic"]
    )
    assert published == expected
    assert published["identity"] == {
        "experiment_id": plan["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": IDENTITY_HASH,
    }
    assert published["execution_binding"]["execution_hash"] == expected["execution_binding"]["execution_hash"]
    assert published["execution_binding"]["execution_artifact"] == result["execution_artifacts"]["execution"]


def test_portfolio_publisher_and_governance_rebuild_registered_snapshot_bytes(tmp_path):
    args = _bind_replayable_snapshots_to_exact_registered_bytes(_replayable_args())
    plan, receipt = args["plan"], args["receipt"]
    for (relative, _sha256), raw in args["registered_source_bytes"].items():
        source_path = tmp_path / relative
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(raw)

    ledger_ref = _write_json_artifact(tmp_path, "ledger.json", args["ledger"])
    execution = args["execution"]
    execution["ledger_artifact"] = ledger_ref
    execution["portfolio_diagnostic_snapshots"] = {
        "marks": args["mark_snapshot"],
        "funding": args["funding_snapshot"],
        "expected_funding_schedule": args["expected_funding_schedule"],
    }
    execution.pop("execution_hash")
    execution["execution_hash"] = _digest(execution)
    execution_ref = _write_json_artifact(tmp_path, "execution.json", execution)
    registration = {"plan": plan}
    diagnostic_ref = runner._publish_portfolio_diagnostic(
        tmp_path, registration, receipt, execution_ref, ledger_ref
    )
    parent = Path(runner._result_relative_path(registration, receipt)).parent
    trace_ref = _write_json_artifact(tmp_path, (parent / "decision_trace.json").as_posix(), {})
    result = {"execution_artifacts": {
        "execution": execution_ref,
        "decision_trace": trace_ref,
        "ledger": ledger_ref,
        "portfolio_diagnostic": diagnostic_ref,
    }}

    gov._validate_registered_portfolio_diagnostic(tmp_path, result, receipt, plan)

    published = gov._read_verified_json(tmp_path, diagnostic_ref)
    assert published["snapshot_row_provenance"]["status"] == "PASS"
    assert set(published["snapshot_row_provenance"]["snapshots"]) == {
        "marks", "funding", "expected_funding_schedule",
    }


def test_governance_recomputes_complete_economic_replay_from_bound_execution(tmp_path):
    args = _economic_replay_args()
    plan, receipt, execution = args["plan"], args["receipt"], args["execution"]
    for (relative, _sha256), raw in args["registered_source_bytes"].items():
        source_path = tmp_path / relative
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(raw)
    ledger_ref = _write_json_artifact(tmp_path, "ledger.json", args["ledger"])
    execution["ledger_artifact"] = ledger_ref
    execution["portfolio_diagnostic_snapshots"] = {
        "marks": args["mark_snapshot"],
        "funding": args["funding_snapshot"],
        "expected_funding_schedule": args["expected_funding_schedule"],
    }
    execution.pop("execution_hash", None)
    execution["execution_hash"] = _digest(execution)
    execution_ref = _write_json_artifact(tmp_path, "execution.json", execution)
    diagnostic_ref = runner._publish_portfolio_diagnostic(
        tmp_path, {"plan": plan}, receipt, execution_ref, ledger_ref,
    )
    trace_ref = _write_json_artifact(tmp_path, "decision_trace.json", {})
    result = {"execution_artifacts": {
        "execution": execution_ref,
        "decision_trace": trace_ref,
        "ledger": ledger_ref,
        "portfolio_diagnostic": diagnostic_ref,
    }}

    gov._validate_registered_portfolio_diagnostic(tmp_path, result, receipt, plan)

    published = gov._read_verified_json(tmp_path, diagnostic_ref)
    assert published["status"] == "PASS"
    assert published["replay_status"] == "PASS"
    assert published["replay"]["economic_input_artifacts"]["depth_capacity"] == plan[
        "execution"
    ]["depth_capacity_source"]


def test_governance_rejects_rehashed_portfolio_diagnostic_tampering(tmp_path):
    result, receipt, plan, evidence = _governance_fixture(tmp_path)
    tampered = copy.deepcopy(evidence)
    tampered["identity"]["strategy_identity_hash"] = "9" * 64
    tampered["evidence_hash"] = _digest(
        {key: value for key, value in tampered.items() if key != "evidence_hash"}
    )
    diagnostic_ref = result["execution_artifacts"]["portfolio_diagnostic"]
    result["execution_artifacts"]["portfolio_diagnostic"] = _write_json_artifact(
        tmp_path, diagnostic_ref["path"], tampered
    )

    with pytest.raises(ValueError, match="differs from recomputed evidence"):
        gov._validate_registered_portfolio_diagnostic(tmp_path, result, receipt, plan)


def test_governance_rejects_portfolio_diagnostic_byte_tampering(tmp_path):
    result, receipt, plan, _ = _governance_fixture(tmp_path)
    diagnostic_ref = result["execution_artifacts"]["portfolio_diagnostic"]
    path = tmp_path / diagnostic_ref["path"]
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(ArtifactIntegrityError):
        gov._validate_registered_portfolio_diagnostic(tmp_path, result, receipt, plan)
