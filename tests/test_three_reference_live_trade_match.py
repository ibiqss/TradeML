import json
import sqlite3
from datetime import timedelta

import pandas as pd

from analysis.strategy_factory.three_reference_live_trade_match import (
    EXPECTED_CANDIDATE_VERSION,
    FROZEN_CANDIDATES,
    _candidate_match,
    load_backtest_ledgers_from_paths,
    match_runtime_events,
    parse_runtime_event,
)


def _reference_row():
    return pd.read_parquet(
        "analysis/reports/three_reference_backtrader_20260912_v1/long_frozen_core_69k_trades.parquet"
    ).iloc[0].to_dict()


def _event(event_id, event_type, payload, **metadata):
    return parse_runtime_event(
        {
            "event_id": event_id,
            "event_type": event_type,
            "payload_json": json.dumps(payload, default=str),
            **metadata,
        }
    )


def _identity_payload(row):
    return {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": EXPECTED_CANDIDATE_VERSION,
        "symbol": "SOLUSDT",
        "side": "LONG",
        "signal_time": row["signal_time"],
        "planned_entry_time": row["entry_time"],
        "entry_time": row["entry_time"],
        "entry_price": row["entry_price"],
    }


def _synthetic_ledger(row, identity_key, *, second_row=None):
    sources = [row] + ([second_row] if second_row is not None else [])
    targets = []
    for index, source in enumerate(sources):
        target = dict(source)
        target.update(
            candidate_id="LONG_FROZEN_CORE_69K",
            symbol="SOLUSDT",
            side="LONG",
            _row_number=index,
            _identity_key=identity_key,
        )
        targets.append(target)
    return {"candidate_id": "LONG_FROZEN_CORE_69K", "rows": targets, "status": "OK"}


def test_match_uses_candidate_symbol_side_signal_and_fields():
    row = _reference_row()
    base = {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "three_reference_runtime_prepare_v1",
        "symbol": "SOL/USDT",
        "side": "LONG",
        "signal_time": row["signal_time"],
        "planned_entry_time": row["entry_time"],
        "entry_time": row["entry_time"],
        "entry_price": row["entry_price"],
    }
    entry = _event("entry-1", "research_paper_entry", {**base, "event_type": "research_paper_entry"})
    exit_event = _event(
        "exit-1",
        "research_paper_exit",
        {
            **base,
            "event_type": "research_paper_exit",
            "exit_time": row["exit_time"],
            "exit_price": row["exit_price"],
            "total_cost_bps": row["cost_bps"],
            "bars_held": row["bars_held"],
        },
    )

    report = match_runtime_events([entry, exit_event])
    candidate = report["candidates"]["LONG_FROZEN_CORE_69K"]
    assert candidate["status"] == "COMPARABLE_MATCH"
    assert candidate["counts"]["matched_rows"] == 1
    assert candidate["matches"][0]["status"] == "MATCH"


def test_incomplete_runtime_exit_cost_is_not_compared_as_zero():
    row = _reference_row()
    base = {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "three_reference_runtime_prepare_v1",
        "symbol": "SOLUSDT",
        "side": "LONG",
        "signal_time": row["signal_time"],
        "planned_entry_time": row["entry_time"],
        "entry_time": row["entry_time"],
        "entry_price": row["entry_price"],
    }
    entry = _event("entry-cost-incomplete", "research_paper_entry", base)
    exit_event = _event(
        "exit-cost-incomplete",
        "research_paper_exit",
        {
            **base,
            "event_type": "research_paper_exit",
            "exit_time": row["exit_time"],
            "exit_price": row["exit_price"],
            "cost_status": "COST_INCOMPLETE",
            # Runtime's zero aggregate is a placeholder; the side estimates
            # must remain visible without being promoted to a complete total.
            "fee_bps_round_trip": 0,
            "entry_fee_bps": 5,
            "entry_fee_status": "FALLBACK_CONSERVATIVE",
            "exit_fee_bps": 5,
            "exit_fee_status": "FALLBACK_CONSERVATIVE",
            "total_cost_bps": 0,
            "gross_return_bps": row["gross_return_bps"],
            "net_return_bps": None,
        },
    )

    assert exit_event["cost_status"] == "COST_INCOMPLETE"
    assert exit_event["entry_fee_bps"] == 5
    assert exit_event["entry_fee_status"] == "FALLBACK_CONSERVATIVE"
    assert exit_event["exit_fee_bps"] == 5
    assert exit_event["exit_fee_status"] == "FALLBACK_CONSERVATIVE"
    assert exit_event["fee_bps"] is None
    assert exit_event["total_cost_bps"] is None
    assert exit_event["net_return_bps"] is None

    report = match_runtime_events([entry, exit_event])
    comparison = report["candidates"]["LONG_FROZEN_CORE_69K"]["matches"][0]
    assert comparison["runtime_exit"]["cost_status"] == "COST_INCOMPLETE"
    assert comparison["runtime_exit"]["entry_fee_bps"] == 5
    assert comparison["runtime_exit"]["entry_fee_status"] == "FALLBACK_CONSERVATIVE"
    assert comparison["runtime_exit"]["exit_fee_bps"] == 5
    assert comparison["runtime_exit"]["exit_fee_status"] == "FALLBACK_CONSERVATIVE"
    assert comparison["fields"]["exit"]["cost"]["status"] == "MISSING"
    assert comparison["fields"]["exit"]["cost"]["actual"] is None
    assert comparison["status"] == "INCOMPLETE"


def test_recovered_entry_is_excluded_from_observed_membership():
    row = _reference_row()
    recovered = _event(
        "entry-recovered",
        "research_paper_entry",
        {
            "candidate_id": "LONG_FROZEN_CORE_69K",
            "candidate_version": "three_reference_runtime_prepare_v1",
            "symbol": "SOLUSDT",
            "side": "LONG",
            "signal_time": row["signal_time"],
            "entry_time": row["entry_time"],
            "entry_price": row["entry_price"],
            "fill_quality": "RECOVERED_ESTIMATED_FILL",
        },
    )
    report = match_runtime_events([recovered])
    candidate = report["candidates"]["LONG_FROZEN_CORE_69K"]
    assert candidate["counts"]["runtime_observed_entries"] == 0
    assert candidate["counts"]["runtime_recovered_only_entries"] == 1
    assert candidate["status"] == "NON_COMPARABLE"


def test_runtime_snapshot_reader_is_read_only(tmp_path):
    db = tmp_path / "runtime.sqlite3"
    connection = sqlite3.connect(db)
    connection.execute(
        "CREATE TABLE runtime_events (event_id TEXT, event_type TEXT, payload_json TEXT, monotonic_sequence INTEGER, event_time TEXT)"
    )
    connection.commit()
    connection.close()
    from analysis.strategy_factory.three_reference_live_trade_match import load_runtime_events

    assert load_runtime_events(db) == []
    connection = sqlite3.connect(db)
    assert connection.execute("SELECT COUNT(*) FROM runtime_events").fetchone()[0] == 0
    connection.close()


def test_runtime_parser_retains_sql_runtime_and_lifecycle_identity():
    parsed = parse_runtime_event(
        {
            "event_id": "sql-event-id",
            "runtime_id": "runtime-a",
            "run_id": "run-a",
            "lifecycle_key": "SOLUSDT::candidate-a",
            "monotonic_sequence": 37,
            "event_type": "research_paper_entry",
            "payload_json": json.dumps({
                **_identity_payload(_reference_row()),
                "event_type": "research_paper_entry",
            }, default=str),
        }
    )

    assert parsed["event_id"] == "sql-event-id"
    assert parsed["runtime_id"] == "runtime-a"
    assert parsed["run_id"] == "run-a"
    assert parsed["lifecycle_key"] == "SOLUSDT::candidate-a"
    assert parsed["monotonic_sequence"] == 37


def test_lifecycle_keys_pair_interleaved_same_identity_trades():
    row_a = _reference_row()
    row_b = dict(row_a)
    row_b["exit_time"] = pd.Timestamp(row_b["exit_time"]).to_pydatetime() + timedelta(hours=1)
    row_b["exit_price"] = float(row_b["exit_price"]) + 12.5
    row_b["cost_bps"] = float(row_b["cost_bps"]) + 7.0
    identity = _event("identity", "research_paper_entry", _identity_payload(row_a))["identity_key"]
    sql = {"runtime_id": "runtime-a"}
    entry_a = _event(
        "entry-a", "research_paper_entry",
        {**_identity_payload(row_a), "event_type": "research_paper_entry"},
        lifecycle_key="lifecycle-a", monotonic_sequence=1, **sql,
    )
    entry_b = _event(
        "entry-b", "research_paper_entry",
        {**_identity_payload(row_a), "event_type": "research_paper_entry"},
        lifecycle_key="lifecycle-b", monotonic_sequence=2, **sql,
    )
    exit_b = _event(
        "exit-b", "research_paper_exit",
        {
            **_identity_payload(row_a),
            "event_type": "research_paper_exit",
            "exit_time": row_b["exit_time"],
            "exit_price": row_b["exit_price"],
            "total_cost_bps": row_b["cost_bps"],
        },
        lifecycle_key="lifecycle-b", monotonic_sequence=3, **sql,
    )
    exit_a = _event(
        "exit-a", "research_paper_exit",
        {
            **_identity_payload(row_a),
            "event_type": "research_paper_exit",
            "exit_time": row_a["exit_time"],
            "exit_price": row_a["exit_price"],
            "total_cost_bps": row_a["cost_bps"],
        },
        lifecycle_key="lifecycle-a", monotonic_sequence=4, **sql,
    )

    report = _candidate_match(
        "LONG_FROZEN_CORE_69K",
        [entry_a, entry_b, exit_b, exit_a],
        _synthetic_ledger(row_a, identity, second_row=row_b),
    )
    by_lifecycle = {item["lifecycle_key"]: item for item in report["matches"]}

    assert by_lifecycle["lifecycle-a"]["runtime_exit_event_id"] == "exit-a"
    assert by_lifecycle["lifecycle-a"]["fields"]["exit"]["price"]["status"] == "MATCH"
    assert by_lifecycle["lifecycle-b"]["runtime_exit_event_id"] == "exit-b"
    assert by_lifecycle["lifecycle-b"]["fields"]["exit"]["price"]["status"] == "MATCH"
    assert report["counts"]["runtime_observed_entries"] == 2
    assert report["counts"]["runtime_observed_exits"] == 2


def test_cost_reconciliation_supersedes_exit_cost_without_replacing_fill_ids():
    row = _reference_row()
    base = _identity_payload(row)
    entry = _event(
        "entry-cost", "research_paper_entry", {**base, "event_type": "research_paper_entry"},
        lifecycle_key="lifecycle-cost", monotonic_sequence=1, runtime_id="runtime-a",
    )
    exit_event = _event(
        "exit-cost", "research_paper_exit",
        {
            **base,
            "event_type": "research_paper_exit",
            "exit_time": row["exit_time"],
            "exit_price": row["exit_price"],
            "cost_status": "COST_INCOMPLETE",
            "total_cost_bps": 0,
        },
        lifecycle_key="lifecycle-cost", monotonic_sequence=2, runtime_id="runtime-a",
    )
    correction = _event(
        "cost-correction", "research_paper_cost_reconciled",
        {
            **base,
            "event_type": "research_paper_cost_reconciled",
            "cost_status": "COMPLETE",
            "fee_bps_round_trip": float(row["cost_bps"]),
            "total_cost_bps": float(row["cost_bps"]),
            "gross_return_bps": float(row["gross_return_bps"]),
            "net_return_bps": float(row["net_return_bps"]),
        },
        lifecycle_key="lifecycle-cost", monotonic_sequence=3, runtime_id="runtime-a",
    )
    identity = entry["identity_key"]

    report = _candidate_match(
        "LONG_FROZEN_CORE_69K", [entry, exit_event, correction], _synthetic_ledger(row, identity)
    )
    match = report["matches"][0]

    assert match["runtime_entry_event_id"] == "entry-cost"
    assert match["runtime_exit_event_id"] == "exit-cost"
    assert match["runtime_cost_reconciliation"]["event_id"] == "cost-correction"
    assert match["runtime_exit"]["total_cost_bps"] == float(row["cost_bps"])
    assert match["fields"]["exit"]["cost"]["status"] == "MATCH"
    assert report["counts"]["runtime_observed_entries"] == 1
    assert report["counts"]["runtime_observed_exits"] == 1
    assert report["counts"]["runtime_cost_reconciliations"] == 1
    assert report["counts"]["applied_cost_reconciliations"] == 1


def test_fill_provenance_requires_exact_nested_quote_fill_marker():
    base = _identity_payload(_reference_row())
    quote = _event(
        "quote", "research_paper_entry",
        {**base, "event_type": "research_paper_entry", "observed_entry_fill": {
            "status": "FILLED", "fill_type": "OBSERVED_QUOTE_PAPER", "vwap": 123.0,
        }},
    )
    quote_exit = _event(
        "quote-exit", "research_paper_exit",
        {**base, "event_type": "research_paper_exit", "observed_exit_fill": {
            "status": "FILLED", "fill_type": "OBSERVED_QUOTE_PAPER", "vwap": 124.0,
        }},
    )
    pending_quote = _event(
        "pending-quote", "research_paper_entry",
        {**base, "event_type": "research_paper_entry", "observed_entry_fill": {
            "status": "PENDING", "fill_type": "OBSERVED_QUOTE_PAPER",
        }},
    )
    candle = _event(
        "candle", "research_paper_entry",
        {**base, "event_type": "research_paper_entry", "execution_mode": "REFERENCE_CANDLE_REPLAY"},
    )
    recovered = _event(
        "recovered", "research_paper_entry",
        {**base, "event_type": "research_paper_entry", "observed_entry_fill": {
            "status": "FILLED", "fill_type": "RECOVERED_ESTIMATED_FILL", "vwap": 123.0,
        }},
    )
    marker_only = _event(
        "marker-only", "research_paper_entry",
        {**base, "event_type": "research_paper_entry", "fill_type": "OBSERVED_QUOTE_PAPER"},
    )

    assert quote["fill_provenance"] == "QUOTE_PAPER"
    assert quote["quote_observed"] is True
    assert quote_exit["fill_provenance"] == "QUOTE_PAPER"
    assert quote_exit["quote_observed"] is True
    assert pending_quote["fill_provenance"] == "UNKNOWN"
    assert pending_quote["quote_observed"] is False
    assert candle["fill_provenance"] == "CANDLE_REPLAY"
    assert candle["quote_observed"] is False
    assert candle["observed"] is True
    assert recovered["fill_provenance"] == "RECOVERED_ESTIMATE"
    assert recovered["quote_observed"] is False
    assert marker_only["fill_provenance"] == "UNKNOWN"
    assert marker_only["quote_observed"] is False


def test_ambiguous_legacy_identity_is_not_paired_by_sequence():
    row = _reference_row()
    base = _identity_payload(row)
    entries = [
        _event(f"legacy-entry-{index}", "research_paper_entry", {**base, "event_type": "research_paper_entry"})
        for index in range(2)
    ]
    exits = [
        _event(f"legacy-exit-{index}", "research_paper_exit", {
            **base, "event_type": "research_paper_exit", "exit_time": row["exit_time"],
            "exit_price": row["exit_price"], "total_cost_bps": row["cost_bps"],
        })
        for index in range(2)
    ]
    report = _candidate_match(
        "LONG_FROZEN_CORE_69K", [*entries, *exits],
        _synthetic_ledger(row, entries[0]["identity_key"]),
    )

    assert report["status"] == "NON_COMPARABLE"
    assert report["counts"]["matched_rows"] == 0
    assert report["counts"]["non_comparable_runtime_rows"] == 4


def test_signal_window_is_start_inclusive_end_exclusive():
    frame = pd.read_parquet(
        "analysis/reports/three_reference_backtrader_20260912_v1/long_frozen_core_69k_trades.parquet"
    )
    signal_times = sorted({pd.Timestamp(value).isoformat() for value in frame["signal_time"]})
    assert len(signal_times) >= 3
    start, end = signal_times[1], signal_times[2]
    source_rows = [frame[frame["signal_time"].map(lambda value: pd.Timestamp(value).isoformat()) == value].iloc[0].to_dict()
                   for value in signal_times[:3]]
    events = [
        _event(
            f"window-{index}", "research_paper_entry",
            {**_identity_payload(row), "event_type": "research_paper_entry"},
            lifecycle_key=f"window-lifecycle-{index}", monotonic_sequence=index + 1,
        )
        for index, row in enumerate(source_rows)
    ]

    report = match_runtime_events(
        events, signal_window_start=start, signal_window_end=end
    )
    candidate = report["candidates"]["LONG_FROZEN_CORE_69K"]

    assert report["scope"]["signal_window"] == {
        "start_inclusive": events[1]["signal_time"],
        "end_exclusive": events[2]["signal_time"],
    }
    assert report["summary"]["window_runtime_rows"] == 1
    assert report["summary"]["window_excluded_runtime_rows"] == 2
    assert candidate["counts"]["runtime_observed_entries"] == 1
    assert candidate["counts"]["backtest_rows"] == 1


def test_candidate_specific_loader_does_not_require_flat_report_directory(tmp_path):
    row = _reference_row()
    paths = {}
    for candidate in FROZEN_CANDIDATES:
        path = tmp_path / f"{candidate}.parquet"
        frame = pd.DataFrame([{**row, "candidate_id": candidate}])
        frame.to_parquet(path, index=False)
        paths[candidate] = path

    ledgers = load_backtest_ledgers_from_paths(paths)

    assert set(ledgers) == set(FROZEN_CANDIDATES)
    assert all(item["status"] == "OK" for item in ledgers.values())
    assert all(item["rows"][0]["candidate_id"] in FROZEN_CANDIDATES for item in ledgers.values())
