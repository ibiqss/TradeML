import hashlib
import json
import sqlite3

import pytest

from analysis.strategy_factory.three_reference_signal_membership_audit import (
    FROZEN_CANDIDATES,
    build_report,
    write_report,
)


START = "2026-09-08T17:00:00Z"
END = "2026-09-21T00:00:00Z"
LIVE_CANDIDATE = "LONG_FROZEN_CORE_69K"
SIDEWAYS = "SHORT_CAUSAL_RANKER_SIDEWAYS_H96"
TRANSITION = "SHORT_CAUSAL_RANKER_TRANSITION_H96"


def _make_runtime_db(path, events):
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE runtime_events (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            event_time TEXT,
            ingested_at TEXT,
            monotonic_sequence INTEGER,
            symbol TEXT,
            payload_json TEXT NOT NULL
        )
        """
    )
    for sequence, (event_type, payload) in enumerate(events, start=1):
        connection.execute(
            "INSERT INTO runtime_events VALUES(?,?,?,?,?,?,?)",
            (
                f"event-{sequence}",
                event_type,
                payload.get("event_time", payload.get("signal_time")),
                "2026-09-21T00:01:00Z",
                sequence,
                payload.get("symbol"),
                json.dumps(payload),
            ),
        )
    connection.commit()
    connection.close()


def _write_variants(backtest_dir, signals_by_candidate):
    backtest_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for candidate in FROZEN_CANDIDATES:
        path = backtest_dir / f"{candidate}.json"
        path.write_text(
            json.dumps(
                {
                    "events": signals_by_candidate.get(candidate, []),
                    # No completed trade row is required for signal membership.
                    "trades": [],
                    "unfinished": ["an accepted open signal is allowed here"],
                }
            ),
            encoding="utf-8",
        )
        paths[candidate] = path
    return paths


def _report(tmp_path, live_events=(), signals_by_candidate=None):
    runtime_db = tmp_path / "runtime.sqlite3"
    _make_runtime_db(runtime_db, live_events)
    backtest_dir = tmp_path / "backtest"
    paths = _write_variants(backtest_dir, signals_by_candidate or {})
    report = build_report(
        runtime_db=runtime_db,
        backtest_dir=backtest_dir,
        candidate_variants=paths,
        start=START,
        end=END,
    )
    return runtime_db, backtest_dir, paths, report


def _entry(candidate=LIVE_CANDIDATE, symbol="BTC/USDT", signal_time="2026-09-10T12:00:00Z"):
    side = "LONG" if candidate == LIVE_CANDIDATE else "SHORT"
    return (
        "research_paper_entry",
        {
            "event_type": "research_paper_entry",
            "candidate_id": candidate,
            "candidate_version": "frozen-v1",
            "symbol": symbol,
            "side": side,
            "signal_time": signal_time,
            "entry_time": "2026-09-10T17:00:00Z",
            "entry_price": 60000,
        },
    )


def _signal(candidate=LIVE_CANDIDATE, symbol="BTC", signal_time="2026-09-10T12:00:00Z", allowed=True):
    return {
        "event": "signal",
        "symbol": symbol,
        "signal_time": signal_time,
        "time": "2026-09-10T13:00:00Z",
        "allowed": allowed,
    }


def test_exact_membership_uses_candidate_symbol_side_and_signal_time(tmp_path):
    entry_payload = _entry()[1]
    _, _, _, report = _report(
        tmp_path,
        live_events=[
            (
                "research_paper_entry",
                {
                    "pending": {"candidate_id": LIVE_CANDIDATE},
                    "open": {"symbol": "BTC/USDT"},
                    "event": entry_payload,
                },
            )
        ],
        signals_by_candidate={LIVE_CANDIDATE: [_signal(symbol="BTCUSDT")]},
    )

    assert report["totals"]["exact_match_count"] == 1
    assert report["totals"]["one_hour_near_non_exact_pair_count"] == 0
    assert report["totals"]["live_only_count_after_near_matching"] == 0
    assert report["totals"]["backtest_only_count_after_near_matching"] == 0
    assert report["matches"]["exact"][0]["live"]["identity"] == {
        "candidate_id": LIVE_CANDIDATE,
        "symbol": "BTCUSDT",
        "side": "LONG",
        "signal_time": "2026-09-10T12:00:00+00:00",
    }


def test_one_hour_offset_is_near_not_exact(tmp_path):
    _, _, _, report = _report(
        tmp_path,
        live_events=[_entry(signal_time="2026-09-10T12:00:00Z")],
        signals_by_candidate={
            LIVE_CANDIDATE: [_signal(signal_time="2026-09-10T13:00:00Z")]
        },
    )

    assert report["totals"]["exact_match_count"] == 0
    assert report["totals"]["one_hour_near_non_exact_pair_count"] == 1
    assert report["totals"]["live_only_count_after_near_matching"] == 0
    assert report["totals"]["backtest_only_count_after_near_matching"] == 0
    assert report["matches"]["one_hour_near_non_exact"][0]["backtest_minus_live_seconds"] == 3600


def test_end_boundary_is_exclusive_and_live_entries_after_end_are_separate(tmp_path):
    boundary_entry = _entry(signal_time=END)
    in_window_entry = _entry(signal_time=START)
    _, _, _, report = _report(
        tmp_path,
        live_events=[in_window_entry, boundary_entry],
        signals_by_candidate={
            LIVE_CANDIDATE: [
                _signal(signal_time=START),
                _signal(signal_time=END),
            ]
        },
    )

    assert report["totals"]["runtime_entry_rows_in_window"] == 1
    assert report["totals"]["backtest_accepted_signal_rows_in_window"] == 1
    assert report["totals"]["exact_match_count"] == 1
    assert report["totals"]["runtime_entries_at_or_after_end"] == 1
    assert report["matches"]["live_entries_at_or_after_end"][0]["identity"]["signal_time"] == END.replace("Z", "+00:00")


def test_accepted_backtest_signal_counts_even_without_completed_trade(tmp_path):
    _, _, _, report = _report(
        tmp_path,
        live_events=[],
        signals_by_candidate={
            SIDEWAYS: [
                _signal(
                    candidate=SIDEWAYS,
                    symbol="ETHUSDT",
                    signal_time="2026-09-11T08:00:00Z",
                )
            ]
        },
    )

    assert report["totals"]["backtest_accepted_signal_rows_in_window"] == 1
    assert report["totals"]["backtest_only_count_after_near_matching"] == 1
    assert report["matches"]["backtest_only"][0]["identity"]["candidate_id"] == SIDEWAYS
    assert report["matches"]["backtest_only"][0]["classification"] == "NO_RUNTIME_DECISION"


def test_recovered_hypothetical_is_separate_from_live_setup_false(tmp_path):
    recovered_key = "2026-09-10T12:00:00Z"
    no_signal_key = "2026-09-10T14:00:00Z"
    live_events = [
        (
            "reference_setup_decision",
            {
                "event_type": "reference_setup_decision",
                "candidate_id": LIVE_CANDIDATE,
                "symbol": "BTCUSDT",
                "signal_time": recovered_key,
                "signal": None,
                "reason": "RECOVERED_HYPOTHETICAL_NO_NEW_ENTRY",
                "recovery_mode": "RECOVERED_HYPOTHETICAL",
            },
        ),
        (
            "reference_setup_decision",
            {
                "event_type": "reference_setup_decision",
                "candidate_id": LIVE_CANDIDATE,
                "symbol": "BTCUSDT",
                "signal_time": no_signal_key,
                "signal": False,
                "reason": "setup_false",
            },
        ),
    ]
    _, _, _, report = _report(
        tmp_path,
        live_events=live_events,
        signals_by_candidate={
            LIVE_CANDIDATE: [
                _signal(signal_time=recovered_key),
                _signal(signal_time=no_signal_key),
            ]
        },
    )

    assert report["totals"]["backtest_only_raw_count_after_near_matching"] == 2
    assert report["totals"]["recovered_only_backtest_signal_count"] == 1
    assert report["totals"]["backtest_only_count_after_near_matching"] == 1
    assert report["totals"]["backtest_only_live_decision_no_signal_count"] == 1
    assert report["matches"]["recovered_only"][0]["classification"] == "RECOVERED_ONLY"
    assert report["matches"]["backtest_only"][0]["classification"] == "LIVE_DECISION_NO_SIGNAL"


def test_recovered_backtest_signal_cannot_consume_one_hour_neighbor(tmp_path):
    recovered_key = "2026-09-10T13:00:00Z"
    recovery_decision = (
        "reference_setup_decision",
        {
            "event_type": "reference_setup_decision",
            "candidate_id": LIVE_CANDIDATE,
            "symbol": "BTCUSDT",
            "signal_time": recovered_key,
            "signal": None,
            "reason": "RECOVERED_HYPOTHETICAL_NO_NEW_ENTRY",
            "recovery_mode": "RECOVERED_HYPOTHETICAL",
        },
    )
    _, _, _, report = _report(
        tmp_path,
        live_events=[
            _entry(signal_time="2026-09-10T12:00:00Z"),
            recovery_decision,
        ],
        signals_by_candidate={LIVE_CANDIDATE: [_signal(signal_time=recovered_key)]},
    )

    assert report["totals"]["one_hour_near_non_exact_pair_count"] == 0
    assert report["totals"]["live_only_count_after_near_matching"] == 1
    assert report["totals"]["recovered_only_backtest_signal_count"] == 1
    assert report["matches"]["live_only"][0]["identity"]["signal_time"] == "2026-09-10T12:00:00+00:00"
    assert report["matches"]["recovered_only"][0]["identity"]["signal_time"] == "2026-09-10T13:00:00+00:00"


def test_recovery_plus_realtime_no_signal_is_reported_as_conflict(tmp_path):
    signal_time = "2026-09-10T14:00:00Z"
    shared = {
        "event_type": "reference_setup_decision",
        "candidate_id": LIVE_CANDIDATE,
        "symbol": "BTCUSDT",
        "signal_time": signal_time,
    }
    _, _, _, report = _report(
        tmp_path,
        live_events=[
            (
                "reference_setup_decision",
                {
                    **shared,
                    "signal": None,
                    "reason": "RECOVERED_HYPOTHETICAL_NO_NEW_ENTRY",
                    "recovery_mode": "RECOVERED_HYPOTHETICAL",
                },
            ),
            (
                "reference_setup_decision",
                {**shared, "signal": False, "reason": "setup_false"},
            ),
        ],
        signals_by_candidate={LIVE_CANDIDATE: [_signal(signal_time=signal_time)]},
    )

    assert report["totals"]["recovered_only_backtest_signal_count"] == 0
    assert report["totals"]["backtest_only_conflicting_runtime_decisions_count"] == 1
    assert report["matches"]["backtest_only"][0]["classification"] == "CONFLICTING_RUNTIME_DECISIONS"


def test_database_is_opened_read_only_and_input_hash_is_unchanged(tmp_path):
    runtime_db, backtest_dir, paths, _ = _report(
        tmp_path,
        live_events=[_entry()],
        signals_by_candidate={LIVE_CANDIDATE: [_signal()]},
    )
    before = hashlib.sha256(runtime_db.read_bytes()).hexdigest()
    with sqlite3.connect(f"file:{runtime_db.as_posix()}?mode=ro", uri=True) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("UPDATE runtime_events SET event_type='changed'")

    report = build_report(
        runtime_db=runtime_db,
        backtest_dir=backtest_dir,
        candidate_variants=paths,
        start=START,
        end=END,
    )
    after = hashlib.sha256(runtime_db.read_bytes()).hexdigest()
    assert before == after
    assert report["method"]["read_only"] is True
    assert report["method"]["server_or_exchange_contacted"] is False
    assert report["inputs"]["runtime_db"]["sha256"] == before


def test_outputs_are_only_json_and_markdown_and_do_not_overwrite(tmp_path):
    _, backtest_dir, _, report = _report(tmp_path, signals_by_candidate={})
    output_dir = tmp_path / "output"
    outputs = write_report(report, output_dir)
    assert {path.name for path in output_dir.iterdir()} == {"report.json", "report.md"}
    assert json.loads((output_dir / "report.json").read_text(encoding="utf-8"))["audit_type"] == "signal_membership_only"
    assert "signal-membership comparison only" in (output_dir / "report.md").read_text(encoding="utf-8")
    assert outputs["json"].endswith("report.json")
    with pytest.raises(FileExistsError):
        write_report(report, output_dir)
    assert backtest_dir.is_dir()
