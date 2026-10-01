# -*- coding: utf-8 -*-

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("exchange_calendars")

from analysis.equity_research.datasets.canonical_market import (
    aggregate_regular_15m,
    apply_split_adjustments,
    canonicalize_massive_window,
)
from analysis.equity_research.event_study import (
    _far_from_events,
    bootstrap_lower_bound,
    compute_day_features,
    evaluate_free_gate,
)
from analysis.equity_research.event_window_backfill import (
    _load_or_fetch,
    _control_support_windows,
    audit_derived_15m,
    merge_overlapping_requests,
)
from analysis.equity_research.quarterly_universe import build_quarterly_universe
from analysis.equity_research.sec_document_backfill import (
    backfill_sec_documents,
    parse_exhibit_991_links,
)
from analysis.equity_research.xnys import expected_regular_minutes, map_acceptance_to_session


pytestmark = pytest.mark.unit


def _massive_bar(timestamp: str, price: float = 100.0) -> dict:
    return {
        "t": int(pd.Timestamp(timestamp).timestamp() * 1000),
        "o": price, "h": price + 1, "l": price - 1, "c": price + 0.5,
        "v": 1000, "n": 10,
    }


def test_event_timing_handles_dst_weekend_holiday_and_cutoff():
    winter = map_acceptance_to_session("2026-01-09T21:05:00Z")
    dst_weekend = map_acceptance_to_session("2026-03-06T21:05:00Z")
    holiday_weekend = map_acceptance_to_session("2026-07-02T20:05:00Z")
    exact_cutoff = map_acceptance_to_session("2026-07-20T13:15:00Z")
    late = map_acceptance_to_session("2026-07-20T13:15:01Z")

    assert winter.decision_session == "2026-01-12"
    assert winter.cutoff_at_utc.endswith("14:15:00+00:00")
    assert dst_weekend.decision_session == "2026-03-09"
    assert dst_weekend.cutoff_at_utc.endswith("13:15:00+00:00")
    assert holiday_weekend.decision_session == "2026-07-06"
    assert exact_cutoff.eligibility_status == "ELIGIBLE"
    assert exact_cutoff.decision_at_utc.endswith("13:45:00+00:00")
    assert exact_cutoff.entry_at_utc.endswith("14:00:00+00:00")
    assert late.eligibility_status == "EXCLUDED"


def test_early_close_minutes_and_multi_day_15m_anchor():
    assert expected_regular_minutes("2026-11-27") == 210
    rows = [
        _massive_bar("2026-03-06T14:30:00Z"),
        _massive_bar("2026-03-06T14:44:00Z"),
        _massive_bar("2026-03-09T13:30:00Z"),
        _massive_bar("2026-03-09T13:44:00Z"),
    ]
    minutes = canonicalize_massive_window("AAPL", rows, security_id="SEC_AAPL")
    bars = aggregate_regular_15m(minutes)

    assert len(bars) == 2
    assert bars["timestamp_utc"].dt.hour.tolist() == [14, 13]
    assert bars["timestamp_utc"].dt.minute.tolist() == [30, 30]
    # Partial synthetic sessions are correctly anchored but intentionally fail
    # the full-session bar-count audit.
    audit = audit_derived_15m(bars)
    assert audit["anchor_violations"] == 0
    assert audit["status"] == "FAIL"


def test_split_adjustment_back_adjusts_price_and_volume():
    bars = pd.DataFrame(
        {
            "security_id": ["A", "A"],
            "session_date": [date(2026, 6, 1), date(2026, 6, 2)],
            "open": [100.0, 50.0], "high": [102.0, 51.0], "low": [98.0, 49.0],
            "close": [100.0, 50.0], "volume": [1000.0, 2000.0], "adjusted": [False, False],
        }
    )
    splits = pd.DataFrame(
        {"security_id": ["A"], "execution_date": ["2026-06-02"], "split_from": [1], "split_to": [2]}
    )
    adjusted = apply_split_adjustments(bars, splits)

    assert adjusted.loc[0, "close"] == 50.0
    assert adjusted.loc[0, "volume"] == 2000.0
    assert adjusted.loc[1, "close"] == 50.0


def test_control_days_cannot_leak_within_five_sessions():
    real = {"AAPL": {"2026-07-20"}}
    assert _far_from_events("AAPL", "2026-07-13", real)  # exactly five XNYS sessions away
    assert not _far_from_events("AAPL", "2026-07-14", real)
    assert _far_from_events("AAPL", "2026-07-10", real)


class _FakeSecClient:
    def __init__(self) -> None:
        self.calls = 0

    def get_bytes(self, url: str) -> bytes:
        self.calls += 1
        if url.endswith("-index.html"):
            return b'<table><tr><td>2</td><td>Press release</td><td><a href="release.htm">release.htm</a></td><td>EX-99.1</td></tr></table>'
        return b"document body"


def test_sec_document_backfill_hashes_and_resumes_deterministically(tmp_path: Path):
    event_index = tmp_path / "events.parquet"
    pd.DataFrame(
        [{
            "event_index_id": "SEC_0000320193-26-000001", "security_id": "SEC_AAPL",
            "symbol_as_of_event": "AAPL", "cik": 320193, "event_type": "sec_8k",
            "filing_item": "2.02", "accession_number": "0000320193-26-000001",
            "filing_date": "2026-07-17", "report_date": "2026-06-30",
            "accepted_at_utc": "2026-07-17T20:05:00+00:00", "primary_document": "aapl.htm",
            "primary_document_description": "Results",
            "document_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/aapl.htm",
            "content_sha256": None, "canonical_event_ready": False,
        }]
    ).to_parquet(event_index, index=False)
    client = _FakeSecClient()
    first = backfill_sec_documents(client, event_index_path=event_index, output_root=tmp_path / "out")
    canonical_path = Path(first["outputs"]["canonical_events"])
    first_bytes = canonical_path.read_bytes()
    first_calls = client.calls
    second = backfill_sec_documents(client, event_index_path=event_index, output_root=tmp_path / "out")

    assert first["primary_document_download_rate"] == 1.0
    assert first["accession_duplicates"] == 0
    assert first_calls == 3
    assert client.calls == first_calls
    assert canonical_path.read_bytes() == first_bytes
    assert second["overall_status"] == "PASS"


def test_exhibit_parser_is_specific_to_99_1():
    html = b'<tr><td><a href="a.htm">a</a></td><td>EX-99.1</td></tr><tr><td><a href="b.htm">b</a></td><td>EX-101</td></tr>'
    links = parse_exhibit_991_links(html, "https://www.sec.gov/Archives/x/index.html")
    assert [row["url"] for row in links] == ["https://www.sec.gov/Archives/x/a.htm"]


class _FakeMassiveClient:
    def __init__(self) -> None:
        self.calls = 0

    def get_json(self, path: str, *, params=None):
        self.calls += 1
        return {"status": "OK", "results": [_massive_bar("2026-07-20T13:30:00Z")]}


def test_massive_raw_cache_resume_preserves_hash(tmp_path: Path):
    client = _FakeMassiveClient()
    raw = tmp_path / "window.json.gz"
    _, first_hash, first_hit = _load_or_fetch(client, symbol="AAPL", start="2026-07-20", end="2026-07-20", raw_path=raw)
    _, second_hash, second_hit = _load_or_fetch(client, symbol="AAPL", start="2026-07-20", end="2026-07-20", raw_path=raw)
    assert first_hash == second_hash
    assert first_hit is False and second_hit is True
    assert client.calls == 1


def test_overlapping_context_requests_are_merged_without_losing_event_links():
    requests = {
        ("SPY", "2026-01-01", "2026-02-15"): {"security_id": "ETF_SPY", "role": "market"},
        ("SPY", "2026-02-01", "2026-03-01"): {"security_id": "ETF_SPY", "role": "market"},
        ("AAPL", "2026-01-01", "2026-02-15"): {"security_id": "A", "role": "subject"},
    }
    event_links = {
        ("SPY", "2026-01-01", "2026-02-15"): {"E1"},
        ("SPY", "2026-02-01", "2026-03-01"): {"E2"},
        ("AAPL", "2026-01-01", "2026-02-15"): {"E1"},
    }
    merged, links = merge_overlapping_requests(requests, event_links)
    assert ("SPY", "2026-01-01", "2026-03-01") in merged
    assert links[("SPY", "2026-01-01", "2026-03-01")] == {"E1", "E2"}


def test_control_support_envelope_covers_shifted_rvol_and_d5_path():
    event = {"decision_session": "2026-07-20"}
    left, right = _control_support_windows(event)
    from analysis.equity_research.xnys import session_offset

    assert left == (
        session_offset("2026-07-20", -41).date().isoformat(),
        session_offset("2026-07-20", -26).date().isoformat(),
    )
    assert right == (
        session_offset("2026-07-20", 6).date().isoformat(),
        session_offset("2026-07-20", 25).date().isoformat(),
    )


def test_bootstrap_is_deterministic_and_free_gate_never_promotes():
    values = [0.01, 0.02, 0.03]
    assert bootstrap_lower_bound(values, samples=100) == bootstrap_lower_bound(values, samples=100)
    gate = evaluate_free_gate(pd.DataFrame(), pd.DataFrame())
    assert gate["decision"] in {"REJECT", "REDESIGN", "PROMISING_NEEDS_MORE_DATA"}
    assert gate["promotion_allowed"] is False


def test_free_gate_can_only_mark_statistically_complete_sample_promising():
    quarter_dates = ["2024-02-01", "2024-05-01", "2024-08-01", "2024-11-01",
                     "2025-02-03", "2025-05-01", "2025-08-01", "2025-11-03"]
    primary = pd.DataFrame(
        [{
            "security_id": f"S{index % 50:02d}", "sector_etf": f"X{index % 10}",
            "decision_session": quarter_dates[index % 8],
            "d1_excess_spy_net_10bps": 0.01,
            "d3_excess_spy_net_10bps": 0.02,
        } for index in range(200)]
    )
    controls = pd.DataFrame(
        [{"control_type": kind, "feature_status": "COMPLETE", "d3_excess_spy_net_10bps": 0.0}
         for kind in ("MATCHED_NON_EVENT", "SHIFTED_EVENT") for _ in range(20)]
    )
    gate = evaluate_free_gate(primary, controls, point_in_time_universe_verified=True)
    assert gate["decision"] == "PROMISING_NEEDS_MORE_DATA"
    assert gate["gate_passed"] is True
    assert gate["promotion_allowed"] is False


def test_free_gate_ignores_controls_from_non_primary_events():
    primary = pd.DataFrame(
        [{
            "event_id": "PRIMARY", "security_id": "S1", "sector_etf": "XLK",
            "decision_session": "2026-01-05", "d1_excess_spy_net_10bps": 0.01,
            "d3_excess_spy_net_10bps": 0.02,
        }]
    )
    controls = pd.DataFrame(
        [
            {"event_id": "PRIMARY", "control_type": "MATCHED_NON_EVENT", "feature_status": "COMPLETE", "d3_excess_spy_net_10bps": 0.005},
            {"event_id": "PRIMARY", "control_type": "SHIFTED_EVENT", "feature_status": "COMPLETE", "d3_excess_spy_net_10bps": 0.004},
            {"event_id": "UNRELATED", "control_type": "MATCHED_NON_EVENT", "feature_status": "COMPLETE", "d3_excess_spy_net_10bps": 0.50},
            {"event_id": "UNRELATED", "control_type": "SHIFTED_EVENT", "feature_status": "COMPLETE", "d3_excess_spy_net_10bps": 0.50},
        ]
    )
    gate = evaluate_free_gate(primary, controls)
    assert gate["statistics"]["matched_d3_mean"] == pytest.approx(0.005)
    assert gate["statistics"]["shifted_d3_mean"] == pytest.approx(0.004)
    assert gate["statistics"]["matched_control_rows"] == 1
    assert gate["statistics"]["shifted_control_rows"] == 1


def test_features_use_0945_decision_but_1000_entry_and_no_same_bar_fill():
    from analysis.equity_research.xnys import local_time_utc, session_offset

    day = "2026-07-20"
    dates = [session_offset(day, offset).date().isoformat() for offset in range(-21, 6)]
    daily = {}
    first_bars = {}
    minute_groups = {}
    for symbol in ("AAPL", "SPY", "XLK"):
        for index, session_day in enumerate(dates):
            price = 100.0 + index
            daily[(symbol, session_day)] = {
                "open": price, "high": price + 2, "low": price - 2,
                "close": price + 1, "volume": 1_000_000,
            }
            first_bars[(symbol, session_day)] = {
                "open": price, "high": price + 2, "low": price - 1,
                "close": price + 1.5, "volume": 1_000_000,
            }
            minute_groups[(symbol, session_day)] = pd.DataFrame(
                [{
                    "timestamp_utc": local_time_utc(session_day, 10, 0),
                    "open": price + 5, "high": price + 6, "low": price + 4, "close": price + 5,
                }]
            )
    # Force a qualifying 2%+ subject gap and an up SPY open on D0.
    prior = session_offset(day, -1).date().isoformat()
    daily[("AAPL", day)]["open"] = daily[("AAPL", prior)]["close"] * 1.03
    first_bars[("AAPL", day)].update(open=130.0, high=134.0, low=129.0, close=133.0, volume=2_500_000)
    daily[("SPY", day)]["open"] = daily[("SPY", prior)]["close"] + 1

    features = compute_day_features(
        "AAPL", day, daily=daily, first_bars=first_bars,
        minute_groups=minute_groups, sector_etf="XLK",
    )
    assert features["feature_status"] == "COMPLETE"
    assert features["entry_reference_1000_open"] == minute_groups[("AAPL", day)].iloc[0]["open"]
    assert local_time_utc(day, 9, 45) != local_time_utc(day, 10, 0)


def test_quarterly_universe_filters_non_common_and_uses_prior_20_sessions():
    from analysis.equity_research.xnys import calendar, session_offset

    first = calendar().date_to_session("2026-01-01", direction="next")
    days = [session_offset(first, offset).date() for offset in range(-20, 0)]
    instruments = pd.DataFrame(
        [
            {"security_id": "A", "ticker": "AAA", "type": "CS", "list_date": "2020-01-01", "primary_exchange": "XNYS"},
            {"security_id": "B", "ticker": "BBB", "type": "ADR", "list_date": "2020-01-01", "primary_exchange": "XNYS"},
        ]
    )
    daily = pd.DataFrame(
        [
            {"security_id": security_id, "session_date": day, "close": 20.0, "volume": 3_000_000}
            for security_id in ("A", "B") for day in days
        ]
    )
    universe = build_quarterly_universe(instruments, daily, start=first.date(), end=first.date())
    assert universe["security_id"].tolist() == ["A"]
    assert universe.iloc[0]["completed_sessions"] == 20
