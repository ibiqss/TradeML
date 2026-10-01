# -*- coding: utf-8 -*-

from datetime import date

import pandas as pd
import pytest

pytest.importorskip("exchange_calendars")

from analysis.equity_research.datasets.canonical_market import (
    aggregate_regular_15m,
    audit_canonical_minutes,
    canonicalize_massive_minutes,
)
from analysis.equity_research.sec_event_fixture import (
    extract_item_202_events,
    load_identity_lineage,
    ticker_cik_map,
)


pytestmark = pytest.mark.unit


def _bar(timestamp: str, price: float = 100.0) -> dict:
    return {
        "t": int(pd.Timestamp(timestamp).timestamp() * 1000),
        "o": price,
        "h": price + 1,
        "l": price - 1,
        "c": price + 0.5,
        "v": 1000,
        "n": 10,
    }


def test_massive_minutes_are_labeled_by_xnys_calendar_and_aggregated():
    rows = [
        _bar("2026-07-20T13:00:00Z"),
        _bar("2026-07-20T13:30:00Z"),
        _bar("2026-07-20T13:44:00Z"),
        _bar("2026-07-20T13:45:00Z"),
        _bar("2026-07-20T20:00:00Z"),
    ]

    frame = canonicalize_massive_minutes("AAPL", date(2026, 7, 20), rows)
    bars_15m = aggregate_regular_15m(frame)
    audit = audit_canonical_minutes(frame)

    assert frame["session"].tolist() == ["premarket", "regular", "regular", "regular", "postmarket"]
    assert len(bars_15m) == 2
    assert audit["status"] == "PASS"
    assert audit["session_counts"] == {"regular": 3, "premarket": 1, "postmarket": 1}


def test_ticker_cik_map_normalizes_symbols():
    payload = {
        "0": {"ticker": "aapl", "cik_str": 320193},
        "1": {"ticker": "MSFT", "cik_str": 789019},
    }

    assert ticker_cik_map(payload) == {"AAPL": 320193, "MSFT": 789019}


def test_identity_lineage_keeps_xom_predecessor_and_successor_ciks():
    lineage = load_identity_lineage()

    assert lineage["XOM"]["stable_security_id"] == "ISSUER_LINEAGE_XOM"
    assert [row["cik"] for row in lineage["XOM"]["sec_ciks"]] == [34088, 2115436]


def test_sec_event_extractor_keeps_only_recent_8k_item_202():
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["0001-26-000001", "0001-26-000002", "0001-23-000003"],
                "filingDate": ["2026-04-21", "2026-04-22", "2023-04-21"],
                "reportDate": ["2026-03-31", "2026-03-31", "2023-03-31"],
                "acceptanceDateTime": [
                    "2026-04-21T20:05:02.000Z",
                    "2026-04-22T20:05:02.000Z",
                    "2023-04-21T20:05:02.000Z",
                ],
                "form": ["8-K", "8-K", "8-K"],
                "items": ["2.02,9.01", "5.02", "2.02"],
                "primaryDocument": ["a.htm", "b.htm", "c.htm"],
                "primaryDocDescription": ["Results", "Officer", "Old results"],
            }
        }
    }

    events = extract_item_202_events("AAPL", 320193, submissions, start_date=date(2024, 7, 22))

    assert len(events) == 1
    assert events[0]["filing_item"] == "2.02"
    assert events[0]["canonical_event_ready"] is False
    assert events[0]["content_sha256"] is None
    assert "Archives/edgar/data/320193/000126000001/a.htm" in events[0]["document_url"]
