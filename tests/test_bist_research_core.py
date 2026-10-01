from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

pytest.importorskip("exchange_calendars")

from analysis.bist_research.adapters.kap_public import (
    classify_event_type,
    parse_disclosure_search,
)
from analysis.bist_research.adapters.yahoo_daily import parse_chart_response
from analysis.bist_research.calendar.xist import map_publication_to_session
from analysis.bist_research.datasets.canonical_events import (
    build_kap_event,
    validate_event_record,
)
from analysis.bist_research.kap_public_backfill import _is_issuer_disclosure


def test_pre_session_event_uses_first_closed_15m_bar() -> None:
    timing = map_publication_to_session("2026-08-03T06:30:00Z")  # 09:30 Istanbul
    assert timing.effective_session_date == "2026-08-03"
    assert timing.timing_bucket == "pre_session"
    assert timing.decision_at_utc == "2026-08-03T07:15:00+00:00"


def test_intraday_event_uses_strictly_later_boundary() -> None:
    ordinary = map_publication_to_session("2026-08-03T07:07:00Z")
    exact_boundary = map_publication_to_session("2026-08-03T07:15:00Z")
    assert ordinary.decision_at_utc == "2026-08-03T07:15:00+00:00"
    assert exact_boundary.decision_at_utc == "2026-08-03T07:30:00+00:00"


def test_weekend_event_defers_to_monday() -> None:
    timing = map_publication_to_session("2026-08-08T09:00:00Z")
    assert timing.effective_session_date == "2026-08-10"
    assert timing.timing_bucket == "non_session"
    assert timing.deferred_to_next_session is True


def test_half_day_late_event_defers_past_holiday() -> None:
    # 19 March 2026 is a half day; continuous trading closes at 12:30 Istanbul.
    timing = map_publication_to_session("2026-03-19T09:29:00Z")
    assert timing.effective_session_date == "2026-03-23"
    assert timing.timing_bucket == "late_session_deferred"


def test_build_and_validate_canonical_kap_event() -> None:
    content = b"synthetic fixture"
    record = build_kap_event(
        document_id="1234567",
        event_type="contract_tender",
        security_id="BIST:ASELS",
        symbol="ASELS.E",
        published_at="2026-08-03T07:07:00Z",
        received_at="2026-08-03T07:07:01Z",
        ingested_at="2026-08-03T07:08:00Z",
        content_sha256=hashlib.sha256(content).hexdigest(),
        disclosure_type="ÖDA",
        subject="Yeni iş ilişkisi",
        summary="Synthetic test fixture",
    )
    assert record["symbol_as_of_event"] == "ASELS"
    assert record["effective_session_date"] == "2026-08-03"
    assert record["decision_at_utc"] == "2026-08-03T07:15:00+00:00"
    assert validate_event_record(record) == []
    assert pd.Timestamp(record["decision_at_utc"]) > pd.Timestamp(record["published_at_utc"])


def test_parse_public_kap_next_data_and_classify() -> None:
    payload = (
        '0:{"data":[{"disclosureBasic":{"publishDate":"03.08.2026 10:07:00",'
        '"disclosureIndex":123,"stockCode":"ASELS","relatedStocks":null,'
        '"companyTitle":"ASELSAN A.Ş.","title":"Yeni İş İlişkisi",'
        '"disclosureClass":"ODA","summary":"Sözleşme İmzalanması",'
        '"isChanged":false,"isLate":false,"attachmentCount":0}}]}'
    )
    script_argument = json.dumps(payload)
    html = f'<script>self.__next_f.push([1,{script_argument}])</script>'
    parsed = parse_disclosure_search(html)
    assert len(parsed) == 1
    assert parsed[0].disclosure_index == 123
    assert classify_event_type(parsed[0].title, parsed[0].summary) == "contract_tender"
    assert _is_issuer_disclosure(parsed[0], "ASELS") is True


def test_parse_daily_chart_payload() -> None:
    raw = json.dumps(
        {
            "chart": {
                "error": None,
                "result": [
                    {
                        "meta": {"symbol": "ASELS.IS", "currency": "TRY"},
                        "timestamp": [1785738600],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [100.0],
                                    "high": [105.0],
                                    "low": [99.0],
                                    "close": [104.0],
                                    "volume": [1000],
                                }
                            ],
                            "adjclose": [{"adjclose": [103.5]}],
                        },
                    }
                ],
            }
        }
    ).encode()
    bars = parse_chart_response(raw)
    assert len(bars) == 1
    assert bars[0]["provider_symbol"] == "ASELS.IS"
    assert bars[0]["high"] == 105.0
