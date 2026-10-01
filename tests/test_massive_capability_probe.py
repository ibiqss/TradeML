# -*- coding: utf-8 -*-

import json
from datetime import date

import pytest
import requests

from analysis.equity_research.adapters.massive_client import MassiveClient
from analysis.equity_research.massive_capability_probe import run_probe


pytestmark = pytest.mark.unit


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(response=response)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, api_key: str, *, empty_minutes: bool = False):
        self.headers = {}
        self.api_key = api_key
        self.empty_minutes = empty_minutes
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        if "/range/1/minute/" in url:
            rows = [] if self.empty_minutes else [{"t": 1784568600000, "o": 200.0, "c": 201.0}]
            return FakeResponse({"status": "OK", "results": rows})
        if url.endswith("/v3/reference/tickers"):
            active = params.get("active") == "true"
            ticker = "AAPL" if active else "DELISTED"
            return FakeResponse({"status": "OK", "results": [{"ticker": ticker, "active": active}]})
        return FakeResponse({"status": "OK", "results": []})


def _client(api_key: str, *, empty_minutes: bool = False):
    session = FakeSession(api_key, empty_minutes=empty_minutes)
    client = MassiveClient(api_key, min_interval_seconds=0, session=session)
    return client, session


def test_probe_passes_without_leaking_api_key_to_urls_or_report():
    api_key = "secret-test-key"
    client, session = _client(api_key)

    report = run_probe(client, market_date=date(2026, 7, 20))
    serialized = json.dumps(report)

    assert report["overall_status"] == "PASS"
    assert report["request_count"] == 5
    assert report["api_key_in_report"] is False
    assert api_key not in serialized
    assert all(api_key not in call["url"] for call in session.calls)
    assert all("apiKey" not in call["params"] for call in session.calls)
    assert session.headers["Authorization"] == f"Bearer {api_key}"


def test_probe_fails_when_minute_entitlement_returns_no_rows():
    client, _ = _client("secret-test-key", empty_minutes=True)

    report = run_probe(client, market_date=date(2026, 7, 20))

    assert report["overall_status"] == "FAIL"
    assert report["checks"]["minute_aggregates"]["status"] == "FAIL"
    assert report["promotion_allowed"] is False
