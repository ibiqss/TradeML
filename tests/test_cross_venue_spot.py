from urllib import parse as urllib_parse

import pandas as pd
import pytest

from data import cross_venue_spot as spot


def test_coinbase_maker_side_is_inverted_to_taker_side():
    payload = {
        "trades": [
            {
                "trade_id": "1",
                "time": "2026-01-01T00:00:00Z",
                "price": "100",
                "size": "2",
                "side": "BUY",
            },
            {
                "trade_id": "2",
                "time": "2026-01-01T00:00:01Z",
                "price": "101",
                "size": "1",
                "side": "SELL",
            },
        ]
    }
    frame = spot.normalize_coinbase_trades(payload)
    assert frame["taker_side"].tolist() == ["SELL", "BUY"]
    assert frame["quote_notional"].tolist() == [200.0, 101.0]


def test_kraken_side_is_taker_side():
    payload = {
        "error": [],
        "result": {
            "SOLUSD": [
                ["100", "2", 1767225600.0, "b", "l", "", 1],
                ["99", "1", 1767225601.0, "s", "l", "", 2],
            ],
            "last": "1767225601000000000",
        },
    }
    frame, last = spot.normalize_kraken_trades(payload)
    assert frame["taker_side"].tolist() == ["BUY", "SELL"]
    assert last == "1767225601000000000"


def test_coinbase_paginates_backward_until_window_start(monkeypatch):
    monkeypatch.setattr(spot, "MAX_PAGE_SIZE", 2)
    calls = []
    pages = [
        {
            "trades": [
                {
                    "trade_id": "3",
                    "time": "2026-01-01T00:50:00Z",
                    "price": "102",
                    "size": "1",
                    "side": "SELL",
                },
                {
                    "trade_id": "2",
                    "time": "2026-01-01T00:30:00Z",
                    "price": "101",
                    "size": "1",
                    "side": "SELL",
                },
            ]
        },
        {
            "trades": [
                {
                    "trade_id": "2",
                    "time": "2026-01-01T00:30:00Z",
                    "price": "101",
                    "size": "1",
                    "side": "SELL",
                },
                {
                    "trade_id": "1",
                    "time": "2026-01-01T00:00:00Z",
                    "price": "100",
                    "size": "1",
                    "side": "BUY",
                },
            ]
        },
    ]

    def fake_fetch(url):
        calls.append(url)
        return pages[len(calls) - 1]

    frame, meta = spot.fetch_coinbase_window(
        "SOL",
        pd.Timestamp("2026-01-01T00:00:00"),
        pd.Timestamp("2026-01-01T01:00:00"),
        fetch_json=fake_fetch,
        sleep_s=0.0,
    )
    assert meta["complete"] is True
    assert meta["pages"] == 2
    assert frame["trade_id"].tolist() == ["1", "2", "3"]
    second_query = urllib_parse.parse_qs(
        urllib_parse.urlparse(calls[1]).query
    )
    assert int(second_query["end"][0]) == int(
        pd.Timestamp("2026-01-01T00:30:01").timestamp()
    )


def test_aggregate_event_window_computes_signed_flow():
    trades = pd.DataFrame(
        {
            "trade_id": ["1", "2"],
            "timestamp": pd.to_datetime(
                ["2026-01-01T00:00:00", "2026-01-01T00:10:00"]
            ),
            "price": [100.0, 110.0],
            "size": [2.0, 1.0],
            "quote_notional": [200.0, 110.0],
            "taker_side": ["BUY", "SELL"],
            "reported_side": ["s", "b"],
        }
    )
    row = spot.aggregate_event_window(
        trades,
        symbol="SOL",
        venue="test",
        start=pd.Timestamp("2026-01-01"),
        end=pd.Timestamp("2026-01-01T01:00:00"),
        complete=True,
        pages=1,
    )
    assert row["taker_delta_ratio"] == pytest.approx((200.0 - 110.0) / 310.0)
    assert row["event_return_bps"] == pytest.approx(1000.0)
