"""Deribit quote recorder: which options are kept and what a line looks like (no network)."""
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import deribit_quote_recorder as rec  # noqa: E402

NOW = dt.datetime(2026, 11, 11, 10, 0, tzinfo=dt.timezone.utc)


def row(name, under=74000.0, bid=0.01, ask=0.012):
    return dict(instrument_name=name, bid_price=bid, ask_price=ask, mark_price=0.011, mid_price=0.011, mark_iv=40.0, underlying_price=under,
                open_interest=1.0, volume_usd=5.0, creation_timestamp=1)


def test_parse_name():
    expiry, strike, kind = rec.parse_name("BTC-14NOV26-80000-P")
    assert expiry == dt.datetime(2026, 11, 14, 8, tzinfo=dt.timezone.utc) and strike == 80000.0 and kind == "P"
    assert rec.parse_name("BTC-PERPETUAL") is None and rec.parse_name(None) is None


def test_select_keeps_near_dated_near_strike_only():
    rows = [row("BTC-14NOV26-74000-C"),          # kept
            row("BTC-14NOV26-88800-C"),          # strike exactly +20 %: kept
            row("BTC-14NOV26-89000-C"),          # strike beyond the band
            row("BTC-26NOV26-74000-P"),          # 14.9 days: kept
            row("BTC-27NOV26-74000-P"),          # 15.9 days: too far
            row("BTC-11NOV26-74000-P"),          # expired at 08:00 today
            row("BTC-14NOV26-74000-P", under=None),
            row("BTC-PERPETUAL")]
    kept = rec.select(rows, NOW)
    assert [r["instrument_name"] for r in kept] == ["BTC-14NOV26-74000-C", "BTC-14NOV26-88800-C", "BTC-26NOV26-74000-P"]
    assert set(kept[0]) == set(rec.FIELDS) and kept[0]["bid_price"] == 0.01 and kept[0]["ask_price"] == 0.012


def test_record_success_and_failure():
    body = json.dumps({"result": [row("ETH-14NOV26-2500-C", under=2500.0), row("ETH-25JUN27-2500-C", under=2500.0)]})
    ok = rec.record("ETH", 200, body, NOW)
    assert ok["ok"] and ok["total"] == 2 and len(ok["rows"]) == 1 and ok["currency"] == "ETH" and ok["fetched_at"] == NOW.isoformat()
    for status, text in ((0, "URLError: timed out"), (200, "not json"), (200, '{"error": {"code": 1}}'), (502, "bad gateway")):
        bad = rec.record("BTC", status, text, NOW)
        assert not bad["ok"] and bad["status"] == status and bad["error"] == text and "rows" not in bad
