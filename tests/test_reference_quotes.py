import pytest
from live_trading.core.reference_quotes import quote_fill


def fill(**overrides):
    kwargs=dict(quote=dict(event_time="2026-09-08T01:00:01Z",received_at="2026-09-08T01:00:01Z",
                          asks=[[101,1]],bids=[[99,1]]),side="LONG",action="ENTRY",now="2026-09-08T01:00:02Z",
                decision_at="2026-09-08T01:00:00Z",planned_at="2026-09-08T01:00:00Z")
    kwargs.update(overrides)
    return quote_fill(**kwargs)


def test_bid_ask_direction_and_fixed_notional():
    assert fill()["vwap"]==101
    result=fill(side="SHORT")
    assert result["status"]=="PENDING"  # 1 BTC bid cannot fill $100 at $99.
    assert fill(action="EXIT",quantity=.5)["vwap"]==99
    assert fill(side="SHORT",action="EXIT",quantity=.5)["vwap"]==101
    assert fill()["notional"]==pytest.approx(100.)


def test_stale_predecision_and_deadline():
    assert fill(now="2026-09-08T01:00:04Z")["reason"]=="NO_FRESH_POST_DECISION_QUOTE"
    assert fill(decision_at="2026-09-08T01:00:02Z")["status"]=="PENDING"
    assert fill(now="2026-09-08T01:01:01Z")["status"]=="MISSED_ENTRY"


def test_depth_vwap_and_exact_exit_quantity():
    quote=dict(event_time="2026-09-08T01:00:01Z",received_at="2026-09-08T01:00:01Z",
               asks=[[100,.5],[102,1]],bids=[[99,2]])
    entry=fill(quote=quote)
    assert entry["quantity"]==pytest.approx(.5+50/102)
    exit=fill(quote=quote,action="EXIT",quantity=entry["quantity"])
    assert exit["notional"]==pytest.approx(99*entry["quantity"])


def test_small_exchange_clock_offset_does_not_reject_fresh_quote():
    quote=dict(event_time="2026-09-08T01:00:02Z",received_at="2026-09-08T01:00:01Z",
               asks=[[101,2]],bids=[[99,2]])
    result=fill(quote=quote,now="2026-09-08T01:00:01Z",clock_offset_seconds=1)
    assert result["status"]=="FILLED"
