# -*- coding: utf-8 -*-
"""Tests for real-time aggTrade/depth market context."""

from datetime import datetime, timezone

import pytest

from live_trading.core.market_context import MarketContextEngine, context_gate_allows


pytestmark = pytest.mark.unit


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def test_agg_trade_updates_delta_cvd_and_vwap():
    engine = MarketContextEngine("SOL/USDT")
    now = datetime.now(timezone.utc)

    engine.handle_agg_trade({"p": "100", "q": "2", "m": False, "T": _ms(now)})
    engine.handle_agg_trade({"p": "102", "q": "1", "m": True, "T": _ms(now)})

    snap = engine.snapshot()
    assert snap.last_price == 102.0
    assert snap.cvd_session == pytest.approx(1.0)
    assert snap.delta_1m == pytest.approx(1.0)
    assert snap.trade_volume_1m == pytest.approx(3.0)
    assert snap.realtime_vwap == pytest.approx((100 * 2 + 102 * 1) / 3)


def test_depth_updates_imbalance_and_spread():
    engine = MarketContextEngine("SOL/USDT")
    engine.handle_depth(
        {
            "bids": [["99.9", "10"], ["99.8", "5"]],
            "asks": [["100.1", "3"], ["100.2", "2"]],
        }
    )

    snap = engine.snapshot()
    assert snap.bid_volume == pytest.approx(15.0)
    assert snap.ask_volume == pytest.approx(5.0)
    assert snap.order_book_imbalance == pytest.approx(0.5)
    assert snap.spread_bps == pytest.approx(20.0)


def test_context_gate_allows_agreeing_long_context():
    engine = MarketContextEngine("SOL/USDT")
    now = datetime.now(timezone.utc)
    engine.handle_agg_trade({"p": "101", "q": "3", "m": False, "T": _ms(now)})
    engine.handle_depth({"bids": [["100.9", "8"]], "asks": [["101.1", "4"]]})

    allowed, reason = context_gate_allows(
        engine.snapshot(),
        "LONG",
        max_age_seconds=10,
        max_spread_bps=25,
        min_abs_imbalance=0.05,
    )

    assert allowed is True
    assert reason == "ok"


def test_context_gate_blocks_delta_disagreement():
    engine = MarketContextEngine("SOL/USDT")
    now = datetime.now(timezone.utc)
    engine.handle_agg_trade({"p": "101", "q": "3", "m": True, "T": _ms(now)})
    engine.handle_depth({"bids": [["100.9", "8"]], "asks": [["101.1", "4"]]})

    allowed, reason = context_gate_allows(
        engine.snapshot(),
        "LONG",
        max_age_seconds=10,
        max_spread_bps=25,
        min_abs_imbalance=0.05,
    )

    assert allowed is False
    assert reason == "delta_disagreement"
