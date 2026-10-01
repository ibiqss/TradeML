from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd
import pytest

from live_trading.core.bot import LiveTradingBot
from live_trading.core.config import BotConfig
from live_trading.core.data_fetcher import DataFetcher
from live_trading.core.decision_ledger import DecisionLedger
from live_trading.core.market_context import (
    ClosedBarDepthAggregator,
    ClosedBarFlowAggregator,
    MarketContextEngine,
    MarketContextSnapshot,
    context_gate_allows,
)
from live_trading.core.risk_engine import RiskEngine


def test_decision_ledger_summarizes_signal_blocks(tmp_path):
    ledger = DecisionLedger(tmp_path)

    ledger.append(
        "signal_decision",
        {
            "candle_time": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "decision_state": "block_risk_guard",
            "shadow": {"diverged": True},
        },
    )
    ledger.append("entry_blocked", {"reason": "spread"})
    ledger.append("exit_closed", {"pnl_pct": 1.2})

    rows = ledger.load_recent()
    summary = ledger.summarize()

    assert len(rows) == 3
    assert summary["signals"] == 1
    assert summary["blocks"] == 2
    assert summary["exits"] == 1
    assert summary["shadow_divergences"] == 1


def test_market_context_allows_direction_when_flow_and_book_agree():
    engine = MarketContextEngine("SOL/USDT")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    engine.handle_agg_trade({"p": "100", "q": "5", "m": False, "T": now_ms})
    engine.handle_depth(
        {
            "E": now_ms,
            "bids": [["99.99", "20"], ["99.98", "10"]],
            "asks": [["100.01", "10"], ["100.02", "5"]],
        }
    )

    snapshot = engine.snapshot()

    allowed, reason = context_gate_allows(
        snapshot,
        "LONG",
        max_age_seconds=10,
        max_spread_bps=5,
        min_abs_imbalance=0.05,
    )
    blocked, blocked_reason = context_gate_allows(
        snapshot,
        "SHORT",
        max_age_seconds=10,
        max_spread_bps=5,
        min_abs_imbalance=0.05,
    )

    assert allowed is True
    assert reason == "ok"
    assert blocked is False
    assert blocked_reason in {"orderbook_weak", "delta_disagreement", "vwap_wrong_side"}


def test_market_context_stale_snapshot_blocks_entries():
    snapshot = MarketContextSnapshot(
        symbol="SOL/USDT",
        updated_at=None,
        last_price=None,
        realtime_vwap=None,
        price_vs_vwap_pct=None,
        cvd_session=0.0,
        delta_1m=0.0,
        delta_5m=0.0,
        trade_volume_1m=0.0,
        trade_volume_5m=0.0,
        bid_volume=None,
        ask_volume=None,
        order_book_imbalance=None,
        spread_bps=None,
    )

    allowed, reason = context_gate_allows(
        snapshot,
        "LONG",
        max_age_seconds=10,
        max_spread_bps=5,
        min_abs_imbalance=0.05,
    )

    assert allowed is False
    assert reason == "context_stale"


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("spread_bps", "spread_invalid"),
        ("order_book_imbalance", "imbalance_invalid"),
        ("delta_1m", "delta_invalid"),
        ("last_price", "vwap_invalid"),
        ("realtime_vwap", "vwap_invalid"),
    ],
)
def test_market_context_nan_values_fail_closed(field, reason):
    snapshot = MarketContextSnapshot(
        symbol="SOL/USDT",
        updated_at=datetime.now(timezone.utc),
        last_price=100.0,
        realtime_vwap=99.0,
        price_vs_vwap_pct=1.0,
        cvd_session=1.0,
        delta_1m=1.0,
        delta_5m=1.0,
        trade_volume_1m=10.0,
        trade_volume_5m=20.0,
        bid_volume=20.0,
        ask_volume=10.0,
        order_book_imbalance=0.33,
        spread_bps=1.0,
    )
    snapshot = replace(snapshot, **{field: float("nan")})

    allowed, block_reason = context_gate_allows(
        snapshot,
        "LONG",
        max_age_seconds=10,
        max_spread_bps=5,
        min_abs_imbalance=0.05,
    )

    assert allowed is False
    assert block_reason == reason


def test_closed_bar_flow_aggregator_preserves_taker_side_and_hides_open_bar():
    flow = ClosedBarFlowAggregator("1h")
    first = pd.Timestamp("2026-01-01 00:20:00", tz="UTC")
    second = pd.Timestamp("2026-01-01 00:40:00", tz="UTC")
    open_hour = pd.Timestamp("2026-01-01 01:05:00", tz="UTC")

    flow.handle_agg_trade({"p": "100", "q": "200", "m": False, "T": int(first.timestamp() * 1000)})
    flow.handle_agg_trade({"p": "100", "q": "600", "m": True, "T": int(second.timestamp() * 1000)})
    flow.handle_agg_trade({"p": "100", "q": "200", "m": False, "T": int(open_hour.timestamp() * 1000)})

    before_close = flow.completed_frame(as_of=pd.Timestamp("2026-01-01 00:59:59", tz="UTC"))
    after_close = flow.completed_frame(as_of=pd.Timestamp("2026-01-01 01:00:00", tz="UTC"))

    assert before_close.empty
    assert after_close.index.tolist() == [pd.Timestamp("2026-01-01 00:00:00")]
    assert after_close.iloc[0]["agg_trade_quote_volume"] == 80_000.0
    assert after_close.iloc[0]["agg_delta_quote_volume"] == -40_000.0
    assert after_close.iloc[0]["agg_delta_ratio"] == -0.5
    assert after_close.iloc[0]["agg_large_buy_quote_10k"] == 20_000.0
    assert after_close.iloc[0]["agg_large_sell_quote_50k"] == 60_000.0


def test_closed_bar_depth_aggregator_compresses_without_exposing_open_bar():
    depth = ClosedBarDepthAggregator("5m")
    first = pd.Timestamp("2026-01-01 00:01:00", tz="UTC")
    second = pd.Timestamp("2026-01-01 00:01:02", tz="UTC")
    for stamp, bid_qty, ask_qty in ((first, "20", "10"), (second, "10", "20")):
        depth.handle_depth(
            {
                "E": int(stamp.timestamp() * 1000),
                "b": [["99.99", bid_qty]],
                "a": [["100.01", ask_qty]],
            }
        )

    assert depth.completed_frame(as_of="2026-01-01 00:04:59").empty
    bar = depth.completed_frame(as_of="2026-01-01 00:05:00").iloc[0]
    assert bar["depth_snapshot_count"] == 2
    assert bar["depth_max_gap_seconds"] == pytest.approx(2.0)
    assert bar["depth_bid_volume_mean"] == pytest.approx(15.0)
    assert bar["depth_ask_volume_mean"] == pytest.approx(15.0)
    assert bar["depth_imbalance_mean"] == pytest.approx(0.0)
    assert bar["depth_spread_bps_mean"] == pytest.approx(2.0)


def test_research_paper_fetcher_subscribes_to_closed_bar_spot_and_perp_flow():
    config = BotConfig()
    config.symbol = "BTC/USDT"
    config.timeframe = "1h"
    config.market_context_enabled = False
    config.research_paper_enabled = True
    fetcher = DataFetcher(None, config)

    assert "btcusdt@trade" in fetcher._build_stream_names()
    assert fetcher._build_spot_flow_ws_url() == "wss://stream.binance.com:9443/ws/btcusdt@aggTrade"


def test_risk_engine_exposure_caps_use_leveraged_notional(tmp_path):
    cfg = BotConfig()
    cfg.leverage = 10
    cfg.max_positions = 10
    cfg.max_total_exposure_pct = 0.2
    cfg.max_symbol_exposure_pct = 0.2
    cfg.max_long_exposure_pct = 0.2
    cfg.max_short_exposure_pct = 0.2
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")

    assert risk._notional_cap(100.0, 0.2) == 200.0
    assert risk.can_open_exposure("SOL/USDT", "buy", 150.0, 100.0)[0] is True

    allowed, reason = risk.can_open_exposure("SOL/USDT", "buy", 250.0, 100.0)

    assert allowed is False
    assert "notional cap" in reason


def test_risk_engine_rejects_non_finite_financial_inputs(tmp_path):
    cfg = BotConfig()
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")

    assert risk.can_trade(float("nan"))[0] is False
    assert risk.can_open_exposure("SOL/USDT", "buy", float("nan"), 100.0)[0] is False
    assert risk.can_open_exposure("SOL/USDT", "buy", 10.0, float("nan"))[0] is False
    with pytest.raises(ValueError, match="non-finite exchange exposure"):
        risk.replace_exposure_snapshot({"SOLUSDT": {"long": float("nan"), "short": 0.0}})
    with pytest.raises(ValueError, match="must be finite"):
        risk.calculate_position_size(100.0, float("nan"), 90.0)


def test_exchange_snapshot_rejects_non_finite_contracts():
    bot = object.__new__(LiveTradingBot)
    bot.config = BotConfig()

    with pytest.raises(RuntimeError, match="contracts are non-finite"):
        bot._build_exposure_snapshot(
            [
                {
                    "symbol": "SOL/USDT",
                    "side": "long",
                    "contracts": float("nan"),
                    "entryPrice": 100.0,
                    "markPrice": 100.0,
                }
            ]
        )


def test_balance_sync_rejects_non_finite_exchange_balance():
    class Exchange:
        async def fetch_balance(self):
            return {"USDT": {"free": float("nan"), "used": 0.0}}

    bot = object.__new__(LiveTradingBot)
    bot.config = BotConfig(dry_run=False)
    bot.exchange = Exchange()
    bot.balance = 100.0
    bot.exit_engine = None
    bot.contexts = {}
    bot._paused = False
    bot._audit_failed = False

    with pytest.raises(RuntimeError, match="BALANCE_RECONCILIATION_REQUIRED"):
        import asyncio

        asyncio.run(bot._sync_balance())
    assert bot.balance == 100.0
    assert bot._paused is True


def test_analysis_candles_fail_closed_on_invalid_ohlcv():
    fetcher = object.__new__(DataFetcher)
    from threading import Lock

    fetcher._candles_lock = Lock()
    fetcher.config = BotConfig(timeframe="1h")
    fetcher.candles = pd.DataFrame(
        {
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.0, float("nan")],
            "volume": [10.0, 10.0],
        },
        index=pd.to_datetime(["2025-01-01 00:00:00", "2025-01-01 01:00:00"]),
    )

    assert fetcher.get_analysis_candles(min_bars=2, closed_only=False) is None
