from datetime import datetime, timezone

from live_trading.core.config import BotConfig
from live_trading.core.decision_ledger import DecisionLedger
from live_trading.core.market_context import (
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
