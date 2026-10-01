import asyncio
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import pandas as pd
import pytest

from live_trading.core.config import BotConfig
from live_trading.core.entry_engine import EntryEngine
from live_trading.core.exit_engine import ExitEngine
from live_trading.core.data_fetcher import DataFetcher
from live_trading.core.live_guard import validate_live_configuration
from live_trading.core.live_guard import _manifest_status, validate_exchange_clock, validate_market_contract
from live_trading.core.models import Position
from live_trading.core.order_executor import OrderExecutor
from live_trading.core.safety import CircuitBreaker, ProcessLock, kill_switch_active


def test_dry_run_live_guard_is_always_safe():
    cfg = BotConfig(dry_run=True)
    result = validate_live_configuration(cfg, api_key="", api_secret="")
    assert result["ready"] is True
    assert result["environment"] == "paper"


def test_live_guard_requires_manifest_and_operator_controls(tmp_path: Path):
    cfg = BotConfig(
        dry_run=False,
        exchange_environment="testnet",
        strategy_mode="regime_live_candidates",
        research_live_execution_enabled=True,
        live_strategy_manifest_path=str(tmp_path / "approval.json"),
        live_require_telegram=False,
    )
    with pytest.raises(RuntimeError, match="approval manifest"):
        validate_live_configuration(cfg, api_key="key", api_secret="secret")


def test_live_guard_fails_closed_when_pipeline_freeze_manifest_is_missing(tmp_path: Path):
    cfg = BotConfig(
        dry_run=False,
        exchange_environment="testnet",
        strategy_mode="regime_live_candidates",
        research_live_execution_enabled=True,
        pipeline_freeze_path=str(tmp_path / "missing-freeze.json"),
        live_strategy_manifest_path=str(tmp_path / "approval.json"),
        live_require_telegram=False,
    )
    with pytest.raises(RuntimeError, match="pipeline freeze manifest missing"):
        validate_live_configuration(cfg, api_key="key", api_secret="secret")


def test_candidate_live_approval_requires_explicit_candidate_array(tmp_path):
    manifest = tmp_path / "approval.json"
    manifest.write_text(
        '{"status":"APPROVED_FOR_LIVE","approved_strategies":["regime_live_candidates"]}',
        encoding="utf-8",
    )

    approved, reason, _ = _manifest_status(
        manifest, "regime_live_candidates", "candidate-1"
    )

    assert approved is False
    assert "approved_candidates" in reason


class _AmbiguousExchange:
    def __init__(self):
        self.market_calls = 0
        self.params = None

    async def create_market_order(self, **kwargs):
        self.market_calls += 1
        self.params = kwargs
        raise TimeoutError("request timed out after submission")

    async def fetch_open_orders(self, _symbol):
        return []

    async def fetch_orders(self, _symbol, limit=50):
        return []


class _FillExchange:
    async def create_market_order(self, **kwargs):
        return {"id": "1", "average": 100.0, "status": "closed", "info": {}}


class _CancelledStopExchange:
    async def create_order(self, **kwargs):
        return {"id": "sl-cancelled", "status": "canceled", "info": {}}

    async def fetch_open_orders(self, _symbol):
        return []

    async def fetch_order(self, _order_id, _symbol):
        return {"id": "sl-cancelled", "status": "canceled", "info": {}}


def test_cancelled_stop_loss_is_not_protection():
    cfg = BotConfig(dry_run=False, symbol="SOL/USDT")
    result = asyncio.run(
        OrderExecutor(_CancelledStopExchange(), cfg).place_sl_order("sell", 1.0, 95.0)
    )
    assert result is None


def test_market_order_ambiguous_failure_is_not_retried():
    exchange = _AmbiguousExchange()
    cfg = BotConfig(dry_run=False, symbol="SOL/USDT")
    result = asyncio.run(OrderExecutor(exchange, cfg).place_market_order("buy", 1.0, 100.0))
    assert result is None
    assert exchange.market_calls == 1
    assert exchange.params["params"]["newClientOrderId"].startswith("codex_mkt_")


def test_market_order_carries_idempotency_key_and_verified_fill():
    exchange = _FillExchange()
    cfg = BotConfig(dry_run=False, symbol="SOL/USDT")
    result = asyncio.run(OrderExecutor(exchange, cfg).place_market_order("buy", 1.0, 100.0))
    assert result["verified_price"] == 100.0
    assert result["unverified_fill"] is False


def test_non_finite_market_fill_is_never_marked_verified(monkeypatch):
    class Exchange:
        async def create_market_order(self, **kwargs):
            return {
                "id": "nan-fill",
                "average": float("nan"),
                "filled": 1.0,
                "status": "closed",
            }

        async def fetch_order(self, _order_id, _symbol):
            return {"id": "nan-fill", "average": float("nan"), "status": "closed"}

    monkeypatch.setattr(OrderExecutor, "FILL_CHECK_DELAY", 0.0)
    cfg = BotConfig(dry_run=False, symbol="SOL/USDT")
    result = asyncio.run(OrderExecutor(Exchange(), cfg).place_market_order("buy", 1.0, 100.0))

    assert result["verified_price"] == 0.0
    assert result["unverified_fill"] is True
    assert OrderExecutor.get_fill_price(result, float("nan")) == 0.0


def test_zero_filled_amount_is_never_marked_verified(monkeypatch):
    class Exchange:
        async def create_market_order(self, **kwargs):
            return {"id": "zero-fill", "average": 100.0, "filled": 0.0, "status": "closed"}

        async def fetch_order(self, _order_id, _symbol):
            return {"id": "zero-fill", "average": 100.0, "filled": 0.0, "status": "closed"}

    monkeypatch.setattr(OrderExecutor, "FILL_CHECK_DELAY", 0.0)
    cfg = BotConfig(
        dry_run=False,
        symbol="SOL/USDT",
        live_partial_fill_wait_seconds=0.0,
    )
    result = asyncio.run(OrderExecutor(Exchange(), cfg).place_market_order("buy", 1.0, 100.0))

    assert result["unverified_fill"] is True


@pytest.mark.parametrize(
    ("side", "size"),
    [("hold", 1.0), ("buy", float("nan")), ("sell", float("inf")), ("buy", 0.0)],
)
def test_invalid_market_order_inputs_are_rejected_before_exchange(side, size):
    class Exchange:
        async def create_market_order(self, **kwargs):
            raise AssertionError("invalid order reached exchange")

    cfg = BotConfig(dry_run=False, symbol="SOL/USDT")
    assert asyncio.run(OrderExecutor(Exchange(), cfg).place_market_order(side, size, 100.0)) is None


@pytest.mark.parametrize("price", [float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_protection_price_is_rejected_before_exchange(price):
    class Exchange:
        async def create_order(self, **kwargs):
            raise AssertionError("invalid protection order reached exchange")

    executor = OrderExecutor(Exchange(), BotConfig(dry_run=False, symbol="SOL/USDT"))
    assert asyncio.run(executor.place_sl_order("sell", 1.0, price)) is None
    assert asyncio.run(executor.place_tp_order("sell", 1.0, price)) is None


def test_process_lock_rejects_second_owner(tmp_path: Path):
    first = ProcessLock(tmp_path / "bot.lock")
    second = ProcessLock(tmp_path / "bot.lock")
    first.acquire()
    try:
        with pytest.raises(RuntimeError, match="already owns"):
            second.acquire()
    finally:
        first.release()


def test_circuit_breaker_requires_manual_reset():
    breaker = CircuitBreaker(threshold=2)
    assert breaker.record_error("one") is False
    assert breaker.record_error("two") is True
    breaker.record_success()
    assert breaker.tripped is True
    breaker.reset()
    assert breaker.tripped is False


def test_kill_switch_and_exchange_contract(tmp_path: Path):
    switch = tmp_path / "kill"
    assert kill_switch_active(switch) is False
    switch.write_text("halt", encoding="utf-8")
    assert kill_switch_active(switch) is True

    class Exchange:
        def market(self, _symbol):
            return {
                "id": "SOLUSDT",
                "active": True,
                "contract": True,
                "linear": True,
                "quote": "USDT",
                "limits": {"amount": {"min": 0.01}},
                "precision": {"amount": 3},
            }

    audit = validate_market_contract(Exchange(), BotConfig(symbol="SOL/USDT"))
    assert audit["min_amount"] == 0.01


def test_exchange_clock_guard_accepts_small_skew():
    import time

    class Exchange:
        async def fetch_time(self):
            return int(time.time() * 1000)

    result = asyncio.run(validate_exchange_clock(Exchange(), BotConfig()))
    assert result["skew_seconds"] < 1.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, "bad"])
def test_exchange_contract_rejects_invalid_quantity_minimum(value):
    class Exchange:
        def market(self, _symbol):
            return {
                "id": "SOLUSDT",
                "active": True,
                "contract": True,
                "linear": True,
                "quote": "USDT",
                "limits": {"amount": {"min": value}},
                "contractSize": 1,
            }

    with pytest.raises(RuntimeError, match="quantity minimum"):
        validate_market_contract(Exchange(), BotConfig(symbol="SOL/USDT"))


@pytest.mark.parametrize("max_skew", [float("nan"), float("inf"), 0.0, -1.0])
def test_exchange_clock_guard_rejects_invalid_limit(max_skew):
    import time

    class Exchange:
        async def fetch_time(self):
            return int(time.time() * 1000)

    cfg = BotConfig(live_clock_skew_max_seconds=max_skew)
    with pytest.raises(RuntimeError, match="invalid numeric data"):
        asyncio.run(validate_exchange_clock(Exchange(), cfg))


def test_data_fetcher_rejects_non_finite_last_price_and_skew():
    fetcher = object.__new__(DataFetcher)
    fetcher._candles_lock = Lock()
    fetcher.candles = pd.DataFrame({"close": [float("nan")]})

    with pytest.raises(RuntimeError, match="latest candle close is invalid"):
        fetcher.get_last_price()

    fetcher._last_skew_ts = datetime.now(timezone.utc)
    fetcher._last_skew_bps = float("nan")
    assert fetcher.is_skew_safe() == (False, "invalid_skew_state")


def test_exit_engine_rejects_non_finite_exchange_position_size():
    class Exchange:
        async def fetch_positions(self, _symbols):
            return [{"contracts": float("nan")}]

    engine = object.__new__(ExitEngine)
    engine.config = BotConfig(dry_run=False, symbol="SOL/USDT")
    engine.exchange = Exchange()
    engine._event_callback = None

    with pytest.raises(RuntimeError, match="SAFETY_HALT: exchange position size unavailable"):
        asyncio.run(engine._get_exchange_position_size(1.0))


def test_exit_engine_preserves_position_when_close_fill_is_unverified():
    class Executor:
        async def close_position_market(self, *_args, **_kwargs):
            return {"id": "ambiguous-close", "unverified_fill": True}

    engine = object.__new__(ExitEngine)
    engine.config = BotConfig(dry_run=False, symbol="SOL/USDT")
    engine.order_executor = Executor()
    engine._event_callback = None
    pos = Position(
        side="buy",
        entry_price=100.0,
        size=1.0,
        stop_loss=95.0,
        take_profit=110.0,
        entry_time=datetime.now(timezone.utc),
    )

    result = asyncio.run(
        engine._close_position_market(pos, "TEST", 100.0, size_override=1.0)
    )

    assert result is False


def test_live_exit_fill_lookup_does_not_fabricate_market_price():
    class Exchange:
        async def fetch_my_trades(self, _symbol, limit=20):
            return []

    class Fetcher:
        def get_last_price(self):
            return 100.0

    engine = object.__new__(ExitEngine)
    engine.config = BotConfig(dry_run=False, symbol="SOL/USDT")
    engine.exchange = Exchange()
    engine.data_fetcher = Fetcher()
    engine._event_callback = None
    pos = Position(
        side="buy",
        entry_price=100.0,
        size=1.0,
        stop_loss=95.0,
        take_profit=110.0,
        entry_time=datetime.now(timezone.utc),
    )

    with pytest.raises(RuntimeError, match="NON_COMPARABLE: exchange returned no exit fills"):
        asyncio.run(engine._estimate_exchange_exit_price(pos))


@pytest.mark.parametrize("exit_price", [float("nan"), float("inf"), 0.0, -1.0])
def test_exit_pnl_rejects_invalid_prices(exit_price):
    engine = object.__new__(ExitEngine)
    engine.config = BotConfig()
    pos = Position(
        side="buy",
        entry_price=100.0,
        size=1.0,
        stop_loss=95.0,
        take_profit=110.0,
        entry_time=datetime.now(timezone.utc),
    )

    with pytest.raises(RuntimeError, match="PnL input"):
        engine.calculate_trade_pnl(pos, exit_price)


def test_partial_fill_is_marked_and_not_silently_expanded():
    class Exchange:
        async def create_market_order(self, **kwargs):
            return {"id": "partial", "average": 100.0, "filled": 0.5, "status": "open"}

        async def fetch_order(self, _order_id, _symbol):
            return {"id": "partial", "average": 100.0, "filled": 0.5, "status": "canceled"}

        async def cancel_order(self, _order_id, _symbol):
            return {"id": "partial", "status": "canceled"}

        async def fetch_open_orders(self, _symbol):
            return []

    cfg = BotConfig(dry_run=False, symbol="SOL/USDT", live_partial_fill_wait_seconds=0.2)
    result = asyncio.run(OrderExecutor(Exchange(), cfg).place_market_order("buy", 1.0, 100.0))
    assert result["partial_fill"] is True
    assert result["filled_amount"] == 0.5


def test_partial_fill_unverified_remainder_halts():
    class Exchange:
        async def create_market_order(self, **kwargs):
            return {"id": "partial", "average": 100.0, "filled": 0.5, "status": "open"}

        async def fetch_order(self, _order_id, _symbol):
            return {"id": "partial", "average": 100.0, "filled": 0.5, "status": "open"}

        async def cancel_order(self, _order_id, _symbol):
            return {"id": "partial", "status": "open"}

        async def fetch_open_orders(self, _symbol):
            return [{"id": "partial", "status": "open"}]

    cfg = BotConfig(dry_run=False, symbol="SOL/USDT", live_partial_fill_wait_seconds=0.01)
    with pytest.raises(RuntimeError, match="SAFETY_HALT: partial-fill remainder unresolved"):
        asyncio.run(OrderExecutor(Exchange(), cfg).place_market_order("buy", 1.0, 100.0))
def test_bot_config_constructor_defaults_to_dry_run():
    cfg = BotConfig()

    assert cfg.dry_run is True
    assert cfg.exchange_environment == "paper"


def test_project_config_rejects_string_boolean(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        'trading:\n  dry_run: "false"\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="trading.dry_run must be a boolean"):
        BotConfig.from_project_config(tmp_path)


def test_project_config_rejects_non_finite_numbers(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        "strategy:\n  live_clock_skew_max_seconds: .nan\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="live_clock_skew_max_seconds must be a finite number"):
        BotConfig.from_project_config(tmp_path)


def test_optimized_params_are_typed_and_applied_transactionally(tmp_path):
    cfg = BotConfig(leverage=3, risk_per_trade=0.02)
    valid = tmp_path / "valid.json"
    valid.write_text(
        '{"best_params":{"leverage":7.8,"risk_per_trade":0.03}}', encoding="utf-8"
    )

    assert BotConfig.load_optimized_params(cfg, str(valid)) == 2
    assert cfg.leverage == 8
    assert isinstance(cfg.leverage, int)

    invalid = tmp_path / "invalid.json"
    invalid.write_text(
        '{"best_params":{"leverage":4,"risk_per_trade":NaN}}', encoding="utf-8"
    )
    before = (cfg.leverage, cfg.risk_per_trade)

    assert BotConfig.load_optimized_params(cfg, str(invalid)) == 0
    assert (cfg.leverage, cfg.risk_per_trade) == before


@pytest.mark.parametrize(
    "ticker",
    [
        {"bid": None, "ask": 100.0},
        {"bid": float("nan"), "ask": 100.0},
        {"bid": 101.0, "ask": 100.0},
    ],
)
def test_spread_check_blocks_missing_or_non_finite_book(ticker):
    class Exchange:
        async def fetch_ticker(self, _symbol):
            return ticker

    engine = object.__new__(EntryEngine)
    engine.exchange = Exchange()
    engine.config = BotConfig()

    assert asyncio.run(engine.check_spread()) is False


@pytest.mark.parametrize("rate", [None, float("nan")])
def test_funding_check_blocks_missing_or_non_finite_rate(rate):
    class Exchange:
        async def fetch_funding_rate(self, _symbol):
            return {"fundingRate": rate}

    engine = object.__new__(EntryEngine)
    engine.exchange = Exchange()
    engine.config = BotConfig()

    assert asyncio.run(engine.check_funding_rate("buy")) is False
