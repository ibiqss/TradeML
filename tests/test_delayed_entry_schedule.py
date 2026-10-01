import pandas as pd
import pytest

from live_trading.core.entry_schedule import VERSION, entry_due_at, validate_schedule
from live_trading.core.config import BotConfig
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.research_paper import ResearchPaperBroker


def broker(path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 1}
    config.research_paper_components = ["clock_test"]
    return ResearchPaperBroker(path, RiskEngine(config, state_file=path / "risk.json"))


def candle(t, price=100.):
    return pd.DataFrame(dict(open=[price], high=[price+1], low=[price-1], close=[price]), index=[t])


def signal():
    return dict(signal="LONG", metadata=dict(shadow_only=True, shadow_zero_leverage=True,
        component="clock_test", exit_bars=3, horizon_mode="entry_inclusive",
        entry_schedule_version=VERSION, entry_latency_bars=4, timeframe="1h"))


def test_n_plus_5_restart_and_horizon(tmp_path):
    times = pd.date_range("2026-09-01", periods=9, freq="h", tz="UTC")
    instance = broker(tmp_path)
    instance.process("SOL/USDT", times[0], candle(times[0]), signal())
    assert pd.Timestamp(instance.state["pending"]["entry_due_at"]) == times[5]
    for t in times[1:3]:
        assert instance.process("SOL/USDT", t, candle(t), None) == []
    instance = broker(tmp_path)
    for t in times[3:5]:
        assert instance.process("SOL/USDT", t, candle(t), None) == []
    events = instance.process("SOL/USDT", times[5], candle(times[5], 105), None)
    entry = next(e for e in events if e["event_type"] == "research_paper_entry")
    assert pd.Timestamp(entry["entry_time"]) == times[5]
    assert pd.Timestamp(entry["planned_entry_time"]) == times[5]
    assert instance.process("SOL/USDT", times[6], candle(times[6], 106), None) == []
    events = instance.process("SOL/USDT", times[7], candle(times[7], 107), None)
    assert any(e["event_type"] == "research_paper_exit" for e in events)
    assert instance.process("SOL/USDT", times[7], candle(times[7], 107), None) == []


def test_missing_due_candle_never_fills_later(tmp_path):
    instance = broker(tmp_path)
    times = pd.date_range("2026-09-01", periods=8, freq="h", tz="UTC")
    instance.process("SOL/USDT", times[0], candle(times[0]), signal())
    with pytest.raises(RuntimeError, match="INCOMPLETE_RECOVERY"):
        instance._fill_pending_if_ready("SOL/USDT", dict(timestamp=times[6], open=100.))
    assert instance.state["pending"] is not None
    assert instance.state["open"] is None


@pytest.mark.parametrize("latency", [-1, 1.5, True, 169])
def test_invalid_latency_rejected(latency):
    with pytest.raises(ValueError):
        entry_due_at("2026-09-01T00:00:00Z", "1h", latency)


def test_five_minute_clock_and_explicit_version():
    assert entry_due_at("2026-09-01T00:00:00Z", "5m", 4) == "2026-09-01T00:25:00+00:00"
    with pytest.raises(ValueError):
        validate_schedule(dict(timeframe="1h", entry_latency_bars=4), {})
    validate_schedule(dict(timeframe="1h", entry_latency_bars=4), dict(entry_schedule_version=VERSION))


def test_reference_exit_next_open_survives_restart(tmp_path):
    from live_trading.core.reference_exit import VERSION as EXIT_VERSION
    times = pd.date_range("2026-09-01", periods=10, freq="h", tz="UTC")
    decision = signal()
    decision["metadata"]["reference_exit"] = dict(version=EXIT_VERSION)
    instance = broker(tmp_path)
    instance.process("SOL/USDT", times[0], candle(times[0]), decision)
    for t in times[1:8]:
        events = instance.process("SOL/USDT", t, candle(t), None)
        assert not any(e["event_type"] == "research_paper_exit" for e in events)
    assert instance.state["open"]["deferred_exit_reason"] == "MAX_TIME"
    restored = broker(tmp_path)
    events = restored.process("SOL/USDT", times[8], candle(times[8], 108), None)
    exit_event = next(e for e in events if e["event_type"] == "research_paper_exit")
    assert exit_event["raw_exit_price"] == 108
    assert exit_event["exit_decision_candle"] == times[7].isoformat()
