import pytest
from live_trading.core.runtime_store import RuntimeStore


def test_checkpoint_event_and_state_roll_back_together(tmp_path):
    store = RuntimeStore(tmp_path)
    with pytest.raises(RuntimeError, match="power loss"):
        with store.transaction():
            store.set_checkpoint("BTC", last_processed_candle="2026-09-01T00:00:00Z",
                                 expected_next_candle="2026-09-01T01:00:00Z", status="OK")
            store.append_event("entry", dict(price=100))
            store.save_paper_state(dict(open=dict(price=100)))
            raise RuntimeError("power loss")
    assert store.get_checkpoint("BTC") is None
    assert store.load_paper_state() is None
    with store._connect() as connection:
        assert connection.execute("SELECT count(*) FROM runtime_events").fetchone()[0] == 0


def test_committed_state_survives_missing_json_export(tmp_path):
    store = RuntimeStore(tmp_path)
    with store.transaction():
        store.set_checkpoint("BTC", last_processed_candle="2026-09-01T00:00:00Z",
                             expected_next_candle="2026-09-01T01:00:00Z", status="OK")
        store.save_paper_state(dict(open=dict(price=100)))
    restored = RuntimeStore(tmp_path)
    assert restored.load_paper_state()["open"]["price"] == 100
    assert restored.get_checkpoint("BTC")["status"] == "OK"


def test_broker_audit_failure_does_not_advance_checkpoint(tmp_path, monkeypatch):
    import pandas as pd
    from tests.test_delayed_entry_schedule import broker, candle, signal
    instance = broker(tmp_path)
    timestamp = pd.Timestamp("2026-09-01T00:00:00Z")
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(instance.runtime_store, "commit_lifecycle", fail)
    with pytest.raises(OSError, match="disk full"):
        instance.process("SOL/USDT",timestamp,candle(timestamp),signal())
    assert instance.state["pending"] is None
    assert instance.runtime_store.list_checkpoints() == []
    assert broker(tmp_path).state["pending"] is None


def test_json_export_failure_keeps_committed_pending_on_restart(tmp_path, monkeypatch):
    import pandas as pd
    from tests.test_delayed_entry_schedule import broker, candle, signal
    from live_trading.core import research_paper
    instance = broker(tmp_path)
    timestamp = pd.Timestamp("2026-09-01T00:00:00Z")
    original = research_paper.atomic_json_write
    def fail(*args, **kwargs):
        raise OSError("export failure")
    monkeypatch.setattr(research_paper, "atomic_json_write", fail)
    with pytest.raises(OSError, match="export failure"):
        instance.process("SOL/USDT",timestamp,candle(timestamp),signal())
    monkeypatch.setattr(research_paper, "atomic_json_write", original)
    restored = broker(tmp_path)
    assert restored.state["pending"] is not None
    assert restored.process("SOL/USDT",timestamp,candle(timestamp),signal()) == []
