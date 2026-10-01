import json

from data.liquidation_collector import LiquidationCollector, iter_force_order_events


def _payload(symbol="SOLUSDT"):
    return {
        "e": "forceOrder",
        "E": 1_786_656_000_000,
        "o": {"s": symbol, "S": "SELL", "q": "10", "ap": "150"},
    }


def test_iter_force_order_events_accepts_raw_and_combined_payloads():
    assert list(iter_force_order_events(_payload())) == [_payload()]
    assert list(iter_force_order_events({"stream": "!forceOrder@arr", "data": [_payload()]})) == [_payload()]


def test_collector_filters_symbols_and_archives_durably(tmp_path):
    heartbeat = tmp_path / "heartbeat.json"
    collector = LiquidationCollector(
        archive_root=tmp_path / "archive",
        symbols=["SOL"],
        heartbeat_path=heartbeat,
    )

    assert collector.handle_message({"data": [_payload(), _payload("DOGEUSDT")]}) == 1
    path = tmp_path / "archive" / "forceOrder" / "SOLUSDT"
    files = list(path.glob("*.jsonl"))
    assert len(files) == 1
    assert len(files[0].read_text(encoding="utf-8").splitlines()) == 1
    assert collector.total_filtered == 1

    collector._heartbeat("running")
    state = json.loads(heartbeat.read_text(encoding="utf-8"))
    assert state["status"] == "running"
    assert state["symbols"] == ["SOLUSDT"]
