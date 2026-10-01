import json
import sqlite3
import threading
from datetime import datetime, timezone, timedelta
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from live_trading.core.reference_market_store import ReferenceMarketStore
from live_trading.core.reference_notifications import NotificationOutbox
from live_trading.core.runtime_store import RuntimeStore
from live_trading.reference_dashboard import (
    _decision_payload, _event_payload, _events_payload, _notification_payload,
    _portfolio_read_model, _source_health, _trade_payload, make_server,
    native_binance_url, read_connection, snapshot,
)


def test_missing_worker_is_blocked_and_read_only(tmp_path):
    result = snapshot(tmp_path)
    assert result["observation_status"] == "BLOCKED"
    assert result["live_execution_enabled"] is False
    assert list(tmp_path.iterdir()) == []


def test_dashboard_localhost_routes_and_no_chart_or_control_surface(tmp_path):
    server = make_server(tmp_path, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert not hasattr(server.RequestHandlerClass, "do_POST")
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urlopen(base + "/", timeout=2) as response:
            page = response.read().decode()
            assert response.headers["Content-Type"].startswith("text/html")
        assert "3 × 3 karar matrisi" in page
        assert "Açık ve bekleyen işlemler" in page
        assert "canvas" not in page.lower()
        assert "/api/chart" not in page
        with urlopen(base + "/api/events?limit=100", timeout=2) as response:
            assert json.loads(response.read())["events"] == []
        for route in ("/chart", "/api/chart"):
            with pytest.raises(HTTPError) as error:
                urlopen(base + route, timeout=2)
            assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def _runtime_with_event(tmp_path, event_type, payload, symbol="ETHUSDT"):
    store = RuntimeStore(tmp_path / "worker")
    envelope = {"pending": None, "open": None, "event": payload}
    store.commit_lifecycle("ETHUSDT::reference::sideways", "OPEN", envelope,
                           event_type=event_type, event_time="2026-09-10T21:00:21+00:00",
                           symbol=symbol)
    return store


def test_event_envelope_is_normalized_and_decision_matrix_has_nine_cells(tmp_path):
    payload = {
        "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        "candidate_version": "three_reference_runtime_prepare_v1",
        "component": "reference:short_causal_ranker_sideways_h96:h96",
        "symbol": "ETH/USDT", "signal": True, "reason": "SETUP",
        "decision_available_at": "2026-09-10T21:00:00+00:00",
    }
    _runtime_with_event(tmp_path, "reference_setup_decision", payload)
    assert _event_payload(json.dumps({"pending": None, "event": payload})) == payload
    decisions = _decision_payload(tmp_path)
    assert len(decisions["matrix"]) == 9
    cell = next(x for x in decisions["matrix"] if x["symbol"] == "ETHUSDT" and x["candidate_id"].endswith("SIDEWAYS_H96"))
    assert cell["status"] == "OBSERVED" and cell["signal"] is True
    assert sum(x["status"] == "NO_EVIDENCE" for x in decisions["matrix"]) == 8
    assert len(_events_payload(tmp_path)["events"]) == 1


def test_trade_payload_has_detail_and_native_binance_link(tmp_path):
    store = RuntimeStore(tmp_path / "worker")
    state = {"execution_mode": "OBSERVED_QUOTE_PAPER", "lifecycles": {
        "ETHUSDT::reference::sideways": {"open": {
            "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "symbol": "ETHUSDT",
            "side": "SHORT", "signal_time": "2026-09-10T20:00:00+00:00",
            "entry_price": 2500, "mark_price": 2490, "unrealized_gross_pnl_usdt": 0.4,
            "mae_pct": -0.2, "mfe_pct": 0.5, "planned_exit_time": "2026-09-14T20:00:00+00:00",
            "fill_quality": "OBSERVED_QUOTE_PAPER", "valuation_status": "MARKED"}}},
        "trades": [], "portfolio": {"known_net_pnl_usdt": None}}
    store.save_paper_state(state)
    trades = _trade_payload(tmp_path)
    assert trades["open"][0]["native_url"] == "https://www.binance.com/en/futures/ETH_USDT"
    assert trades["open"][0]["mae_pct"] == -0.2
    assert native_binance_url("SOL/USDT") == "https://www.binance.com/en/futures/SOL_USDT"


def test_dashboard_read_model_aggregates_open_pnl_and_marks_costs_incomplete(tmp_path):
    state = {"execution_mode": "OBSERVED_QUOTE_PAPER", "lifecycles": {
        "ETHUSDT::reference::sideways": {"open": {
            "candidate_id": "SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "symbol": "ETHUSDT",
            "side": "SHORT", "unrealized_gross_pnl_usdt": -2.5,
            "valuation_status": "LIVE_MARK_GROSS_ONLY_COSTS_NOT_RECONCILED"}},
        "SOLUSDT::reference::transition": {"open": {
            "candidate_id": "SHORT_CAUSAL_RANKER_TRANSITION_H96", "symbol": "SOLUSDT",
            "side": "SHORT", "unrealized_gross_pnl_usdt": -1.25,
            "valuation_status": "LIVE_MARK_GROSS_ONLY_COSTS_NOT_RECONCILED"}},
    }, "trades": [], "portfolio": {"known_net_pnl_usdt": 0}}
    store = RuntimeStore(tmp_path / "worker")
    store.save_paper_state(state)
    trades = _trade_payload(tmp_path)
    assert [item["cost_status"] for item in trades["open"]] == ["COST_INCOMPLETE", "COST_INCOMPLETE"]
    assert _portfolio_read_model(state)["unrealized_gross_pnl_usdt"] == -3.75


def test_dashboard_open_pnl_is_exposed_in_status_snapshot(tmp_path):
    state = {"lifecycles": {"x": {"open": {
        "symbol": "BTCUSDT", "unrealized_gross_pnl_usdt": 1.125}}}, "trades": [],
        "portfolio": {"known_net_pnl_usdt": 0}}
    store = RuntimeStore(tmp_path / "worker")
    store.save_paper_state(state)
    (tmp_path / "reference_worker_status.json").write_text(json.dumps({
        "observation_status": "OBSERVING", "updated_at": "2026-09-11T00:00:00+00:00",
        "source_health": {"allow_new_entries": True, "blockers": []},
    }), encoding="utf-8")
    result = snapshot(tmp_path)
    assert result["portfolio"]["unrealized_gross_pnl_usdt"] == 1.125


def test_normal_open_lifecycle_is_not_reconciliation_alarm(tmp_path):
    store = RuntimeStore(tmp_path / "worker")
    store.save_paper_state({"lifecycles": {"x": {"open": {"symbol": "BTCUSDT"}}}, "trades": []})
    (tmp_path / "reference_worker_status.json").write_text(json.dumps({
        "observation_status": "OBSERVING", "updated_at": "2026-09-11T00:00:00+00:00",
        "source_health": {"allow_new_entries": True, "blockers": []},
    }), encoding="utf-8")
    result = snapshot(tmp_path)
    assert result["open_lifecycle_count"] == 1
    assert result["reconciliation"]["status"] == "CLEAR"


def test_notification_read_model_never_returns_body_or_secret(tmp_path):
    outbox = NotificationOutbox(tmp_path / "notifications.sqlite3")
    outbox.enqueue("event-1", "ENTRY", "token=never-return-this")
    payload = _notification_payload(tmp_path)
    assert payload["counts"]["PENDING"] == 1
    assert "body" not in json.dumps(payload)
    assert "never-return-this" not in json.dumps(payload)


def test_source_health_matches_flow_kind_and_payload_only_market_feeds(tmp_path):
    market = ReferenceMarketStore(tmp_path / "market.sqlite3")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    market.record("flow_1h", "BTCUSDT", (now - timedelta(seconds=1)).isoformat(),
                  (now - timedelta(milliseconds=500)).isoformat(), {"agg_trade_quote_volume": 10,
                                                                      "coverage_verified": True})
    health = _source_health(tmp_path, {
        "quote:BTCUSDT": {"updated_at": (now - timedelta(seconds=1)).isoformat(),
                           "payload": {"event_time": now.isoformat(), "received_at": now.isoformat(),
                                       "bids": [[100, 2]], "asks": [[101, 2]]}},
        "mark:BTCUSDT": {"updated_at": (now - timedelta(seconds=1)).isoformat(),
                          "payload": {"event_time": now.isoformat(), "received_at": now.isoformat(),
                                       "price": 100.5}},
        "depth_request:BTCUSDT": {"updated_at": (now - timedelta(seconds=1)).isoformat(),
                                   "payload": {"reason": "TOP_QUANTITY_INSUFFICIENT"}},
    })
    flow = next(x for x in health if x["source"] == "aggtrade_flow")
    quote = next(x for x in health if x["source"] == "quote" and x["symbol"] == "BTCUSDT")
    mark = next(x for x in health if x["source"] == "mark" and x["symbol"] == "BTCUSDT")
    request = next(x for x in health if x["source"] == "depth_request")
    assert flow["status"] == "OK"
    assert quote["status"] == mark["status"] == "OK"
    assert request["status"] == "UNKNOWN"


def test_old_depth_request_is_visible_as_stale_not_active_unknown(tmp_path):
    health = _source_health(tmp_path, {
        "depth_request:SOLUSDT": {
            "updated_at": "2026-09-10T00:00:00+00:00",
            "payload": {"reason": "TOP_QUANTITY_INSUFFICIENT"},
        },
    })
    request = next(x for x in health if x["source"] == "depth_request")
    assert request["status"] == "STALE"


def test_future_receipt_is_invalid_not_fresh(tmp_path):
    health = _source_health(tmp_path, {
        "mark:BTCUSDT": {
            "updated_at": "2099-01-01T00:00:00+00:00",
            "payload": {"price": 100.5},
        },
    })
    mark = next(x for x in health if x["source"] == "mark" and x["symbol"] == "BTCUSDT")
    assert mark["status"] == "INVALID"
    assert mark["reason"] == "FUTURE_RECEIPT"


def test_wal_reader_cannot_modify_ledger(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with sqlite3.connect(path) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE evidence(value INTEGER)")
        writer.execute("INSERT INTO evidence VALUES(7)")
        writer.commit()
    with read_connection(path) as reader:
        assert reader.execute("SELECT value FROM evidence").fetchone() == (7,)
        assert reader.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError):
            reader.execute("UPDATE evidence SET value=0")
