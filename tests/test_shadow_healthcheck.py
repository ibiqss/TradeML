import json
from datetime import datetime, timedelta, timezone

from deploy.shadow_healthcheck import check_liquidation_collector, check_runtime


def _write_runtime(root, *, status="running", updated=None, error=None):
    root.mkdir(parents=True)
    heartbeat = {
        "status": status,
        "updated_at": (updated or datetime.now(timezone.utc)).isoformat(),
        "pid": 123,
    }
    if error:
        heartbeat["error"] = error
    (root / "heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")
    (root / "runtime.sqlite3").write_bytes(b"sqlite")
    (root / "decision_ledger.jsonl").write_text("", encoding="utf-8")


def test_healthcheck_surfaces_startup_error_detail(tmp_path):
    runtime = tmp_path / "shadow_paper_5m"
    _write_runtime(runtime, status="startup_error", error="exchangeInfo timeout")

    errors = check_runtime(runtime, max_age_seconds=180)

    assert errors == [
        "shadow_paper_5m: status='startup_error' detail='exchangeInfo timeout'"
    ]


def test_healthcheck_reports_stale_heartbeat(tmp_path):
    runtime = tmp_path / "shadow_paper_1h"
    _write_runtime(
        runtime,
        updated=datetime.now(timezone.utc) - timedelta(minutes=10),
    )

    errors = check_runtime(runtime, max_age_seconds=180)

    assert any("heartbeat stale" in error for error in errors)


def test_healthcheck_reports_oversized_runtime_database(tmp_path):
    runtime = tmp_path / "shadow_paper_5m"
    _write_runtime(runtime)
    (runtime / "runtime.sqlite3").write_bytes(b"x" * 1024)

    errors = check_runtime(runtime, max_age_seconds=180, max_runtime_db_bytes=512)

    assert any("runtime.sqlite3 oversized" in error for error in errors)


def test_healthcheck_validates_force_order_archive_and_context_freshness(tmp_path):
    runtime = tmp_path / "shadow_paper_5m"
    _write_runtime(runtime)
    heartbeat = json.loads((runtime / "heartbeat.json").read_text(encoding="utf-8"))
    heartbeat["data_status"] = {
        "SOL": {
            "use_websocket": True,
            "ws_running": True,
            "ws_recent": True,
            "research_paper_enabled": True,
            "spot_ws_running": True,
            "spot_ws_recent": True,
            "open_interest_ready": True,
            "market_context_enabled": True,
            "stream_archive": {
                "enabled": True,
                "expected_streams": [
                    "solusdt@kline_5m",
                    "solusdt@forceOrder",
                    "solusdt@depth20@100ms",
                ],
                "failures": 0,
            },
        }
    }
    (runtime / "heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")

    assert check_runtime(runtime, max_age_seconds=180, require_data_status=True) == []

    heartbeat["data_status"]["SOL"]["stream_archive"]["expected_streams"] = [
        "solusdt@kline_5m",
        "solusdt@forceOrder",
    ]
    (runtime / "heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")
    errors = check_runtime(runtime, max_age_seconds=180, require_data_status=True)
    assert any("depth subscription missing" in error for error in errors)

    heartbeat["data_status"]["SOL"]["stream_archive"]["expected_streams"] = [
        "solusdt@kline_5m"
    ]
    (runtime / "heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")
    errors = check_runtime(runtime, max_age_seconds=180, require_data_status=True)
    assert any("forceOrder subscription missing" in error for error in errors)


def test_healthcheck_binds_archive_streams_to_symbol_and_rejects_truthy_flags(tmp_path):
    runtime = tmp_path / "shadow_paper_5m"
    _write_runtime(runtime)
    heartbeat = json.loads((runtime / "heartbeat.json").read_text(encoding="utf-8"))
    heartbeat["data_status"] = {
        "SOL": {
            "use_websocket": "false",
            "research_paper_enabled": False,
            "market_context_enabled": True,
            "stream_archive": {
                "enabled": True,
                "expected_streams": ["btcusdt@forceOrder", "btcusdt@depth20@100ms"],
                "failures": 0,
            },
        }
    }
    (runtime / "heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")

    errors = check_runtime(runtime, max_age_seconds=180, require_data_status=True)

    assert any("use_websocket: boolean flag malformed" in error for error in errors)
    assert any("unexpected symbols" in error for error in errors)
    assert any("forceOrder subscription missing" in error for error in errors)
    assert any("depth subscription missing" in error for error in errors)


def test_healthcheck_requires_live_liquidation_collector(tmp_path):
    assert check_liquidation_collector(tmp_path, max_age_seconds=180)
    archive = tmp_path / "data" / "stream_archive"
    archive.mkdir(parents=True)
    (archive / "liquidation_collector_heartbeat.json").write_text(
        json.dumps(
            {
                "status": "running",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
                "archive": {"write_failures": 0},
            }
        ),
        encoding="utf-8",
    )
    assert check_liquidation_collector(tmp_path, max_age_seconds=180) == []


def test_healthcheck_rejects_future_heartbeats_and_malformed_failure_counters(tmp_path):
    runtime = tmp_path / "shadow_paper_5m"
    _write_runtime(runtime, updated=datetime.now(timezone.utc) + timedelta(minutes=1))
    heartbeat = json.loads((runtime / "heartbeat.json").read_text(encoding="utf-8"))
    heartbeat["data_status"] = {
        "SOL": {
            "market_context_enabled": True,
            "stream_archive": {
                "enabled": True,
                "expected_streams": ["solusdt@forceOrder", "solusdt@depth20@100ms"],
                "failures": "0",
            },
        }
    }
    (runtime / "heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")

    errors = check_runtime(runtime, max_age_seconds=180, require_data_status=True)

    assert any("heartbeat timestamp is in the future" in error for error in errors)
    assert any("failure counter malformed" in error for error in errors)


def test_liquidation_healthcheck_rejects_future_heartbeat(tmp_path):
    archive = tmp_path / "data" / "stream_archive"
    archive.mkdir(parents=True)
    (archive / "liquidation_collector_heartbeat.json").write_text(
        json.dumps(
            {
                "status": "running",
                "updated_at": (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat(),
                "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
                "archive": {"write_failures": 0},
            }
        ),
        encoding="utf-8",
    )

    errors = check_liquidation_collector(tmp_path, max_age_seconds=180)

    assert any("heartbeat timestamp is in the future" in error for error in errors)
