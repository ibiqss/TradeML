import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from live_trading.core.runtime_store import RuntimeStore


def test_runtime_store_event_and_state_are_idempotent(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_1h")
    event_id = store.append_event(
        "signal",
        {"symbol": "ETH/USDT", "value": 1},
        event_id="event-1",
        symbol="ETH/USDT",
        event_time="2026-01-01T00:00:00+00:00",
    )
    assert event_id == "event-1"
    store.append_event("signal", {"symbol": "ETH/USDT", "value": 1}, event_id="event-1", symbol="ETH/USDT", event_time="2026-01-01T00:00:00+00:00")
    with pytest.raises(RuntimeError,match="EVENT_ID_CONFLICT"):
        store.append_event("signal", {"symbol": "ETH/USDT", "value": 2}, event_id="event-1", symbol="ETH/USDT")
    assert len(store.recent_events(limit=10)) == 1
    store.commit_lifecycle(
        "ETHUSDT::sleeve",
        "PENDING",
        {"pending": {"symbol": "ETH/USDT"}},
        event_type="pending_created",
        symbol="ETH/USDT",
        sleeve="sleeve",
    )
    rows = store.lifecycle_rows(symbol="ETH/USDT")
    assert rows[0]["state"] == "PENDING"


def test_runtime_store_rejects_nonfinite_json_payload(tmp_path):
    store=RuntimeStore(tmp_path)
    with pytest.raises(ValueError):
        store.append_event("signal", {"value": float("nan")})


def test_old_lifecycle_event_retry_cannot_rewind_state(tmp_path):
    store=RuntimeStore(tmp_path)
    store.commit_lifecycle('key','PENDING',dict(stage=1),event_type='pending',event_id='first')
    store.commit_lifecycle('key','OPEN',dict(stage=2),event_type='entry',event_id='second')
    store.commit_lifecycle('key','PENDING',dict(stage=1),event_type='pending',event_id='first')
    assert store.lifecycle_rows()[0]['state']=='OPEN'
    with pytest.raises(RuntimeError,match='EVENT_ID_CONFLICT'):
        store.commit_lifecycle('key','CLOSED',dict(stage=3),event_type='exit',event_id='first')
    assert store.lifecycle_rows()[0]['state']=='OPEN'


def test_runtime_owner_lock_rejects_second_owner(tmp_path):
    first = RuntimeStore(tmp_path, runtime_id="shadow_1h")
    second = RuntimeStore(tmp_path, runtime_id="shadow_1h")
    first.acquire_owner()
    try:
        try:
            second.acquire_owner()
        except RuntimeError as exc:
            assert "already owned" in str(exc)
        else:
            raise AssertionError("second runtime owner unexpectedly acquired lock")
    finally:
        first.release_owner()


def test_runtime_run_status_transition_is_fail_closed(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_1h")
    store.register_run({"run_id": "r", "candidate_id": "c", "candidate_version": "v1", "bundle_id": "b", "status": "SHADOW_OBSERVATION_ALLOWED"})
    store.update_run_status("SHADOW_RUNNING")
    assert store.get_run()["status"] == "SHADOW_RUNNING"
    try:
        store.update_run_status("SHADOW_OBSERVATION_ALLOWED")
    except RuntimeError as exc:
        assert "invalid runtime status transition" in str(exc)
    else:
        raise AssertionError("invalid status transition unexpectedly accepted")


def test_runtime_owner_lease_can_recover_after_stale_process(tmp_path):
    first = RuntimeStore(tmp_path, runtime_id="shadow_1h", owner_lease_seconds=30)
    first.acquire_owner()
    connection = sqlite3.connect(tmp_path / "runtime.sqlite3")
    stale = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    connection.execute("UPDATE runtime_locks SET heartbeat_at=?, acquired_at=?", (stale, stale))
    connection.commit()
    connection.close()

    second = RuntimeStore(tmp_path, runtime_id="shadow_1h", owner_lease_seconds=30)
    second.acquire_owner()
    with pytest.raises(RuntimeError, match="owner lease lost"):
        first.heartbeat_owner()
    second.release_owner()


def test_candle_input_snapshot_is_immutable(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_5m")
    store.add_candle_input_snapshot(
        snapshot_id="snap-1",
        symbol="SOL/USDT",
        candle_time="2026-01-01T00:00:00+00:00",
        input_hash="hash-a",
        payload={"close": 100.0},
    )
    # Replaying the exact same input is idempotent.
    store.add_candle_input_snapshot(
        snapshot_id="snap-1",
        symbol="SOL/USDT",
        candle_time="2026-01-01T00:00:00+00:00",
        input_hash="hash-a",
        payload={"close": 100.0},
    )
    with pytest.raises(RuntimeError, match="immutable candle input snapshot conflict"):
        store.add_candle_input_snapshot(
            snapshot_id="snap-1",
            symbol="SOL/USDT",
            candle_time="2026-01-01T00:00:00+00:00",
            input_hash="hash-b",
            payload={"close": 101.0},
        )


def test_legacy_candle_snapshot_compaction_keeps_hash_and_removes_rows(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_5m")
    store.add_candle_input_snapshot(
        snapshot_id="snap-large",
        symbol="SOL/USDT",
        candle_time="2026-01-01T00:00:00+00:00",
        input_hash="hash-large",
        payload={"columns": ["close"], "rows": [{"close": 100.0}]},
    )

    assert store.compact_candle_input_snapshots() == 1
    connection = sqlite3.connect(tmp_path / "runtime.sqlite3")
    payload = connection.execute(
        "SELECT input_hash,payload_json FROM candle_input_snapshots WHERE snapshot_id=?",
        ("snap-large",),
    ).fetchone()
    connection.close()
    assert payload[0] == "hash-large"
    assert '"rows"' not in payload[1]
    assert '"row_count":1' in payload[1]


def test_compacted_runtime_snapshot_remains_idempotent_on_latest_candle_replay(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_paper_1h")
    snapshot_id = "shadow_paper_1h:BTCUSDT:20260821T110000Z"
    candle_time = "2026-08-21T11:00:00+00:00"
    store.add_candle_input_snapshot(
        snapshot_id=snapshot_id,
        symbol="BTC/USDT",
        candle_time=candle_time,
        input_hash="same-input",
        payload={
            "symbol": "BTC/USDT",
            "candle_time": candle_time,
            "columns": ["close"],
            "input_hash": "same-input",
            "rows": [{"close": 100.0}],
        },
    )

    assert store.compact_candle_input_snapshots() == 1
    store.add_candle_input_snapshot(
        snapshot_id=snapshot_id,
        symbol="BTC/USDT",
        candle_time=candle_time,
        input_hash="same-input",
        payload={
            "snapshot_path": "replay_snapshots/BTCUSDT_20260821T110000Z.json",
            "symbol": "BTC/USDT",
            "candle_time": candle_time,
            "columns": ["close"],
            "row_count": 1,
            "input_hash": "same-input",
        },
    )


def test_compaction_repairs_previous_metadata_shape(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_paper_1h")
    snapshot_id = "shadow_paper_1h:BTCUSDT:20260821T110000Z"
    candle_time = "2026-08-21T11:00:00+00:00"
    connection = sqlite3.connect(tmp_path / "runtime.sqlite3")
    connection.execute(
        """INSERT INTO candle_input_snapshots
        (snapshot_id,runtime_id,symbol,candle_time,input_hash,payload_json,created_at)
        VALUES(?,?,?,?,?,?,?)""",
        (
            snapshot_id,
            "shadow_paper_1h",
            "BTC/USDT",
            candle_time,
            "same-input",
            json.dumps(
                {
                    "snapshot_id": snapshot_id,
                    "snapshot_path": None,
                    "symbol": "BTC/USDT",
                    "candle_time": candle_time,
                    "columns": ["close"],
                    "row_count": 1,
                    "input_hash": "same-input",
                    "storage": "replay_snapshot_json",
                },
                separators=(",", ":"),
                sort_keys=True,
            ),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    connection.commit()
    connection.close()

    assert store.compact_candle_input_snapshots() == 1
    store.add_candle_input_snapshot(
        snapshot_id=snapshot_id,
        symbol="BTC/USDT",
        candle_time=candle_time,
        input_hash="same-input",
        payload={
            "snapshot_path": "replay_snapshots/BTCUSDT_20260821T110000Z.json",
            "symbol": "BTC/USDT",
            "candle_time": candle_time,
            "columns": ["close"],
            "row_count": 1,
            "input_hash": "same-input",
        },
    )


def test_same_candle_accepts_separate_immutable_input_versions(tmp_path):
    store = RuntimeStore(tmp_path, runtime_id="shadow_paper_1h")
    base = "shadow_paper_1h:ETHUSDT:20260821T110000Z"
    for version in ("hash-a", "hash-b"):
        store.add_candle_input_snapshot(
            snapshot_id=f"{base}:{version}",
            symbol="ETH/USDT",
            candle_time="2026-08-21T11:00:00+00:00",
            input_hash=version,
            payload={
                "snapshot_path": f"replay_snapshots/ETHUSDT_20260821T110000Z_{version}.json",
                "symbol": "ETH/USDT",
                "candle_time": "2026-08-21T11:00:00+00:00",
                "columns": ["close"],
                "row_count": 1,
                "input_hash": version,
            },
        )

    connection = sqlite3.connect(tmp_path / "runtime.sqlite3")
    count = connection.execute(
        "SELECT COUNT(*) FROM candle_input_snapshots WHERE runtime_id=?",
        ("shadow_paper_1h",),
    ).fetchone()[0]
    connection.close()
    assert count == 2
