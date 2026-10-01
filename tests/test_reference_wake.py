import asyncio
import json
from collections import deque
import socket
import pytest

from live_trading.core.reference_collector import ReferenceCollector
from live_trading.core.reference_wake import (
    ReferenceWakeEmitter,
    ReferenceWakeListener,
    WakePathError,
    WakeTelemetry,
    build_wake_hint,
    resolve_wake_socket_path,
)
from live_trading.reference_worker import ReferenceWorker


def _hint():
    return build_wake_hint(
        "BTCUSDT",
        "2026-09-12T00:00:00+00:00",
        "2026-09-12T01:00:00+00:00",
        "2026-09-12T01:00:01+00:00",
        sent_at="2026-09-12T01:00:02+00:00",
    )


def _kline():
    return {
        "e": "kline",
        "s": "BTCUSDT",
        "E": 3601000,
        "k": {
            "i": "1h",
            "x": True,
            "t": 0,
            "T": 3599999,
            "o": "100",
            "h": "101",
            "l": "99",
            "c": "100.5",
            "v": "10",
            "q": "1000",
            "V": "6",
        },
    }


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="UNIX datagrams unavailable on this Python build")
def test_send_receive_is_secret_free_and_wakes_async_listener(tmp_path):
    path = resolve_wake_socket_path(tmp_path)

    async def exercise():
        received = []
        listener = ReferenceWakeListener(path, on_hint=received.append)
        assert listener.start()
        task = asyncio.create_task(listener.run())
        emitter = ReferenceWakeEmitter(path)
        hint = _hint()
        assert emitter.emit(hint)
        for _ in range(20):
            if received:
                break
            await asyncio.sleep(0.01)
        assert received == [hint]
        assert emitter.telemetry.sent == 1
        assert listener.telemetry.received == 1
        assert b"secret" not in json.dumps(hint).encode()
        await listener.stop()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return received

    assert asyncio.run(exercise()) == [_hint()]
    assert not path.exists()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="UNIX datagrams unavailable on this Python build")
def test_malformed_and_duplicate_hints_are_dropped_without_callback(tmp_path):
    path = resolve_wake_socket_path(tmp_path)

    async def exercise():
        received = []
        listener = ReferenceWakeListener(path, on_hint=received.append)
        assert listener.start()
        task = asyncio.create_task(listener.run())
        sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            sender.sendto(b"{not-json", str(path))
        finally:
            sender.close()
        emitter = ReferenceWakeEmitter(path)
        assert emitter.emit(_hint())
        assert emitter.emit(_hint())
        for _ in range(30):
            if listener.telemetry.duplicates:
                break
            await asyncio.sleep(0.01)
        assert received == [_hint()]
        assert listener.telemetry.invalid == 1
        assert listener.telemetry.duplicates == 1
        assert listener.telemetry.dropped >= 2
        await listener.stop()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="UNIX datagrams unavailable on this Python build")
def test_restart_cleans_socket_and_accepts_new_hint(tmp_path):
    path = resolve_wake_socket_path(tmp_path)

    async def exercise():
        first = ReferenceWakeListener(path)
        assert first.start()
        await first.stop()
        assert not path.exists()
        received = []
        second = ReferenceWakeListener(path, on_hint=received.append)
        assert second.start()
        task = asyncio.create_task(second.run())
        assert ReferenceWakeEmitter(path).emit(_hint())
        for _ in range(20):
            if received:
                break
            await asyncio.sleep(0.01)
        assert received == [_hint()]
        await second.stop()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())
    assert not path.exists()


def test_collector_emits_only_after_durable_1h_record(tmp_path):
    collector = ReferenceCollector(tmp_path, wake_socket=tmp_path / "wake.sock")
    observations = []

    class Emitter:
        def emit_candle(self, symbol, bar_open, bar_close, source_received_at):
            observations.append(collector.store.read("candle_1h", symbol, since="1970-01-01T00:00:00+00:00"))
            return True

    collector.wake_emitter = Emitter()
    asyncio.run(collector.message(_kline()))
    assert len(observations) == 1
    assert observations[0][0]["payload"]["bar_close"] == "1970-01-01T01:00:00+00:00"


def test_collector_send_failure_does_not_undo_durable_record(tmp_path):
    collector = ReferenceCollector(tmp_path, wake_socket=tmp_path / "wake.sock")

    class Emitter:
        def emit_candle(self, *args):
            raise OSError("peer unavailable")

    collector.wake_emitter = Emitter()
    asyncio.run(collector.message(_kline()))
    assert collector.store.read("candle_1h", "BTCUSDT", since="1970-01-01T00:00:00+00:00")


def test_unsafe_socket_path_fails_closed_without_deleting_files(tmp_path):
    outside = tmp_path.parent / "outside-wake.sock"
    try:
        with pytest.raises(WakePathError):
            resolve_wake_socket_path(tmp_path, outside)
    finally:
        outside.unlink(missing_ok=True)


def test_worker_wake_callback_only_signals_normal_tick_path():
    worker = ReferenceWorker.__new__(ReferenceWorker)
    worker._pending_wakes = deque(maxlen=128)
    worker._wake_event = asyncio.Event()
    worker.wake_telemetry = WakeTelemetry()
    hint = _hint()

    async def exercise():
        worker._on_wake_hint(hint)
        assert worker._wake_event.is_set()
        assert worker._pending_wakes[0][0] == hint
        # Waiting returns the signal; it does not invoke tick/cycle/broker.
        assert await worker._wait_for_tick()
        assert worker._pending_wakes
        worker._mark_wakes_processed()
        sample = worker.wake_telemetry.snapshot()["samples"][-1]
        assert sample["kind"] == "processed"
        assert sample["received_at"] is not None and sample["processed_at"] is not None

    asyncio.run(exercise())


def test_wake_transport_status_is_secret_free_and_fallback_safe(tmp_path):
    collector = ReferenceCollector(tmp_path, wake_socket=tmp_path / "wake.sock")
    collector.wake_telemetry.record_dropped()
    collector_status = collector._wake_transport_status()
    assert collector_status["enabled"] is True
    assert collector_status["status"] == "CONFIGURED"
    assert collector_status["telemetry"]["dropped"] == 1
    assert "socket_path" not in collector_status

    worker = ReferenceWorker.__new__(ReferenceWorker)
    worker.wake_socket_path = None
    worker.wake_socket_error = None
    worker.wake_listener = None
    worker.wake_telemetry = WakeTelemetry()
    worker_status = worker._wake_transport_status()
    assert worker_status == {
        "enabled": False,
        "status": "DISABLED",
        "error": None,
        "telemetry": {
            "sent": 0, "received": 0, "processed": 0, "dropped": 0,
            "invalid": 0, "duplicates": 0, "samples": [],
        },
    }

    worker.wake_socket_path = tmp_path / "wake.sock"
    worker.wake_socket_error = "WAKE_LISTENER_RUNTIME_ERROR"
    worker.wake_listener = object()
    assert worker._wake_transport_status()["status"] == "FALLBACK_ONLY"


def test_deep_malformed_packet_is_normalized_to_value_error():
    # json.loads may raise RecursionError for a bounded but deeply nested
    # packet.  It must remain a per-packet validation failure, not a listener
    # task crash.
    raw = "[" * 5000 + "]" * 5000
    from live_trading.core.reference_wake import validate_wake_hint

    with pytest.raises(ValueError):
        validate_wake_hint(raw)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="UNIX datagrams unavailable on this Python build")
def test_active_socket_is_never_stolen(tmp_path):
    path = resolve_wake_socket_path(tmp_path)
    first = ReferenceWakeListener(path)
    second = ReferenceWakeListener(path)
    assert first.start()
    try:
        assert not second.start()
        assert first.socket is not None
        assert path.exists()
    finally:
        asyncio.run(first.stop())
        asyncio.run(second.stop())


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="UNIX datagrams unavailable on this Python build")
def test_stale_socket_is_cleaned_before_bind(tmp_path):
    path = resolve_wake_socket_path(tmp_path)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    stale.bind(str(path))
    stale.close()
    listener = ReferenceWakeListener(path)
    assert listener.start()
    asyncio.run(listener.stop())
    assert not path.exists()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="UNIX datagrams unavailable on this Python build")
def test_failed_start_does_not_remove_existing_socket(tmp_path):
    path = resolve_wake_socket_path(tmp_path)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    stale.bind(str(path))
    stale.close()
    listener = ReferenceWakeListener(path)
    # A failed/never-owned listener must not clean a pathname it did not bind.
    asyncio.run(listener.stop())
    assert path.exists()
    path.unlink()
