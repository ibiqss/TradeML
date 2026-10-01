# -*- coding: utf-8 -*-

from __future__ import annotations

import hashlib
import json
import multiprocessing
from pathlib import Path
from threading import Event, Thread

import pandas as pd
import pytest

from data import update_historical
from data.historical_loader import load_historical_ohlcv, read_historical_table
from data.historical_snapshot_store import (
    SnapshotConflictError,
    SnapshotTransactionInProgressError,
    snapshot_transaction_marker_path,
)


pytestmark = pytest.mark.unit


def _frame(corrected_close: float = 100.5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01T00:00:00", "2026-01-01T01:00:00"]),
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.0, corrected_close],
            "volume": [10.0, 10.0],
        }
    )


def _raw_kline(ts_ms: int) -> list:
    return [
        ts_ms,
        "100.0",
        "105.0",
        "95.0",
        "102.0",
        "10.0",
        ts_ms + 3_599_999,
        "1000.0",
        42,
        "6.0",
        "610.0",
        "0",
    ]


def _use_temp_historical_dir(tmp_path: Path, monkeypatch, file_format: str) -> tuple[Path, Path]:
    historical_dir = tmp_path / "data" / "historical"
    historical_dir.mkdir(parents=True)
    canonical = historical_dir / f"SOLUSDT_1h.{file_format}"
    monkeypatch.setattr(
        update_historical,
        "_output_path",
        lambda symbol, timeframe, fmt: historical_dir / f"{symbol.upper()}USDT_{timeframe}.{fmt}",
    )
    return historical_dir, canonical


def _snapshot_dir(historical_dir: Path, file_format: str) -> Path:
    return historical_dir / ".snapshots" / "SOLUSDT" / "1h" / file_format


def _manifest(historical_dir: Path, file_format: str, digest: str) -> tuple[Path, dict]:
    path = _snapshot_dir(historical_dir, file_format) / f"{digest}.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def _concurrent_update_worker(
    historical_dir: str,
    label: str,
    first_fetch_started,
    release_first_fetch,
    second_attempting,
    second_fetch_started,
    fetch_starts,
    final_open_ms: int,
) -> None:
    output_dir = Path(historical_dir)
    update_historical._output_path = lambda symbol, timeframe, fmt: (
        output_dir / f"{symbol.upper()}USDT_{timeframe}.{fmt}"
    )
    update_historical._last_closed_open_ms = lambda timeframe: final_open_ms

    def fake_fetch(exchange, symbol, timeframe, start_ms, end_ms):
        fetch_starts.put((label, start_ms))
        if label == "first":
            first_fetch_started.set()
            if not release_first_fetch.wait(15):
                raise TimeoutError("first test writer was not released")
        else:
            second_fetch_started.set()
        return [_raw_kline(end_ms)]

    update_historical._fetch_raw_klines = fake_fetch
    if label == "second":
        second_attempting.set()
    result = update_historical.update_symbol("SOL", timeframe="1h", output_format="parquet")
    if result is None:
        raise RuntimeError(f"synthetic {label} update did not complete")


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
def test_first_write_archives_exact_output_with_minimal_metadata(tmp_path, monkeypatch, file_format):
    historical_dir, canonical = _use_temp_historical_dir(tmp_path, monkeypatch, file_format)

    written = update_historical._write_outputs(_frame(), "SOL", "1h", file_format)

    assert written == [canonical]
    canonical_bytes = canonical.read_bytes()
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    snapshot = _snapshot_dir(historical_dir, file_format) / f"{digest}.{file_format}"
    manifest_path, metadata = _manifest(historical_dir, file_format, digest)
    assert snapshot.read_bytes() == canonical_bytes
    assert metadata == {
        "created_at": metadata["created_at"],
        "format": file_format,
        "max_bar_open": "2026-01-01T01:00:00",
        "min_bar_open": "2026-01-01T00:00:00",
        "parent_hash": None,
        "row_count": 2,
        "sha256": digest,
        "symbol": "SOLUSDT",
        "timeframe": "1h",
    }
    assert metadata["created_at"].endswith("Z")
    assert manifest_path.exists()


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
def test_corrected_closed_row_keeps_old_bytes_and_changes_evidence_hash(tmp_path, monkeypatch, file_format):
    historical_dir, canonical = _use_temp_historical_dir(tmp_path, monkeypatch, file_format)
    update_historical._write_outputs(_frame(), "SOL", "1h", file_format)
    old_bytes = canonical.read_bytes()
    old_hash = hashlib.sha256(old_bytes).hexdigest()

    update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", file_format)

    new_bytes = canonical.read_bytes()
    new_hash = hashlib.sha256(new_bytes).hexdigest()
    old_snapshot = _snapshot_dir(historical_dir, file_format) / f"{old_hash}.{file_format}"
    new_snapshot = _snapshot_dir(historical_dir, file_format) / f"{new_hash}.{file_format}"
    _, new_metadata = _manifest(historical_dir, file_format, new_hash)
    assert new_hash != old_hash
    assert old_snapshot.read_bytes() == old_bytes
    assert new_snapshot.read_bytes() == new_bytes
    assert new_metadata["parent_hash"] == old_hash
    assert new_metadata["sha256"] == new_hash


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
def test_identical_repeat_is_idempotent(tmp_path, monkeypatch, file_format):
    historical_dir, canonical = _use_temp_historical_dir(tmp_path, monkeypatch, file_format)
    frame = _frame()
    update_historical._write_outputs(frame, "SOL", "1h", file_format)
    before_canonical = canonical.read_bytes()
    archive_dir = _snapshot_dir(historical_dir, file_format)
    before_archive = {path.name: path.read_bytes() for path in archive_dir.iterdir()}

    update_historical._write_outputs(frame, "SOL", "1h", file_format)

    after_archive = {path.name: path.read_bytes() for path in archive_dir.iterdir()}
    assert canonical.read_bytes() == before_canonical
    assert after_archive == before_archive


def test_archive_failure_does_not_replace_existing_canonical(tmp_path, monkeypatch):
    historical_dir, canonical = _use_temp_historical_dir(tmp_path, monkeypatch, "csv")
    update_historical._write_outputs(_frame(), "SOL", "1h", "csv")
    old_canonical = canonical.read_bytes()
    original_archive = update_historical.archive_snapshot
    calls = 0

    def fail_on_new_version(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated snapshot archive failure")
        return original_archive(*args, **kwargs)

    monkeypatch.setattr(update_historical, "archive_snapshot", fail_on_new_version)
    with pytest.raises(OSError, match="simulated snapshot archive failure"):
        update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", "csv")

    assert canonical.read_bytes() == old_canonical
    assert list(_snapshot_dir(historical_dir, "csv").glob("*.csv")) == [
        _snapshot_dir(historical_dir, "csv") / f"{hashlib.sha256(old_canonical).hexdigest()}.csv"
    ]


def test_conflicting_snapshot_path_does_not_replace_canonical(tmp_path, monkeypatch):
    historical_dir, canonical = _use_temp_historical_dir(tmp_path, monkeypatch, "csv")
    update_historical._write_outputs(_frame(), "SOL", "1h", "csv")
    old_canonical = canonical.read_bytes()
    old_hash = hashlib.sha256(old_canonical).hexdigest()
    old_snapshot = _snapshot_dir(historical_dir, "csv") / f"{old_hash}.csv"
    old_snapshot.write_bytes(b"conflicting content at a content-addressed path")

    with pytest.raises(SnapshotConflictError, match="existing snapshot bytes conflict"):
        update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", "csv")

    assert canonical.read_bytes() == old_canonical


def test_both_formats_archive_failure_keeps_both_canonical_files(tmp_path, monkeypatch):
    historical_dir, parquet = _use_temp_historical_dir(tmp_path, monkeypatch, "parquet")
    csv = historical_dir / "SOLUSDT_1h.csv"
    update_historical._write_outputs(_frame(), "SOL", "1h", "both")
    before = {parquet: parquet.read_bytes(), csv: csv.read_bytes()}
    original_archive = update_historical.archive_snapshot
    calls = 0

    def fail_on_csv_archive(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise OSError("simulated second-format archive failure")
        return original_archive(*args, **kwargs)

    monkeypatch.setattr(update_historical, "archive_snapshot", fail_on_csv_archive)
    with pytest.raises(OSError, match="second-format archive failure"):
        update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", "both")

    assert parquet.read_bytes() == before[parquet]
    assert csv.read_bytes() == before[csv]


def test_both_second_publication_failure_restores_archived_prior_bytes(tmp_path, monkeypatch):
    historical_dir, parquet = _use_temp_historical_dir(tmp_path, monkeypatch, "parquet")
    csv = historical_dir / "SOLUSDT_1h.csv"
    update_historical._write_outputs(_frame(), "SOL", "1h", "both")
    before = {parquet: parquet.read_bytes(), csv: csv.read_bytes()}
    prior_snapshots = {
        fmt: _snapshot_dir(historical_dir, fmt)
        / f"{hashlib.sha256(before[path]).hexdigest()}.{fmt}"
        for fmt, path in (("parquet", parquet), ("csv", csv))
    }
    original_publish = update_historical._publish_staged_output
    calls = 0

    def fail_second_publication(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated second canonical publication failure")
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(update_historical, "_publish_staged_output", fail_second_publication)
    with pytest.raises(update_historical.HistoricalOutputPublicationError, match="restored and verified"):
        update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", "both")

    assert parquet.read_bytes() == before[parquet]
    assert csv.read_bytes() == before[csv]
    assert all(path.read_bytes() == before[canonical] for fmt, path in prior_snapshots.items()
               for canonical in [parquet if fmt == "parquet" else csv])
    assert not snapshot_transaction_marker_path(parquet).exists()


def test_interrupted_both_publication_leaves_marker_and_readers_fail_closed(tmp_path, monkeypatch):
    historical_dir, parquet = _use_temp_historical_dir(tmp_path, monkeypatch, "parquet")
    csv = historical_dir / "SOLUSDT_1h.csv"
    update_historical._write_outputs(_frame(), "SOL", "1h", "both")
    prior = {parquet: parquet.read_bytes(), csv: csv.read_bytes()}
    original_publish = update_historical._publish_staged_output
    calls = 0

    class SimulatedInterruption(BaseException):
        pass

    def interrupt_second_publication(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            marker = snapshot_transaction_marker_path(parquet)
            assert marker.exists()
            assert json.loads(marker.read_text(encoding="utf-8"))["outputs"]
            raise SimulatedInterruption("simulated process interruption")
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(update_historical, "_publish_staged_output", interrupt_second_publication)
    with pytest.raises(SimulatedInterruption):
        update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", "both")

    marker = snapshot_transaction_marker_path(parquet)
    assert marker.exists()
    assert parquet.read_bytes() != prior[parquet]
    assert csv.read_bytes() == prior[csv]
    with pytest.raises(SnapshotTransactionInProgressError, match="refusing to read"):
        load_historical_ohlcv("SOL", historical_dir, timeframe="1h")
    with pytest.raises(SnapshotTransactionInProgressError, match="refusing to read"):
        update_historical._read_existing_for_update("SOL", "1h", "both")


def test_reader_waits_for_failed_both_publication_and_sees_restored_version(tmp_path, monkeypatch):
    historical_dir, parquet = _use_temp_historical_dir(tmp_path, monkeypatch, "parquet")
    update_historical._write_outputs(_frame(), "SOL", "1h", "both")
    original_publish = update_historical._publish_staged_output
    first_published = Event()
    release_writer = Event()
    reader_started = Event()
    reader_done = Event()
    results = {}
    calls = 0

    def pause_then_fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            first_published.set()
            assert release_writer.wait(5), "test did not release the writer"
            raise OSError("second publication rejected")
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(update_historical, "_publish_staged_output", pause_then_fail_second)

    def writer():
        try:
            update_historical._write_outputs(_frame(corrected_close=100.75), "SOL", "1h", "both")
        except update_historical.HistoricalOutputPublicationError as exc:
            results["writer_error"] = exc

    def reader():
        reader_started.set()
        try:
            results["frame"] = read_historical_table(parquet, timeframe="1h", strict=False)
        except Exception as exc:
            results["reader_error"] = exc
        finally:
            reader_done.set()

    writer_thread = Thread(target=writer)
    reader_thread = Thread(target=reader)
    writer_thread.start()
    try:
        assert first_published.wait(5)
        assert snapshot_transaction_marker_path(parquet).exists()
        reader_thread.start()
        assert reader_started.wait(5)
        assert not reader_done.wait(0.2), "reader returned while publication was in progress"
    finally:
        release_writer.set()
        writer_thread.join(5)
        if reader_thread.ident is not None:
            reader_thread.join(5)

    assert not writer_thread.is_alive()
    assert not reader_thread.is_alive()
    assert isinstance(results.get("writer_error"), update_historical.HistoricalOutputPublicationError)
    assert "reader_error" not in results
    assert results["frame"]["close"].iloc[-1] == pytest.approx(100.5)


def test_two_process_updaters_serialize_from_read_through_publication(tmp_path, monkeypatch):
    historical_dir, parquet = _use_temp_historical_dir(tmp_path, monkeypatch, "parquet")
    first_open_ms = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)
    final_open_ms = first_open_ms + 2 * 60 * 60 * 1000
    existing = update_historical._raw_to_frame(
        [_raw_kline(first_open_ms), _raw_kline(first_open_ms + 60 * 60 * 1000)]
    )
    update_historical._write_outputs(existing, "SOL", "1h", "parquet")

    context = multiprocessing.get_context("spawn")
    first_fetch_started = context.Event()
    release_first_fetch = context.Event()
    second_attempting = context.Event()
    second_fetch_started = context.Event()
    fetch_starts = context.Queue()
    first = context.Process(
        target=_concurrent_update_worker,
        args=(str(historical_dir), "first", first_fetch_started, release_first_fetch,
              second_attempting, second_fetch_started, fetch_starts, final_open_ms),
    )
    second = context.Process(
        target=_concurrent_update_worker,
        args=(str(historical_dir), "second", first_fetch_started, release_first_fetch,
              second_attempting, second_fetch_started, fetch_starts, final_open_ms),
    )
    first.start()
    try:
        assert first_fetch_started.wait(15), "first updater did not reach its synthetic fetch"
        second.start()
        assert second_attempting.wait(15), "second updater did not start"
        assert not second_fetch_started.wait(0.3), "second updater passed the first updater's lock"
    finally:
        release_first_fetch.set()
        first.join(20)
        if second.pid is not None:
            second.join(20)
        if first.is_alive():
            first.terminate()
            first.join()
        if second.is_alive():
            second.terminate()
            second.join()

    assert first.exitcode == 0
    assert second.exitcode == 0
    observations = [fetch_starts.get(timeout=2), fetch_starts.get(timeout=2)]
    assert observations == [("first", first_open_ms), ("second", first_open_ms + 60 * 60 * 1000)]
    final = pd.read_parquet(parquet)
    assert list(final["timestamp"].astype(str)) == [
        "2026-01-01 00:00:00",
        "2026-01-01 01:00:00",
        "2026-01-01 02:00:00",
    ]
