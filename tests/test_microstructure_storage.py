# -*- coding: utf-8 -*-

import sys
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.microstructure import (  # noqa: E402
    aggregate_aggtrades,
    aggregate_aggtrade_zip_1h,
    aggregate_aggtrades_1h,
    aggtrade_partition_path,
    atomic_write_parquet,
    read_aggtrade_table,
    resample_aggtrade_bars,
    validate_aggtrade_frame,
)
from data.update_aggtrades import (  # noqa: E402
    data_vision_aggtrade_url,
    fetch_zip,
    update_aggtrades,
)


def _raw_trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "agg_trade_id": 1,
                "price": 100.0,
                "quantity": 2.0,
                "first_trade_id": 1,
                "last_trade_id": 1,
                "transact_time": 1700000000000,
                "is_buyer_maker": False,
            },
            {
                "agg_trade_id": 2,
                "price": 101.0,
                "quantity": 1.0,
                "first_trade_id": 2,
                "last_trade_id": 2,
                "transact_time": 1700000010000,
                "is_buyer_maker": True,
            },
        ]
    )


def test_aggtrades_aggregate_to_1h_directional_flow():
    out = aggregate_aggtrades_1h(_raw_trades(), symbol="SOL")

    assert len(out) == 1
    row = out.iloc[0]
    assert row["symbol"] == "SOLUSDT"
    assert row["agg_trade_count"] == 2
    assert row["agg_taker_buy_quote_volume"] == pytest.approx(200.0)
    assert row["agg_taker_sell_quote_volume"] == pytest.approx(101.0)
    assert row["agg_delta_quote_volume"] == pytest.approx(99.0)
    assert -1 <= row["agg_delta_ratio"] <= 1


def test_aggtrade_zip_normalizes_public_data_format():
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("SOLUSDT-aggTrades-2026-01-01.csv", _raw_trades().to_csv(index=False))

    out = aggregate_aggtrade_zip_1h(buffer.getvalue(), symbol="SOL")

    assert len(out) == 1
    assert validate_aggtrade_frame(out) == []


def test_headerless_spot_aggtrade_zip_with_microseconds():
    rows = _raw_trades().copy()
    rows["transact_time"] = rows["transact_time"] * 1000
    rows["is_best_match"] = True
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(
            "SOLUSDT-aggTrades-2026-01-01.csv",
            rows[
                [
                    "agg_trade_id",
                    "price",
                    "quantity",
                    "first_trade_id",
                    "last_trade_id",
                    "transact_time",
                    "is_buyer_maker",
                    "is_best_match",
                ]
            ].to_csv(index=False, header=False),
        )

    out = aggregate_aggtrade_zip_1h(buffer.getvalue(), symbol="SOL")

    assert len(out) == 1
    assert out["agg_trade_count"].iloc[0] == 2
    assert out["timestamp"].iloc[0] == pd.Timestamp("2023-11-14 22:00:00")


def test_spot_microsecond_timestamp_normalizes_to_expected_hour():
    raw = _raw_trades()
    raw["transact_time"] = raw["transact_time"] * 1000

    out = aggregate_aggtrades_1h(raw, symbol="SOL")

    assert len(out) == 1
    assert out["timestamp"].iloc[0] == pd.Timestamp("2023-11-14 22:00:00")


def test_resampled_5m_bars_match_direct_1h_aggregation():
    raw = _raw_trades()
    extra = raw.copy()
    extra["agg_trade_id"] += 10
    extra["first_trade_id"] += 10
    extra["last_trade_id"] += 10
    extra["transact_time"] += 10 * 60 * 1000
    all_trades = pd.concat([raw, extra], ignore_index=True)

    bars_5m = aggregate_aggtrades(all_trades, symbol="SOL", timeframe="5m")
    resampled = resample_aggtrade_bars(bars_5m, symbol="SOL", timeframe="1h")
    direct = aggregate_aggtrades(all_trades, symbol="SOL", timeframe="1h")

    pd.testing.assert_frame_equal(resampled, direct, check_dtype=False)


def test_spot_and_futures_data_vision_urls_are_market_scoped():
    spot = data_vision_aggtrade_url("SOL", "2026-01-01", market="spot")
    futures = data_vision_aggtrade_url("SOL", "2026-01-01", market="futures")

    assert "/data/spot/daily/aggTrades/" in spot
    assert "/data/futures/um/daily/aggTrades/" in futures
    assert spot.endswith("/SOLUSDT/SOLUSDT-aggTrades-2026-01-01.zip")


def test_fetch_zip_retries_incomplete_network_read(monkeypatch):
    calls = 0

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"complete"

    def fake_urlopen(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise IncompleteRead(b"partial", 10)
        return Response()

    monkeypatch.setattr("data.update_aggtrades.urllib_request.urlopen", fake_urlopen)
    monkeypatch.setattr("data.update_aggtrades.time.sleep", lambda *_: None)

    assert fetch_zip("https://example.invalid/data.zip", retries=1) == b"complete"
    assert calls == 2


def test_atomic_write_read_roundtrip(tmp_path):
    out = aggregate_aggtrades_1h(_raw_trades(), symbol="SOL")
    path = tmp_path / "SOLUSDT_aggtrades_1h.parquet"

    atomic_write_parquet(out, path)
    loaded = read_aggtrade_table(path, symbol="SOL")

    assert len(loaded) == 1
    assert loaded["agg_trade_count"].iloc[0] == 2


def test_update_aggtrades_dry_run_writes_nothing(tmp_path):
    report = update_aggtrades(
        "SOL",
        start_date="2026-01-01",
        end_date="2026-01-02",
        context_dir=tmp_path,
        dry_run=True,
    )

    assert report["days_requested"] == 2
    assert report["fetched_days"] == 2
    assert list(tmp_path.rglob("*.parquet")) == []


def test_spot_dry_run_reports_market_and_writes_nothing(tmp_path):
    report = update_aggtrades(
        "SOL",
        market="spot",
        start_date="2026-01-01",
        end_date="2026-01-02",
        context_dir=tmp_path,
        dry_run=True,
    )

    assert report["market"] == "spot"
    assert report["context"] == "spot_aggtrades_1h"
    assert list(tmp_path.rglob("*.parquet")) == []


def test_update_aggtrades_reuses_existing_partition(monkeypatch, tmp_path):
    out = aggregate_aggtrades_1h(_raw_trades(), symbol="SOL")
    path = aggtrade_partition_path("SOL", "2026-01-01", context_dir=tmp_path)
    atomic_write_parquet(out, path)

    calls = []
    monkeypatch.setattr("data.update_aggtrades.fetch_zip", lambda url: calls.append(url) or b"")

    report = update_aggtrades(
        "SOL",
        start_date="2026-01-01",
        end_date="2026-01-01",
        context_dir=tmp_path,
    )

    assert calls == []
    assert report["skipped_days"] == 1
    assert report["coverage"]["rows"] == 1


def test_incremental_update_preserves_partitions_outside_requested_range(
    monkeypatch,
    tmp_path,
):
    first = aggregate_aggtrades_1h(_raw_trades(), symbol="SOL")
    second = first.copy()
    second["timestamp"] = second["timestamp"] + pd.Timedelta(days=1)
    atomic_write_parquet(
        first,
        aggtrade_partition_path("SOL", "2026-01-01", context_dir=tmp_path),
    )
    atomic_write_parquet(
        second,
        aggtrade_partition_path("SOL", "2026-01-02", context_dir=tmp_path),
    )
    monkeypatch.setattr(
        "data.update_aggtrades.fetch_zip",
        lambda url: (_ for _ in ()).throw(AssertionError(url)),
    )

    report = update_aggtrades(
        "SOL",
        start_date="2026-01-02",
        end_date="2026-01-02",
        context_dir=tmp_path,
    )

    assert report["skipped_days"] == 1
    assert report["coverage"]["rows"] == 2
    merged = read_aggtrade_table(
        tmp_path / "SOLUSDT_aggtrades_1h.parquet",
        symbol="SOL",
    )
    assert len(merged) == 2


def test_incremental_update_preserves_canonical_tail_missing_from_partitions(
    monkeypatch,
    tmp_path,
):
    first = aggregate_aggtrades_1h(_raw_trades(), symbol="SOL")
    second = first.copy()
    second["timestamp"] = second["timestamp"] + pd.Timedelta(days=1)
    canonical_tail = first.copy()
    canonical_tail["timestamp"] = canonical_tail["timestamp"] + pd.Timedelta(days=2)
    atomic_write_parquet(
        first,
        aggtrade_partition_path("SOL", "2026-01-01", context_dir=tmp_path),
    )
    atomic_write_parquet(
        second,
        aggtrade_partition_path("SOL", "2026-01-02", context_dir=tmp_path),
    )
    atomic_write_parquet(canonical_tail, tmp_path / "SOLUSDT_aggtrades_1h.parquet")
    monkeypatch.setattr(
        "data.update_aggtrades.fetch_zip",
        lambda url: (_ for _ in ()).throw(AssertionError(url)),
    )

    report = update_aggtrades(
        "SOL",
        start_date="2026-01-02",
        end_date="2026-01-02",
        context_dir=tmp_path,
    )

    assert report["coverage"]["rows"] == 3
    merged = read_aggtrade_table(
        tmp_path / "SOLUSDT_aggtrades_1h.parquet",
        symbol="SOL",
    )
    assert len(merged) == 3
    assert merged["timestamp"].max() == canonical_tail["timestamp"].iloc[0]
