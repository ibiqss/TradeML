from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from data.orderbook_context import (
    BOOKDEPTH_COLUMNS,
    aggregate_bookdepth,
    aggregate_bookdepth_zip,
    merge_bookdepth_frames,
    bookdepth_partition_path,
    validate_bookdepth_frame,
)
from data.update_orderbook_context import build_from_partitions


def _rows():
    rows = []
    for timestamp, bid, ask in (
        ("2026-01-01 00:00:00", 100.0, 120.0),
        ("2026-01-01 00:00:30", 60.0, 110.0),
        ("2026-01-01 00:01:00", 130.0, 90.0),
    ):
        for band in (0.2, 1.0, 2.0, 5.0):
            rows.append(
                {
                    "timestamp": timestamp,
                    "percentage": -band,
                    "depth": bid,
                    "notional": bid * band,
                }
            )
            rows.append(
                {
                    "timestamp": timestamp,
                    "percentage": band,
                    "depth": ask,
                    "notional": ask * band,
                }
            )
    return pd.DataFrame(rows)


def _zip_bytes(frame):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("book.csv", frame.to_csv(index=False))
    return buffer.getvalue()


def test_bookdepth_aggregation_preserves_depth_recovery_shape():
    frame = aggregate_bookdepth(_rows(), symbol="SOL")
    assert list(frame.columns) == BOOKDEPTH_COLUMNS
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["book_snapshot_count"] == 3
    assert row["book_bid_notional_0_2_min"] == 12.0
    assert row["book_bid_notional_0_2_last"] == 26.0
    assert row["book_bid_replenishment_0_2"] > 0
    assert row["book_ask_withdrawal_0_2"] > 0
    assert validate_bookdepth_frame(frame) == []


def test_bookdepth_zip_and_merge_are_deterministic():
    first = aggregate_bookdepth_zip(_zip_bytes(_rows()), symbol="SOL")
    second = first.copy()
    merged = merge_bookdepth_frames([first, second], symbol="SOL")
    assert len(merged) == 1
    assert np.isfinite(
        merged.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    ).all()


def test_bookdepth_rejects_missing_required_columns():
    bad = pd.DataFrame({"timestamp": ["2026-01-01"]})
    try:
        aggregate_bookdepth(bad, symbol="SOL")
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("missing bookDepth columns should fail")


def test_incremental_canonical_rebuild_uses_all_local_partitions(tmp_path):
    for stamp in ("2026-08-09", "2026-08-10"):
        rows = _rows().copy()
        rows["timestamp"] = f"{stamp} 00:00:00"
        frame = aggregate_bookdepth(rows, symbol="SOL")
        path = bookdepth_partition_path("SOL", stamp, context_dir=tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    merged = build_from_partitions("SOL", None, context_dir=tmp_path)

    assert list(merged["timestamp"]) == [
        pd.Timestamp("2026-08-09T00:00:00"),
        pd.Timestamp("2026-08-10T00:00:00"),
    ]
