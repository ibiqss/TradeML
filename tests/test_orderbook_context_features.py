import numpy as np
import pandas as pd

from analysis.orderbook_context_features import (
    add_liquidation_teacher_labels,
    add_orderbook_context,
)
from data.liquidation_labels import LIQUIDATION_COLUMNS
from data.orderbook_context import BOOKDEPTH_COLUMNS


def _base():
    index = pd.date_range("2026-01-01", periods=120, freq="h")
    return pd.DataFrame({"close": np.linspace(100, 120, len(index))}, index=index)


def _depth(index):
    frame = pd.DataFrame(index=range(len(index)))
    frame["timestamp"] = index
    frame["symbol"] = "SOLUSDT"
    for col in BOOKDEPTH_COLUMNS:
        if col in frame.columns:
            continue
        if col == "book_snapshot_count":
            frame[col] = 120
        elif col == "book_max_gap_seconds":
            frame[col] = 30.0
        elif "imbalance" in col:
            frame[col] = np.linspace(-0.2, 0.2, len(index))
        elif "depletion" in col:
            frame[col] = -0.1
        elif "replenishment" in col:
            frame[col] = 0.2
        elif "withdrawal" in col:
            frame[col] = 0.1
        else:
            frame[col] = 1_000_000.0
    return frame[BOOKDEPTH_COLUMNS]


def test_orderbook_context_exact_join_without_forward_fill(tmp_path):
    base = _base()
    depth = _depth(base.index.delete(30))
    depth.to_parquet(tmp_path / "SOLUSDT_bookdepth_1h.parquet", index=False)
    out = add_orderbook_context(base, "SOL", context_dir=tmp_path)
    assert bool(out.iloc[29]["book_depth_context_ready"])
    assert not bool(out.iloc[30]["book_depth_context_ready"])
    assert pd.isna(out.iloc[30]["book_near_imbalance"])


def test_orderbook_context_timestamp_column_matches_index(tmp_path):
    base = _base()
    _depth(base.index).to_parquet(
        tmp_path / "SOLUSDT_bookdepth_1h.parquet",
        index=False,
    )
    index_out = add_orderbook_context(base, "SOL", context_dir=tmp_path)
    column_out = add_orderbook_context(
        base.reset_index(names="timestamp"),
        "SOL",
        context_dir=tmp_path,
    )
    pd.testing.assert_series_equal(
        index_out["book_near_imbalance"],
        column_out["book_near_imbalance"],
    )


def test_liquidation_teacher_missing_outside_coverage_is_not_zero(tmp_path):
    base = _base()
    labels = pd.DataFrame(
        {
            "timestamp": [base.index[44], base.index[46]],
            "symbol": ["SOLUSD_PERP", "SOLUSD_PERP"],
        }
    )
    for col in LIQUIDATION_COLUMNS:
        if col not in labels.columns:
            labels[col] = 1.0
    labels[LIQUIDATION_COLUMNS].to_parquet(
        tmp_path / "SOLUSD_PERP_liquidations_1h.parquet",
        index=False,
    )
    out = add_liquidation_teacher_labels(base, "SOL", context_dir=tmp_path)
    assert pd.isna(out.iloc[0]["long_liquidation_usd"])
    assert out.iloc[45]["long_liquidation_usd"] == 0.0
    assert bool(out.iloc[45]["liquidation_teacher_available"])
    assert not bool(out.iloc[0]["liquidation_teacher_available"])
