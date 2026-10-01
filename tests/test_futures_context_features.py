# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.futures_context_features import (  # noqa: E402
    add_futures_context,
    build_futures_context_readiness_report,
)
from data.futures_context import (  # noqa: E402
    atomic_write_context,
    context_output_path,
    normalize_funding_response,
    normalize_premium_index_response,
    normalize_price_kline_response,
)


def _features(rows: int = 12, *, timestamp_col: bool = False) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="1h")
    df = pd.DataFrame(
        {
            "open": np.linspace(100, 101, rows),
            "high": np.linspace(101, 102, rows),
            "low": np.linspace(99, 100, rows),
            "close": np.linspace(100, 101, rows),
            "volume": np.full(rows, 1000.0),
        },
        index=index,
    )
    if timestamp_col:
        return df.reset_index(names="timestamp")
    return df


def _write_context(tmp_path: Path) -> None:
    funding = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0001",
                "fundingTime": int(pd.Timestamp("2026-01-01 00:00:00").timestamp() * 1000),
                "markPrice": "100.0",
            },
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0008",
                "fundingTime": int(pd.Timestamp("2026-01-01 08:00:00").timestamp() * 1000),
                "markPrice": "101.0",
            },
        ]
    )
    atomic_write_context(funding, tmp_path / "SOLUSDT_funding.parquet")


def _write_pressure_context(tmp_path: Path, rows: int = 12) -> None:
    premium = normalize_premium_index_response(
        [
            [
                int(pd.Timestamp("2026-01-01").timestamp() * 1000) + i * 60 * 60_000,
                "0.00005",
                "0.00018",
                "-0.00002",
                str(0.00005 + i * 0.00001),
                int(pd.Timestamp("2026-01-01").timestamp() * 1000) + i * 60 * 60_000 + 3_599_999,
                "0",
            ]
            for i in range(rows)
        ],
        symbol="SOL",
    )
    atomic_write_context(premium, context_output_path("SOL", "premium_index", context_dir=tmp_path))
    price_rows = [
        [
            int(pd.Timestamp("2026-01-01").timestamp() * 1000) + i * 60 * 60_000,
            str(100.0 + i),
            str(100.5 + i),
            str(99.5 + i),
            str(100.1 + i),
            "0",
            int(pd.Timestamp("2026-01-01").timestamp() * 1000) + i * 60 * 60_000 + 3_599_999,
            "0",
            1,
            "0",
            "0",
            "0",
        ]
        for i in range(rows)
    ]
    for context in ("mark_price", "index_price"):
        atomic_write_context(
            normalize_price_kline_response(price_rows, symbol="SOL"),
            context_output_path("SOL", context, context_dir=tmp_path),
        )


def test_timestamp_column_and_index_inputs_match(tmp_path):
    _write_context(tmp_path)

    indexed = add_futures_context(_features(), context_dir=tmp_path)
    columned = add_futures_context(_features(timestamp_col=True), context_dir=tmp_path)

    assert indexed["funding_rate"].fillna(0).tolist() == columned["funding_rate"].fillna(0).tolist()
    assert "open_interest" not in indexed.columns


def test_future_funding_does_not_join_backwards(tmp_path):
    future_funding = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0009",
                    "fundingTime": int(pd.Timestamp("2026-01-01 02:00:00").timestamp() * 1000),
                "markPrice": "100.0",
            }
        ]
    )
    atomic_write_context(future_funding, tmp_path / "SOLUSDT_funding.parquet")

    out = add_futures_context(_features(rows=2), context_dir=tmp_path)

    assert out["funding_rate"].isna().all()


def test_perp_pressure_context_joins_causally(tmp_path):
    _write_context(tmp_path)
    _write_pressure_context(tmp_path)

    out = add_futures_context(_features(), context_dir=tmp_path)

    assert "premium_basis_bps" in out.columns
    assert "mark_index_basis_bps" in out.columns
    assert out["premium_basis_bps"].iloc[0] == pytest.approx(0.5)
    assert out["perp_pressure_context_ready"].eq(True).all()


def test_future_premium_does_not_join_backwards(tmp_path):
    future_premium = normalize_premium_index_response(
        [[int(pd.Timestamp("2026-01-01 02:00:00").timestamp() * 1000), "0.0001", "0.0002", "0", "0.0002", 0, "0"]],
        symbol="SOL",
    )
    atomic_write_context(future_premium, context_output_path("SOL", "premium_index", context_dir=tmp_path))

    out = add_futures_context(_features(rows=2), context_dir=tmp_path)

    assert out["premium_index_close"].isna().all()


def test_missing_context_warns_without_breaking():
    out = add_futures_context(_features(), context_dir=Path("does/not/exist"))

    assert "funding_rate" in out.columns
    assert out["futures_context_ready"].eq(False).all()
    assert "MISSING_FUNDING" in out["futures_context_warning"].iloc[0]


def test_old_funding_does_not_carry_forward_forever(tmp_path):
    funding = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0009",
                "fundingTime": int(pd.Timestamp("2025-12-31 00:00:00").timestamp() * 1000),
                "markPrice": "100.0",
            }
        ]
    )
    atomic_write_context(funding, tmp_path / "SOLUSDT_funding.parquet")

    out = add_futures_context(_features(), context_dir=tmp_path, funding_tolerance=pd.Timedelta(hours=9))

    assert out["funding_rate"].isna().all()
    assert out["funding_available"].eq(False).all()
    assert out["futures_context_ready"].eq(False).all()


def test_last_context_change_does_not_change_past_rows(tmp_path):
    _write_context(tmp_path)
    base = add_futures_context(_features(), context_dir=tmp_path)

    changed = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0001",
                "fundingTime": int(pd.Timestamp("2026-01-01 00:00:00").timestamp() * 1000),
                "markPrice": "100.0",
            },
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0008",
                    "fundingTime": int(pd.Timestamp("2026-01-01 08:00:00").timestamp() * 1000),
                "markPrice": "101.0",
            },
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0015",
                    "fundingTime": int(pd.Timestamp("2026-01-01 04:00:00").timestamp() * 1000),
                "markPrice": "103.0",
            },
        ]
    )
    atomic_write_context(changed, tmp_path / "SOLUSDT_funding.parquet")
    after = add_futures_context(_features(), context_dir=tmp_path)

    assert base["funding_rate"].iloc[:4].fillna(0).tolist() == after["funding_rate"].iloc[:4].fillna(0).tolist()


def test_readiness_report_has_expected_shape(tmp_path):
    _write_context(tmp_path)
    _write_pressure_context(tmp_path)
    out = add_futures_context(_features(), context_dir=tmp_path)
    report = build_futures_context_readiness_report(out)

    assert report["status"] == "PASS"
    assert report["missing_features"] == []
