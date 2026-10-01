# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.microstructure_features import (  # noqa: E402
    add_microstructure_context,
    audit_microstructure_incremental_information,
    build_microstructure_readiness_report,
)
from data.microstructure import aggregate_aggtrades_1h, aggtrade_output_path, atomic_write_parquet  # noqa: E402


def _features(rows: int = 12, *, timestamp_col: bool = False) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="1h")
    df = pd.DataFrame(
        {
            "open": np.full(rows, 100.0),
            "high": np.full(rows, 101.0),
            "low": np.full(rows, 99.0),
            "close": np.full(rows, 100.0),
            "volume": np.full(rows, 3.0),
            "quote_volume": np.full(rows, 301.0),
            "taker_buy_volume": np.full(rows, 2.0),
            "num_trades": np.full(rows, 2),
            "delta_ratio": np.full(rows, (200.0 - 101.0) / 301.0),
        },
        index=index,
    )
    if timestamp_col:
        return df.reset_index(names="timestamp")
    return df


def _write_micro(tmp_path: Path) -> None:
    rows = []
    for i, ts in enumerate(pd.date_range("2026-01-01", periods=12, freq="1h")):
        ms = int(ts.timestamp() * 1000)
        rows.append(
            {
                "agg_trade_id": i * 2,
                "price": 100.0,
                "quantity": 2.0,
                "first_trade_id": i * 2,
                "last_trade_id": i * 2,
                "transact_time": ms,
                "is_buyer_maker": False,
            }
        )
        rows.append(
            {
                "agg_trade_id": i * 2 + 1,
                "price": 101.0,
                "quantity": 1.0,
                "first_trade_id": i * 2 + 1,
                "last_trade_id": i * 2 + 1,
                "transact_time": ms + 1000,
                "is_buyer_maker": True,
            }
        )
    agg = aggregate_aggtrades_1h(pd.DataFrame(rows), symbol="SOL")
    atomic_write_parquet(agg, aggtrade_output_path("SOL", context_dir=tmp_path))


def test_microstructure_join_matches_timestamp_index_and_column(tmp_path):
    _write_micro(tmp_path)

    indexed = add_microstructure_context(_features(), context_dir=tmp_path)
    columned = add_microstructure_context(_features(timestamp_col=True), context_dir=tmp_path)

    assert indexed["micro_agg_trade_count"].tolist() == columned["micro_agg_trade_count"].tolist()
    assert indexed["microstructure_available"].eq(True).all()


def test_microstructure_join_accepts_tz_aware_index(tmp_path):
    _write_micro(tmp_path)
    features = _features()
    features.index = features.index.tz_localize("UTC")

    out = add_microstructure_context(features, context_dir=tmp_path)

    assert out.index.tz is None
    assert out["microstructure_available"].eq(True).all()


def test_microstructure_missing_data_warns_without_breaking(tmp_path):
    out = add_microstructure_context(_features(), context_dir=tmp_path)

    assert out["microstructure_available"].eq(False).all()
    assert out["microstructure_gap_flag"].eq(True).all()
    assert out["microstructure_warning"].iloc[0] == "MISSING_AGGTRADES_1H"


def test_future_microstructure_does_not_join_backwards(tmp_path):
    rows = pd.DataFrame(
        [
            {
                "agg_trade_id": 1,
                "price": 100.0,
                "quantity": 1.0,
                "first_trade_id": 1,
                "last_trade_id": 1,
                "transact_time": int(pd.Timestamp("2026-01-01 02:00:00").timestamp() * 1000),
                "is_buyer_maker": False,
            }
        ]
    )
    agg = aggregate_aggtrades_1h(rows, symbol="SOL")
    atomic_write_parquet(agg, aggtrade_output_path("SOL", context_dir=tmp_path))

    out = add_microstructure_context(_features(rows=2), context_dir=tmp_path)

    assert out["microstructure_available"].eq(False).all()


def test_missing_microstructure_bar_does_not_carry_prior_value(tmp_path):
    rows = pd.DataFrame(
        [
            {
                "agg_trade_id": 1,
                "price": 100.0,
                "quantity": 1.0,
                "first_trade_id": 1,
                "last_trade_id": 1,
                "transact_time": int(pd.Timestamp("2026-01-01 00:00:00").timestamp() * 1000),
                "is_buyer_maker": False,
            }
        ]
    )
    agg = aggregate_aggtrades_1h(rows, symbol="SOL")
    atomic_write_parquet(agg, aggtrade_output_path("SOL", context_dir=tmp_path))

    out = add_microstructure_context(_features(rows=2), context_dir=tmp_path)

    assert out["microstructure_available"].iloc[0] is True or bool(out["microstructure_available"].iloc[0])
    assert out["microstructure_available"].iloc[1] is False or not bool(out["microstructure_available"].iloc[1])
    assert pd.isna(out["micro_agg_trade_count"].iloc[1])


def test_readiness_and_incremental_audit(tmp_path):
    _write_micro(tmp_path)
    out = add_microstructure_context(_features(), context_dir=tmp_path)

    readiness = build_microstructure_readiness_report(out)
    audit = audit_microstructure_incremental_information(out)

    assert readiness["status"] == "PASS"
    assert audit["decision"] in {"MICROSTRUCTURE_ADDS_INFORMATION", "MOSTLY_REDUNDANT"}
    assert audit["correlations"]["volume_vs_agg_volume"] == pytest.approx(1.0)
