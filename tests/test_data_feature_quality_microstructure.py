# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.data_feature_quality_audit import _microstructure_section, Check  # noqa: E402
from data.microstructure import aggregate_aggtrades_1h, aggtrade_output_path, atomic_write_parquet  # noqa: E402


def test_microstructure_section_reports_incremental_information(tmp_path):
    index = pd.date_range("2026-01-01", periods=24, freq="1h")
    features = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 3.0,
            "quote_volume": 301.0,
            "taker_buy_volume": 2.0,
            "num_trades": 2,
            "delta_ratio": (200.0 - 101.0) / 301.0,
        },
        index=index,
    )
    rows = []
    for i, ts in enumerate(index):
        ms = int(ts.timestamp() * 1000)
        qty = 1.0 + (i % 3)
        rows.append(
            {
                "agg_trade_id": i,
                "price": 100.0,
                "quantity": qty,
                "first_trade_id": i,
                "last_trade_id": i,
                "transact_time": ms,
                "is_buyer_maker": bool(i % 2),
            }
        )
    agg = aggregate_aggtrades_1h(pd.DataFrame(rows), symbol="SOL")
    atomic_write_parquet(agg, aggtrade_output_path("SOL", context_dir=tmp_path))
    checks: list[Check] = []

    _joined, report = _microstructure_section(
        "SOL",
        features,
        tmp_path,
        "1h",
        pd.Timestamp("2026-01-01 06:15:00"),
        checks,
    )

    assert report["status"] == "PASS"
    assert "incremental_information" in report
    assert any(check.category == "microstructure" for check in checks)
