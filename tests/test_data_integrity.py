"""F1 data integrity (2026-10-19 audit): snapshot invariants the production sleeves rely on, and the zero-OI regression."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SNAP = ROOT / "data/snapshots/refresh_20261014"
needs_snap = pytest.mark.skipif(not (SNAP / "historical/BTCUSDT_1h.parquet").exists(), reason="snapshot not present")


@needs_snap
@pytest.mark.parametrize("sym", ["BTC", "ETH", "SOL"])
def test_perp_1h_klines_are_complete_and_consistent(sym):
    import data_integrity_audit as dia
    r = dia.klines(SNAP / f"historical/{sym}USDT_1h.parquet", pd.Timedelta(hours=1))
    assert r["duplicates"] == 0 and r["missing_stamps"] == 0
    assert r["ohlc_inconsistent"] == 0 and r.get("taker_gt_volume", 0) == 0
    assert r["close_le0"] == 0


def test_check_series_counts_gaps_and_runs():
    import data_integrity_audit as dia
    t = pd.Series(pd.date_range("2025-01-01", periods=10, freq="h", tz="UTC")).drop(index=[3, 4])
    r = dia.check_series(t, pd.Timedelta(hours=1), {"v": [1, 1, 1, 2, 0, 3, 3, 3]})
    assert r["gap_count"] == 1 and r["missing_stamps"] == 2 and r["v_le0"] == 1 and r["v_longest_unchanged_run"] == 2


def test_zero_open_interest_is_treated_as_missing_in_k2c4_features():
    """Regression for the 2026-10-19 bug: OI prints of 0 (exchange outages) produced log(x/0) = inf OI z-scores."""
    import k2c4_features as kf
    grid = pd.date_range("2025-01-01 01:00", periods=24 * 120, freq="h", tz="UTC")
    rng = np.random.default_rng(5)
    ts = grid - pd.Timedelta(hours=1)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(grid))))
    perp = pd.DataFrame(dict(timestamp=ts, open=px, high=px * 1.001, low=px * 0.999, close=px, volume=1000.0, taker_buy_volume=500.0))
    spot = perp[["timestamp", "close"]].copy()
    cb = spot.copy()
    usdt = pd.DataFrame(dict(timestamp=ts, close=1.0))
    oi_v = 1e5 * np.exp(np.cumsum(rng.normal(0, 0.002, len(grid))))
    oi_v[2000:2003] = 0.0                                    # outage stored as zero
    oi = pd.DataFrame(dict(timestamp=grid, sum_open_interest=oi_v))
    funding = pd.DataFrame(dict(timestamp=grid[grid.hour % 8 == 0], funding_rate=0.0001))
    a = kf.arrays(perp, spot, cb, usdt, oi, funding, grid)
    for k in ("oi_72h_z", "oi72_z"):
        assert not np.isinf(np.asarray(a[k], float)).any(), k
