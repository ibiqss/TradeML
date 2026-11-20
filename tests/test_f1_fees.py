import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_fees as ff  # noqa: E402


def test_fee_day_used_only_from_next_day(tmp_path):
    t = pd.date_range("2025-01-01", periods=400, freq="D", tz="UTC")
    v = np.full(400, 100.0) + np.random.default_rng(0).normal(0, 1, 400)
    pd.DataFrame(dict(timestamp=t, transaction_fees_usd=v)).to_parquet(tmp_path / "a.parquet")
    v[-1] = 1e6  # spike on the last data day
    pd.DataFrame(dict(timestamp=t, transaction_fees_usd=v)).to_parquet(tmp_path / "b.parquet")
    days = pd.date_range(t[-200], periods=205, freq="D", tz="UTC")  # percentile needs 120 decision days
    a, b = ff.fee_mult(days, tmp_path / "a.parquet"), ff.fee_mult(days, tmp_path / "b.parquet")
    last = t[-1]
    assert a[:last].equals(b[:last])  # the spike changes nothing up to and including its own day
    assert b[last + pd.Timedelta(days=1)] == 1.5


def test_mult_tiers_and_missing():
    p = pd.Series([0.1, 1 / 3, 0.5, 2 / 3, 0.9, np.nan])
    assert ff.mult(p).tolist() == [0.5, 0.5, 1.0, 1.5, 1.5, 1.0]


def test_shift_is_circular():
    m = pd.Series([0.5, 1.0, 1.5])
    assert ff.shift_mult(m, 1).tolist() == [1.5, 0.5, 1.0]
