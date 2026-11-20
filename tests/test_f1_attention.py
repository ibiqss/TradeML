import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_attention as fa  # noqa: E402


def test_attention_known_two_days_late(tmp_path):
    dates = pd.date_range("2026-01-01", periods=120, freq="D", tz="UTC")
    vals = np.full(120, 100.0)
    vals[-7:] = 1000.0  # surge in the last week
    pd.DataFrame(dict(date=dates, value=vals, known_at=dates + pd.Timedelta(days=2))).to_parquet(tmp_path / "wiki_X.parquet")
    days = pd.date_range("2026-04-20", periods=20, freq="D", tz="UTC")
    a = fa.attention(days, "X", wiki=tmp_path)
    last = dates[-1]
    assert a[last + pd.Timedelta(days=1)] < a[last + pd.Timedelta(days=2)]  # last day only counts once it is known
    assert np.isnan(a.iloc[-1])  # older than 4 days after the data end


def test_top_share_past_only():
    x = pd.Series(list(np.arange(200.0)) + [1000.0, -5.0])
    t = fa.top_share(x, 0.10, mn=180)
    assert not t.iloc[:180].any() and t.iloc[200] and not t.iloc[201]
