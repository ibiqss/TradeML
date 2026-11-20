import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_e2_majors as m  # noqa: E402

IDX = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")


def test_state_agree_conflict_neutral():
    w = pd.Series([1.0, 1.0, -0.5, 0.0, 1.0], index=IDX)  # F1 long = Binance crowd short
    z = pd.Series([-1.0, 1.0, 0.8, -2.0, 0.2], index=IDX)  # HL small accounts short (agree), long (conflict), long (agree with short), F1 flat, weak
    assert m.state(w, z).tolist() == [1, -1, 1, 0, 0]


def test_variants():
    w = pd.Series([1.0, 1.0, -0.5, 0.0, 1.0], index=IDX)
    z = pd.Series([-1.0, 1.0, 0.8, -2.0, np.nan], index=IDX)
    assert m.variant("C1", w, z).tolist() == [1.0, 0.0, -0.5, 0.0, 1.0]
    assert m.variant("C2", w, z).tolist() == [1.5, 0.5, -0.75, 0.0, 1.0]
    c3 = m.variant("C3", w, z)  # episode: day0 |z|>=1 -> long 0.5 ; day1 crowd flips long -> short 0.5 ; day2 0.8 keeps short ; day3 z=-2 flips long ; day4 NaN closes
    assert c3.tolist() == [1.5, 0.5, -1.0, 0.5, 1.0]


def test_hl_z_uses_snapshot_two_days_earlier():
    day = 86_400_000
    rows = []
    for i in range(40):
        for mk in m.COINS:
            sl = 100.0 + (50.0 if i == 39 else 0.0) + (i % 2)
            rows.append(dict(ms=i * day + 300_000, market=mk, sl=sl, ss=50.0))
    z = m.hl_z(pd.DataFrame(rows))
    spike_day = pd.Timestamp(39 * day, unit="ms", tz="UTC")
    assert z["BTC"].idxmax() == spike_day + pd.Timedelta(days=2)
