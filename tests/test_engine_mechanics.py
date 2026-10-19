"""F2 research engines (2026-10-19 audit): K2C4 execution mechanics on synthetic bars, and research_core vs the legacy CROWD engine."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
needs_snap = pytest.mark.skipif(not (ROOT / "data/snapshots/refresh_20261014/historical/BTCUSDT_1h.parquet").exists(), reason="snapshot not present")


def _arrays(close, high=None, low=None, open_=None, low24=None, high24=None):
    n = len(close)
    idx = pd.date_range("2025-01-01 01:00", periods=n, freq="h", tz="UTC")
    c = np.asarray(close, float)
    return dict(_index=idx, close=c, open=np.asarray(open_ if open_ is not None else c, float), high=np.asarray(high if high is not None else c, float),
                low=np.asarray(low if low is not None else c, float), low24=np.asarray(low24 if low24 is not None else c * 0.95, float),
                high24=np.asarray(high24 if high24 is not None else c * 1.05, float), fund_hourly=np.zeros(n))


def _dec(a, j, side, pb="K2"):
    return (dict(playbook=pb, symbol="BTC", j=j, time=a["_index"][j], side=side), a)


def test_time_exit_long():
    import k2c4_core as core
    a = _arrays(np.linspace(100, 110, 300))
    tr, _ = core.execute([_dec(a, 10, 1.0, "C4")], {"K2": 168, "C4": 72})
    t = tr[0]
    assert t["status"] == "TIME" and t["exit_j"] == 82
    assert abs(t["net"] - (a["close"][82] / a["close"][10] - 1 - core.COST)) < 1e-12


def test_short_stop_fills_at_stop_or_gap_open():
    import k2c4_core as core
    c = np.full(300, 100.0)
    hi = c.copy()
    hi[20] = 106.0                                  # pierces the 105 stop intrabar
    a = _arrays(c, high=hi, high24=np.full(300, 105.0))
    t = core.execute([_dec(a, 10, -1.0)], {"K2": 168, "C4": 72})[0][0]
    assert t["status"] == "STOP" and t["exit_j"] == 20 and t["exit"] == 105.0
    op = c.copy()
    op[20] = 108.0                                  # gap above the stop: filled at the open, not the stop
    hi[20] = 108.0
    a = _arrays(c, high=hi, open_=op, high24=np.full(300, 105.0))
    t = core.execute([_dec(a, 10, -1.0)], {"K2": 168, "C4": 72})[0][0]
    assert t["exit"] == 108.0


def test_one_position_per_coin_and_pending():
    import k2c4_core as core
    a = _arrays(np.full(200, 100.0))
    tr, skipped = core.execute([_dec(a, 10, -1.0), _dec(a, 50, -1.0), _dec(a, 190, -1.0)], {"K2": 168, "C4": 72})
    assert skipped == 1                              # the j=50 decision falls inside the open j=10 trade (168h hold)
    assert tr[-1]["status"] == "PENDING"             # j=190: hold not covered by the data


@needs_snap
def test_research_core_crowd_equals_legacy_engine():
    import crowd_economics as ce
    import research_core as rc
    old = (ce.MAKER, ce.FALLBACK)
    try:
        x = rc.crowd(0.5, "OLD")
        ce.MAKER, ce.FALLBACK = 0.0002, 0.0006
        m = rc.lab().p3(1, 0, 0, 0)                  # legacy M (maker, no multipliers)
        both = pd.concat([x, m], axis=1).dropna()
        assert np.allclose(both.iloc[:, 0], both.iloc[:, 1], atol=1e-12)
    finally:
        ce.MAKER, ce.FALLBACK = old


def test_funding_accrues_to_the_position_open_at_settlement(tmp_path):
    """2026-10-19 audit F2/F3: Binance stamps settlements at HH:00:00.002. PnL series charge it to the bar ending HH:00 (the position open at the
    settlement); feature series keep the known time ceil(HH:00:00.002) = HH+1."""
    import combo_context_study as cc
    import crowd_paper as cp
    import crowd_paper_legs as lg
    settle = pd.Timestamp("2026-10-15 08:00:00.002", tz="UTC")
    grid = pd.date_range("2026-10-15 06:00", periods=5, freq="h", tz="UTC")
    p = tmp_path / "f.parquet"
    pd.DataFrame(dict(timestamp=[settle], funding_rate=[0.001])).to_parquet(p)
    assert cc.funding_hourly(p, grid, accrual=True).idxmax() == pd.Timestamp("2026-10-15 08:00", tz="UTC")
    assert cc.funding_hourly(p, grid).idxmax() == pd.Timestamp("2026-10-15 09:00", tz="UTC")
    T = int(pd.Timestamp("2026-10-15 08:00", tz="UTC").value // 10**6)
    st = dict(ratio={}, kline={T - k * cp.H: 100.0 for k in range(1, 6)}, funding={T + 2: 0.001})
    rows = {r["t"]: r["fund"] for r in cp.frame(st, T + 2 * cp.H)}
    assert rows[T] == 0.001 and rows[T + cp.H] == 0.0
    cp.save_store(tmp_path, "BTC", st)
    _, fund = lg.series(tmp_path, "BTC")
    assert fund == {T: 0.001}


def test_k2c4_stop_exit_skips_the_settlement_at_the_stop_bar_close():
    import k2c4_core as core
    c = np.full(300, 100.0)
    hi = c.copy()
    hi[20] = 106.0
    a = _arrays(c, high=hi, high24=np.full(300, 105.0))
    a["fund_hourly"][15] = 0.001                     # settled while short: received (+0.001)
    a["fund_hourly"][20] = 0.005                     # settles at the close of the stop bar: already flat
    t = core.execute([_dec(a, 10, -1.0)], {"K2": 168, "C4": 72})[0][0]
    assert t["status"] == "STOP"
    assert abs(t["net"] - (-(105.0 / 100.0 - 1) - core.COST + 0.001)) < 1e-12
