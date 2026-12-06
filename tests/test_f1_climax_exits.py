"""Unit tests for tools/f1_climax_exits.py: re-entry math, day-spike reset, ladder fills, and strict causality."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_climax_exits as mod  # noqa: E402


def _make_hourly(prices_oh_hl_c):
    n = len(prices_oh_hl_c)
    idx = pd.date_range("2024-01-01 00:00:00", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame(prices_oh_hl_c, columns=["open", "high", "low", "close"], index=idx)
    fund = pd.Series(0.0, index=idx)
    days = idx[idx.hour == 0]
    return df, fund, days


def test_ep_tp_fills_and_reenters_at_next_00_utc():
    # Day 0: entry 100, hour 1 hits +15% TP (115), then crashes to 105 by day 1 00:00 UTC.
    # Day 1: signal still LONG -> re-enters fresh at 105! Hour 1 rallies to 110.
    rows = [(100, 100, 100, 100)]
    rows.append((100, 118, 100, 112))  # hour 1 fills TP at 115
    rows.extend([(112, 112, 105, 105)] * 23)  # ends day 0 at 105 (while flat!)
    rows.extend([(105, 110, 105, 110)] * 24)  # day 1: re-enters at 105, ends at 110
    df, fund, days = _make_hourly(rows)
    w = pd.Series([1.0, 1.0], index=days[:2])
    net, st = mod.simulate_coin_climax(df, fund, w, dict(kind="EP_TP", tp=0.15), cost_side=0.001)
    assert st["fills"] == 1
    # Day 0: -0.001 entry + 0.15 TP - 0.001 exit = +0.148 (dodged the 115 -> 105 drop!)
    assert np.isclose(net.iloc[0], 0.148, atol=1e-9)
    # Day 1: -0.001 re-entry + (110/105 - 1)
    assert np.isclose(net.iloc[1], (110.0 / 105.0 - 1.0) - 0.001, atol=1e-9)


def test_day_spike_uses_todays_open_not_episode_entry():
    # Day 0: entry 100, drifts slowly to 105 (+5%, below 2.5*0.04=10% day spike).
    # Day 1: opens at 105, spikes intraday to 116 (+10.48% > 10% from 105 -> fills at 115.5!).
    rows = [(100, 100, 100, 100)]
    rows.extend([(100, 105, 100, 105)] * 24)
    rows.append((105, 116, 105, 110))
    rows.extend([(110, 110, 108, 108)] * 23)
    df, fund, days = _make_hourly(rows)
    w = pd.Series([1.0, 1.0], index=days[:2])
    net, st = mod.simulate_coin_climax(df, fund, w, dict(kind="DAY_SPIKE", mult=2.5, lo=0.05, hi=0.30), cost_side=0.0)
    assert st["fills"] == 1
    assert np.isclose(net.iloc[0], 0.05, atol=1e-9)
    assert np.isclose(net.iloc[1], 0.10, atol=1e-9)  # 105 * 1.10 = 115.5


def test_truncation_causality_all_climax_rules():
    rng = np.random.default_rng(19)
    n_h = 80 * 24 + 1
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, n_h)))
    rows = [(p, p * 1.015, p * 0.985, p) for p in px]
    df, fund, days = _make_hourly(rows)
    w = pd.Series(1.0, index=days[:80])
    cut = days[65]
    df_pert = df.copy()
    df_pert.loc[df_pert.index > cut, ["open", "high", "low", "close"]] *= 4.0
    for _, _, rule in mod.RULES:
        s1, _ = mod.simulate_coin_climax(df, fund, w, rule)
        s2, _ = mod.simulate_coin_climax(df_pert, fund, w, rule)
        assert float((s1.iloc[:65] - s2.iloc[:65]).abs().max()) == 0.0
