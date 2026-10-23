"""Money-path audit (2026-10-19): the decision code behind the paper / live books must be causal and its accounting consistent.

- K2C4 input arrays (tools/k2c4_features.arrays) and decisions do not change for times <= T when every raw input is cut at T.
- CROWD_MA200 weights (crowd_variants BASE), z / known helpers and TREND_LONG weights do not change when the frame is cut.
- crowd_economics.coin_book charges price, funding and turnover exactly as specified on a synthetic series.
- k2c4_reeval.daily_mtm adds up to F x the sum of trade nets.
Snapshot-backed tests skip when the research snapshot is not on disk.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SNAP = ROOT / "data/snapshots/refresh_20261014"
needs_snap = pytest.mark.skipif(not (SNAP / "historical/BTCUSDT_1h.parquet").exists(), reason="research snapshot not present")
KEYS = ("close", "tsmom", "ret_72h_z", "oi_72h_z", "funding_z", "taker_buy_4h", "cb_premium_z", "r72_z", "pcvd72_z", "oi72_z", "p4h", "p4l", "low24", "high24", "fund_hourly")


def _same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | (np.abs(a - b) <= 1e-9 * np.maximum(1.0, np.abs(a)))))


def _raw(s):
    import combo_context_study as cc
    return dict(perp=pd.read_parquet(cc.SNAP / f"historical/{s}USDT_1h.parquet"), spot=pd.read_parquet(cc.SNAP / f"spot_historical/{s}USDT_1h.parquet"),
                cb=pd.read_parquet(cc.NEW / f"coinbase/{s}-USD_1h.parquet"), usdt=pd.read_parquet(cc.USDT_USD / "coinbase/USDT-USD_1h.parquet"),
                oi=pd.read_parquet(cc.SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet"), funding=pd.read_parquet(cc.SNAP / f"futures_context/{s}USDT_funding.parquet"))


def _cut(raw, T):
    """Keep only what is known at T: klines / candles opened <= T - 1h (closed by T), OI snapshots and funding settled <= T."""
    out = {}
    for k, d in raw.items():
        t = pd.to_datetime(d["timestamp"], utc=True)
        lim = T - pd.Timedelta(hours=1) if k in ("perp", "spot", "cb", "usdt") else T
        out[k] = d[t <= lim].reset_index(drop=True)
    return out


@needs_snap
@pytest.mark.parametrize("sym", ["BTC", "SOL"])
def test_k2c4_arrays_and_decisions_are_causal(sym):
    import k2c4_core as core
    import k2c4_features as kf
    raw = _raw(sym)
    grid = pd.date_range("2024-09-01 01:00", "2025-06-01 00:00", freq="h", tz="UTC")
    full = kf.arrays(*(raw[k] for k in ("perp", "spot", "cb", "usdt", "oi", "funding")), grid)
    dec_full = core.decisions(full, full["_index"], sym)
    for T in (pd.Timestamp("2025-01-15 07:00", tz="UTC"), pd.Timestamp("2025-04-02 13:00", tz="UTC"), pd.Timestamp("2025-05-31 23:00", tz="UTC")):
        g = grid[grid <= T]
        part = kf.arrays(*(_cut(raw, T)[k] for k in ("perp", "spot", "cb", "usdt", "oi", "funding")), g)
        n = len(g)
        for k in KEYS:
            assert _same(part[k], np.asarray(full[k])[:n]), f"{sym} {k} changes when inputs are cut at {T}"
        d_part = [(d["playbook"], d["j"], d["side"]) for d in core.decisions(part, part["_index"], sym)]
        d_full = [(d["playbook"], d["j"], d["side"]) for d in dec_full if d["j"] < n]
        assert d_part == d_full, f"{sym} decisions change when inputs are cut at {T}"


@needs_snap
def test_crowd_weights_and_trend_are_causal():
    import crowd_context_all as ca
    import crowd_variants as cv
    grid = pd.date_range("2023-01-01 01:00", "2025-06-01 00:00", freq="h", tz="UTC")
    f = ca.ctx_frame("ETH", grid)
    base = cv.variants()["BASE"]
    w_full = base(f)
    days = grid[grid.hour == 0]
    c = f["close"].reindex(days)
    vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
    tw_full = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0))
    for cut in (5000, 13000, len(grid) - 7):
        fc = f.iloc[:cut]
        assert _same(base(fc), w_full[:cut]), f"CROWD weights change when the frame is cut at {cut}"
        dc = days[days <= fc.index[-1]]
        cc_ = fc["close"].reindex(dc)
        vc = cc_.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        tw = (fc["tsmom"].reindex(dc).clip(lower=0) * (0.20 / vc).clip(upper=2.0))
        assert _same(tw, tw_full.reindex(dc)), "TREND_LONG weights change when the frame is cut"


def test_z_and_known_helpers_are_causal():
    import combo_context_study as cc
    rng = np.random.default_rng(0)
    grid = pd.date_range("2024-01-01", periods=4000, freq="h", tz="UTC")
    x = pd.Series(rng.normal(size=len(grid)).cumsum(), index=grid)
    z = cc.z(x)
    assert _same(cc.z(x.iloc[:2500]), z.iloc[:2500])
    snaps = pd.Series(rng.normal(size=900), index=grid[::4][:900] + pd.Timedelta(minutes=7))
    k_full = cc.known(snaps, grid)
    k_cut = cc.known(snaps[snaps.index <= grid[1500]], grid[:1501])
    assert _same(k_cut, k_full.iloc[:1501])
    # a value stamped after the grid point must not be visible at that grid point
    assert np.isnan(cc.known(pd.Series([1.0], index=[grid[10] + pd.Timedelta(minutes=1)]), grid).iloc[10])


def test_coin_book_accounting_on_a_synthetic_series():
    import crowd_economics as ce
    grid = pd.date_range("2025-01-01 01:00", periods=24 * 4, freq="h", tz="UTC")
    close = pd.Series(100.0, index=grid)
    close.iloc[30:] = 110.0                       # +10 % during day 2 (bar ending 2025-01-02 07:00)
    fund = pd.Series(0.0, index=grid)
    fund[grid.hour == 8] = 0.0001
    f = pd.DataFrame(dict(close=close, fund_hourly=fund))
    days = grid[grid.hour == 0]
    w = pd.Series(1.0, index=days)                 # long 1.0 from the first 00:00 decision
    n, _, dlt = ce.coin_book(f, w, pd.Series(1.0, index=days), "taker")
    price = 0.10                                  # one +10 % move held long
    funding = float(fund[grid > days[0]].sum())   # long pays every settlement while held
    cost = ce.TAKER                               # one entry, never exited inside the window
    assert abs(float(n.sum()) - (price - funding - cost)) < 1e-12
    assert float(dlt.abs().sum()) == 1.0


@needs_snap
def test_k2c4_daily_mtm_adds_up_to_trade_nets():
    import crowd_stack_robust as sr
    import k2c4_core as core
    import k2c4_reeval as kr
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr = [t for t in core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)[0] if t["status"] != "PENDING"]
    assert len(tr) > 50
    m = kr.daily_mtm(tr, data)
    # daily MTM compounds nothing: its sum equals F x sum of the trade nets (net already includes cost and funding)
    assert abs(float(m.sum()) - kr.F * sum(t["net"] for t in tr)) < 1e-6


@needs_snap
def test_money_flow_features_use_inputs_only_after_they_are_known():
    """2026-10-23 audit U1 (IN_LONG candidate): every raw input of money_flow.features is cut at its own known time for T (klines opened
    <= T - 1h, 5m metrics created <= T - 5 min, stablecoin day <= T - 25h); the features at times <= T must not change."""
    from types import SimpleNamespace
    import crowd_context_all as ca
    import money_flow as mf
    grid = pd.date_range("2023-01-01 01:00", "2024-09-01 00:00", freq="h", tz="UTC")
    lab = SimpleNamespace(grid=grid, fr={"SOL": ca.ctx_frame("SOL", grid)})
    full = mf.features("SOL", lab)
    orig = mf.pd.read_parquet
    try:
        for T in list(grid[9000:9024]) + [grid[13000]]:  # every hour of the day: day-boundary lookahead shows only at some hours
            def cut(path, *a, **k):
                d = orig(path, *a, **k)
                p = str(path)
                if "metrics_5m" in p:
                    return d[pd.to_datetime(d["create_time"], utc=True) <= T - pd.Timedelta(minutes=5)]
                if "supply_daily" in p:
                    return d[pd.to_datetime(d["timestamp"], utc=True) <= T - pd.Timedelta(hours=25)]
                return d[pd.to_datetime(d["timestamp"], utc=True) <= T - pd.Timedelta(hours=1)]
            mf.pd.read_parquet = cut
            part = mf.features("SOL", lab)
            mf.pd.read_parquet = orig
            m = grid <= T
            for col in ("VR", "OIZ", "TB", "STB", "SP", "BRK", "STAB"):
                assert _same(part.loc[m, col], full.loc[m, col]), f"{col} uses data before it is known (T={T})"
            for rule in ("IN_LONG", "IN_SHORT", "OUT_FLUSH", "SPOT_LED"):
                assert (mf.signal(rule, part)[m] == mf.signal(rule, full)[m]).all(), rule
    finally:
        mf.pd.read_parquet = orig
