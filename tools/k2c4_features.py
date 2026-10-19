"""The K2/C4 input arrays from raw series, identical to research (combo_context_study.coin_frame + playbook_study.arrays + cvd_oi_wf.extras)
for exactly the fields tools/k2c4_core.decisions / execute read. Shared by the parity test and the server paper recorder (pandas only).

Inputs (raw, as stored): perp 1h klines keyed by OPEN time (open, high, low, close, volume, taker_buy_volume); spot 1h closes, Coinbase X-USD and
USDT-USD 1h closes keyed by open time; open interest snapshots (sum_open_interest) keyed by their timestamp; funding (funding_rate) keyed by
funding time. Known-time conventions as in research: klines / candles at open + 1h, OI at its timestamp (stale after 2h), funding at ceil(hour) for
features; fund_hourly (PnL) at floor(hour), the bar the settlement belongs to (2026-10-19 audit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
MAX_AGE = pd.Timedelta(hours=2)
Z_WIN, Z_MIN = 90 * 24, 30 * 24


def known(series, grid, max_age=MAX_AGE):
    s = series[~series.index.duplicated(keep="last")].sort_index()
    union = s.index.union(grid)
    values = s.reindex(union).ffill().reindex(grid)
    seen = pd.Series(s.index, index=s.index).reindex(union).ffill().reindex(grid)
    return values.where(pd.Series(grid, index=grid) - seen <= max_age)


def z(x, win=Z_WIN, minp=Z_MIN):
    return (x - x.rolling(win, min_periods=minp).mean()) / x.rolling(win, min_periods=minp).std()


def _shifted(df, cols):
    d = df.copy()
    d.index = pd.to_datetime(d["timestamp"], utc=True) + HOUR
    return d.sort_index()[cols].astype(float)


def arrays(perp, spot, cb, usdt, oi, funding, grid):
    p = _shifted(perp, ["open", "high", "low", "close", "volume", "taker_buy_volume"]).reindex(grid)
    c = p["close"]
    delta = 2 * p["taker_buy_volume"] - p["volume"]
    fts = pd.to_datetime(funding["timestamp"], utc=True)
    rate = funding["funding_rate"].astype(float).to_numpy()
    fund = pd.Series(rate, index=fts.dt.ceil("h")).groupby(level=0).sum().reindex(grid).fillna(0.0)  # known time (features)
    accrued = pd.Series(rate, index=fts.dt.floor("h")).groupby(level=0).sum().reindex(grid).fillna(0.0)  # PnL: bar the settlement belongs to
    o = pd.Series(oi["sum_open_interest"].astype(float).to_numpy(), index=pd.to_datetime(oi["timestamp"], utc=True)).dropna()
    o = o[o > 0]  # zero prints are exchange outages; log(x / 0) = inf produced spurious K2/C4 setups (2026-10-19 audit)
    oik = known(o, grid)
    sp = known(_shifted(spot, ["close"])["close"], grid)
    cbk = known(_shifted(cb, ["close"])["close"], grid)
    us = known(_shifted(usdt, ["close"])["close"], grid)
    r72 = np.log(c / c.shift(72))
    a = dict(
        open=p["open"].to_numpy(), high=p["high"].to_numpy(), low=p["low"].to_numpy(), close=c.to_numpy(), fund_hourly=accrued.to_numpy(),
        tsmom=(sum(np.sign(c / c.shift(L * 24) - 1) for L in (7, 14, 28, 56)) / 4).to_numpy(),
        ret_72h_z=z(r72).to_numpy(), r72_z=z(r72).to_numpy(),
        oi_72h_z=z(np.log(oik / oik.shift(72))).to_numpy(), oi72_z=z(np.log(oik / oik.shift(72))).to_numpy(),
        funding_z=z(fund.rolling(24).sum()).to_numpy(),
        taker_buy_4h=(p["taker_buy_volume"].rolling(4).sum() / p["volume"].rolling(4).sum()).to_numpy(),
        cb_premium_z=z((cbk / (sp * us) - 1).rolling(24, min_periods=18).mean()).to_numpy(),
        pcvd72_z=z(delta.rolling(72).sum() / p["volume"].rolling(72).sum()).to_numpy(),
        p4h=p["high"].rolling(4).max().shift(1).to_numpy(), p4l=p["low"].rolling(4).min().shift(1).to_numpy(),
        low24=p["low"].rolling(24).min().to_numpy(), high24=p["high"].rolling(24).max().to_numpy())
    a["_index"] = grid
    return a
