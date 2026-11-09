"""Two-leg (long spot, short perpetual) carry accounting. Pure functions; rules still need a committed plan and research_eval.Ctx.evaluate_series.

Hourly return per unit of notional = spot return - perp return + funding received (short perp receives positive funding).
Capital: spot is paid in full and the perp needs margin, so one unit of equity carries 1 / (1 + 1 / leverage) of notional.
Spot fee default is the standard 0.1 % taker rate and is an assumption, not a measured account fee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPOT_FEE, PERP_FEE, PERP_LEVERAGE = 0.001, 0.0005, 3.0


def notional_per_equity(leverage=PERP_LEVERAGE):
    return 1 / (1 + 1 / leverage)


def carry_hourly(spot, perp, funding_hourly, pos, spot_fee=SPOT_FEE, perp_fee=PERP_FEE, leverage=PERP_LEVERAGE):
    """Net hourly return on equity. pos: target 0..1 decided at each bar close and held for the next bar. Returns (net, gross carry, basis pnl, costs), all on equity."""
    k = notional_per_equity(leverage)
    held = pos.shift(1).fillna(0.0)
    carry = held * funding_hourly * k
    basis = held * (spot.pct_change(fill_method=None).fillna(0.0) - perp.pct_change(fill_method=None).fillna(0.0)) * k
    cost = held.diff().abs().fillna(held.abs()) * (spot_fee + perp_fee) * k
    return carry + basis - cost, carry, basis, cost


def daily(x):
    return x.groupby(x.index.floor("D")).sum()


def position_from_daily(signal, index):
    """Daily 0..1 target decided at 00:00, held until the next decision, on the hourly index."""
    if ((signal < 0) | (signal > 1)).any():
        raise ValueError("carry position must be between 0 and 1")
    return signal.reindex(index).ffill().fillna(0.0)


def turnover_breakeven_days(annual_funding, spot_fee=SPOT_FEE, perp_fee=PERP_FEE):
    """Days of funding needed to pay one full round trip (both legs, entry and exit)."""
    return 2 * (spot_fee + perp_fee) / (annual_funding / 365) if annual_funding > 0 else float(np.inf)


def summary(net, carry, basis, cost, rc):
    d = daily(net)
    return dict(sharpe=round(rc.sharpe(d), 2), total_sum_pct=round(float(net.sum()) * 100, 2), carry_pct=round(float(carry.sum()) * 100, 2), basis_pct=round(float(basis.sum()) * 100, 2), cost_pct=round(float(cost.sum()) * 100, 2), perf=rc.perf(pd.Series(d)))
