"""Portfolio-level hypothesis statistics for one funded engine run.

Tests the combined portfolio as ONE preregistered hypothesis (M=1) instead of
each component separately, and reports what the combination is made of:
daily wallet returns, per-component contributions and the correlation of
component daily PnL. A diagnostic, not a gate: the 16 registered checks and
their evidence rules are unchanged.

Returns are realised-cash daily returns on equity (closed trades and funding
booked on their outcome/cash day); open MTM is excluded so every number traces
to the ledger. Unannualised daily statistics are reported alongside
annualised ones (sqrt(365), crypto trades every day).
"""
from __future__ import annotations

import math
from statistics import NormalDist

import pandas as pd

NORMAL = NormalDist()


def _owner(row):
    return row.get("component_id") or "__strategy__"


def daily_component_pnl(trades, *, start, end):
    """Closed net PnL (USDT) per UTC day and component, zero-filled."""
    days = pd.date_range(pd.Timestamp(start).tz_convert("UTC").floor("D"), pd.Timestamp(end).tz_convert("UTC").floor("D"), freq="D")
    owners = sorted({_owner(row) for row in trades}) or ["__strategy__"]
    table = pd.DataFrame(0.0, index=days, columns=owners)
    for row in trades:
        day = pd.Timestamp(row["outcome_available_at"]).tz_convert("UTC").floor("D")
        if day in table.index:
            table.loc[day, _owner(row)] += float(row["net_pnl_usdt"])
    return table


def portfolio_hypothesis(engine, *, initial_equity, start, end, min_days=30):
    trades = engine["trades"]
    pnl = daily_component_pnl(trades, start=start, end=end)
    total = pnl.sum(axis=1)
    equity = initial_equity + total.cumsum().shift(1, fill_value=0.0)
    returns = total / equity
    n = len(returns)
    out = dict(schema_version="portfolio_hypothesis_v1", hypotheses=1, days=n, trades=len(trades),
               components=list(pnl.columns), status="DIAGNOSTIC_NOT_GATE")
    contributions = {owner: float(pnl[owner].sum()) for owner in pnl.columns}
    out["component_net_pnl_usdt"] = contributions
    out["component_trades"] = {owner: sum(1 for row in trades if _owner(row) == owner) for owner in pnl.columns}
    active = pnl.loc[:, (pnl != 0).any()]
    out["component_daily_pnl_correlation"] = (
        {a: {b: (None if pd.isna(v) else float(v)) for b, v in row.items()} for a, row in active.corr().iterrows()}
        if active.shape[1] > 1 else {})
    if n < min_days or returns.std(ddof=1) == 0 or not math.isfinite(returns.std(ddof=1)):
        out.update(status="INSUFFICIENT_DATA", reason=f"needs >= {min_days} days with non-constant returns")
        return out
    mean, sd = float(returns.mean()), float(returns.std(ddof=1))
    sharpe = mean / sd
    centered = returns - mean
    m2 = float((centered ** 2).mean())
    skew = float((centered ** 3).mean()) / m2 ** 1.5
    kurt = float((centered ** 4).mean()) / m2 ** 2
    denominator = 1 - skew * sharpe + (kurt - 1) * sharpe ** 2 / 4
    psr = NORMAL.cdf(sharpe * math.sqrt(n - 1) / math.sqrt(denominator)) if denominator > 0 else None
    t_stat = sharpe * math.sqrt(n)
    out.update(net_pnl_usdt=float(total.sum()), total_return=float(total.sum() / initial_equity),
               daily_mean_return=mean, daily_std_return=sd, daily_sharpe=sharpe,
               annualized_sharpe=sharpe * math.sqrt(365), t_stat=t_stat,
               one_sided_p_value=1 - NORMAL.cdf(t_stat), probabilistic_sharpe=psr,
               skewness=skew, raw_kurtosis=kurt,
               max_drawdown_usdt=float((equity + total - (equity + total).cummax()).min()),
               limitation="Daily realised-cash returns; serial dependence and open MTM are not modelled. "
                          "Diagnostic only: it does not replace the registered walk-forward/MC/independent gates.")
    return out
