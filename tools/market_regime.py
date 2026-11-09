"""Market regime dimensions known at the 00:00 UTC decision (ARCHITECTURE.md §4.5): trend direction and strength, realised and implied volatility, volatility change, correlation, liquidity, stress.

Each dimension is a label per day, from data available at the decision. Percentiles are against the previous 365 days only. Regimes describe conditions; a rule or an allocation may use them only under a committed plan.
Implied volatility: median Deribit BTC trade IV over the 24 h before the decision, strikes within 5 % of the index, 7 to 45 days to expiry.
Usage (build the IV cache once): python tools/market_regime.py build-iv analysis/generated/regime/btc_atm_iv.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import big_move_study as b  # noqa: E402

DERIBIT = ROOT / "data/snapshots/deribit_options_full_20261016/BTC"
IV_CACHE = ROOT / "analysis/generated/regime/btc_atm_iv.parquet"
LOW, HIGH = 1 / 3, 2 / 3
BUCKETS = ("LOW", "MID", "HIGH")
STRESS_HALF_AT = 3


# ------------------------------------------------------------------ measures (pure, daily series known at t)
def efficiency_ratio(c, n=30):
    """|net move| / path length over n days: 1 = straight line, 0 = no net move."""
    return (c - c.shift(n)).abs() / c.diff().abs().rolling(n, min_periods=n).sum()


def mean_pair_corr(rets, n=30):
    """Average pairwise rolling correlation of the columns."""
    cols, out = list(rets.columns), []
    for i, a in enumerate(cols):
        for b_ in cols[i + 1:]:
            out.append(rets[a].rolling(n, min_periods=n).corr(rets[b_]))
    return pd.concat(out, axis=1).mean(axis=1)


def amihud(ret, quote_volume, n=30):
    """Rolling mean of |daily return| per USD traded; higher = thinner market."""
    return (ret.abs() / quote_volume.where(quote_volume > 0)).rolling(n, min_periods=20).mean()


def drawdown(c, n=90):
    return c / c.rolling(n, min_periods=30).max() - 1


def stress_count(ret, n=7, sigma=2.0):
    """Days in the last n with a move of at least sigma times the 30-day std known the day before."""
    s = ret.rolling(30, min_periods=20).std().shift(1)
    return (ret.abs() >= sigma * s).astype(float).where(s.notna()).rolling(n, min_periods=n).sum()


def bucket(p):
    """LOW / MID / HIGH from a trailing percentile; NA while unknown."""
    v = p.to_numpy(float)
    return pd.Series(np.where(~np.isfinite(v), "NA", np.where(v <= LOW, "LOW", np.where(v >= HIGH, "HIGH", "MID"))), index=p.index)


def trend_label(t):
    v = t.to_numpy(float)
    return pd.Series(np.where(~np.isfinite(v), "NA", np.where(v >= 0.5, "UP", np.where(v <= -0.5, "DOWN", "RANGE"))), index=t.index)


def dimensions(btc_close, tsmom, rets, quote_volume, iv=None):
    """Label per day and dimension. rets: daily returns per coin ending at t; quote_volume: 24 h USD volume summed across coins."""
    mkt = rets.mean(axis=1)
    p = b.trailing_pct
    rv7, rv30 = mkt.rolling(7, min_periods=5).std(), mkt.rolling(30, min_periods=20).std()
    D = dict(TREND_DIR=trend_label(tsmom), TREND_STRENGTH=bucket(p(efficiency_ratio(btc_close))), RV=bucket(p(rv30)), VOL_CHANGE=bucket(p(rv7 / rv30)), CORR=bucket(p(mean_pair_corr(rets))),
             ILLIQUIDITY=bucket(p(amihud(mkt, quote_volume))), DRAWDOWN=bucket(p(drawdown(btc_close))), STRESS_7D=bucket(p(stress_count(mkt))))
    if iv is not None:
        iv = iv.reindex(btc_close.index)
        D["IV"] = bucket(p(iv))
        D["IV_MINUS_RV"] = bucket(p(iv / 100 - rv30 * 365 ** 0.5))
    out = pd.DataFrame(D)
    out["STRESS_SCORE"] = (out["RV"].eq("HIGH").astype(int) + out["VOL_CHANGE"].eq("HIGH").astype(int) + out["CORR"].eq("HIGH").astype(int) + out["ILLIQUIDITY"].eq("HIGH").astype(int) + out["DRAWDOWN"].eq("LOW").astype(int))
    return out


def regime_table(x, labels, trade_times=()):
    """Net and trades per bucket of one dimension. x: daily net; labels: bucket per day on x's index."""
    out, t = {}, pd.Series(list(trade_times), dtype="datetime64[ns, UTC]")
    lab = labels.reindex(x.index)
    trades = labels.reindex(pd.DatetimeIndex(t)) if len(t) else pd.Series(dtype=object)
    for c in sorted(v for v in lab.dropna().unique() if v != "NA"):
        m = (lab == c).to_numpy()
        y = x[m]
        out[str(c)] = dict(days=int(m.sum()), sum_pct=round(float(y.sum()) * 100, 2), sharpe=round(float(y.mean() / y.std() * 365 ** 0.5), 2) if m.sum() > 20 and y.std() > 0 else None, trades=int((trades == c).sum()))
    return out


# ------------------------------------------------------------------ IV cache
def expiry_of(name):
    return pd.to_datetime(name.split("-")[1], format="%d%b%y", utc=True) + pd.Timedelta(hours=8)


def strike_of(name):
    return float(name.split("-")[2])


def atm_iv(d, decision, low_dte=7, high_dte=45, band=0.05):
    """Median IV of near-the-money trades of one day file, for the decision at the end of that day."""
    d = d.dropna(subset=["iv", "index_price"])
    if d.empty:
        return np.nan
    names = d["instrument_name"].unique()
    exp, st = {n: expiry_of(n) for n in names}, {n: strike_of(n) for n in names}
    dte = d["instrument_name"].map(exp).sub(decision).dt.total_seconds() / 86400
    mny = (d["instrument_name"].map(st) / d["index_price"] - 1).abs()
    s = d.loc[(dte >= low_dte) & (dte <= high_dte) & (mny <= band), "iv"]
    return float(s.median()) if len(s) else np.nan


def build_iv(out):
    rows = {}
    for p in sorted(DERIBIT.glob("*.parquet")):
        t = pd.Timestamp(p.stem, tz="UTC") + pd.Timedelta(days=1)
        rows[t] = atm_iv(pd.read_parquet(p, columns=["instrument_name", "iv", "index_price"]), t)
    s = pd.Series(rows, name="btc_atm_iv").sort_index()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(out)
    print(len(s), float(s.notna().mean()), s.dropna().describe().round(1).to_dict())


def load_iv():
    return pd.read_parquet(IV_CACHE)["btc_atm_iv"] if IV_CACHE.exists() else None


if __name__ == "__main__":
    if sys.argv[1:2] == ["build-iv"]:
        build_iv(sys.argv[2])
    else:
        raise SystemExit(__doc__)
