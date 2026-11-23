"""Why did XSM fail the robustness tests? Descriptive diagnosis only (no new candidate, no ledger row).

Inputs: analysis/reports/xsm_robust_20261123/raw/grid_daily.parquet (147 structures, daily net, accrual day) and the full-universe
snapshot data/snapshots/binance_um_1d_20261122 (via xsm_full_universe.load_panel).
Questions:
  D1  Is the rebalance-weekday spread (and the 147-structure spread) larger than pure sampling noise would give?
  D2  Do structure rankings persist from one year to the next (if not, picking "the best" is picking noise)?
  D3  When does the family earn: market trend, altcoin dispersion, year?
  D4  Momentum crashes: what happens on rebound days after a falling market?
Usage: py tools/xsm_diagnose.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import binance_alts_study as bas  # noqa: E402
import research_core as rc  # noqa: E402
import xsm_full_universe as xf  # noqa: E402

GRID = ROOT / "analysis/reports/xsm_robust_20261123/raw/grid_daily.parquet"
OUT = ROOT / "analysis/reports/xsm_diag_20261123"
SEED = 20261123


def sharpe_cols(X):
    sd = X.std(ddof=1)
    return (X.mean() / sd * np.sqrt(365)).where(sd > 0)


def block_idx(n, block, rng):
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, k)
    return np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]


def noise_spread(X, reps=2000, block=14, seed=SEED):
    """Observed spread of annualized Sharpes across columns vs the spread under the null 'every column has the same mean'
    (columns demeaned to the common mean, resampled jointly with circular blocks so their correlation is kept)."""
    A = X.to_numpy(float)
    common = A.mean()
    A0 = A - A.mean(axis=0) + common
    rng = np.random.default_rng(seed)
    obs = sharpe_cols(X)
    rng_null, std_null = np.empty(reps), np.empty(reps)
    for i in range(reps):
        S = A0[block_idx(len(A0), block, rng)]
        sh = S.mean(0) / S.std(0, ddof=1) * np.sqrt(365)
        rng_null[i], std_null[i] = sh.max() - sh.min(), sh.std(ddof=1)
    return dict(n=int(A.shape[1]), observed_range=float(obs.max() - obs.min()), observed_std=float(obs.std(ddof=1)),
                null_range_median=float(np.median(rng_null)), null_range_p95=float(np.quantile(rng_null, 0.95)),
                null_std_median=float(np.median(std_null)), null_std_p95=float(np.quantile(std_null, 0.95)),
                p_range=float(np.mean(rng_null >= obs.max() - obs.min())), p_std=float(np.mean(std_null >= obs.std(ddof=1))),
                mean_pairwise_corr=float(np.nanmean(np.corrcoef(A.T)[np.triu_indices(A.shape[1], 1)])))


def rank_persistence(X):
    yrs = sorted(set(X.index.year))
    S = pd.DataFrame({y: sharpe_cols(X[X.index.year == y]) for y in yrs})
    pairs = {f"{a}->{b}": float(S[a].rank().corr(S[b].rank())) for a, b in zip(yrs[:-1], yrs[1:])}
    top = {}
    for a, b in zip(yrs[:-1], yrs[1:]):
        q = S[a] >= S[a].quantile(0.9)
        top[f"{a}->{b}"] = dict(next_year_top_decile=float(S[b][q].mean()), next_year_all=float(S[b].mean()))
    return dict(spearman_next_year=pairs, top_decile_next_year=top, yearly_sharpe_median={str(y): float(S[y].median()) for y in yrs},
                yearly_share_positive={str(y): float((S[y] > 0).mean()) for y in yrs})


def market_context(index):
    panel = xf.load_panel()
    close = panel["close"]
    elig = bas.eligible_mask(close, panel["qvol"])
    r = close.pct_change(fill_method=None)
    held_elig = elig.shift(1).fillna(False).astype(bool)  # coins eligible at the decision (d), return accrues on d+1
    mkt = r.where(held_elig).mean(axis=1)  # equal-weight eligible alt return, accrual day
    r7 = close.pct_change(7, fill_method=None).where(elig)
    disp = r7.std(axis=1)  # cross-sectional dispersion of 7-day returns, known at d
    L = rc.lab()
    b = L.fr["BTC"]["close"]
    btc = b[b.index.hour == 0]
    btc.index = btc.index.floor("D")
    above = (btc > btc.rolling(200, min_periods=150).mean())
    mkt30 = (1 + mkt).rolling(30, min_periods=20).apply(np.prod, raw=True) - 1
    return pd.DataFrame(dict(mkt=mkt, disp_prev=disp.shift(1), btc_above_prev=above.reindex(mkt.index).shift(1),
                             mkt30_prev=mkt30.shift(1))).reindex(index)


def bucket_stats(x, groups):
    out = {}
    for g, s in x.groupby(groups):
        out[str(g)] = dict(days=int(len(s)), mean_bps=float(s.mean() * 1e4), sharpe=float(rc.sharpe(s)), hit=float((s > 0).mean()))
    return out


def main():
    X = pd.read_parquet(GRID)
    X = X.loc[:, X.std() > 0].dropna(how="all").fillna(0.0)
    res = dict(source=str(GRID.relative_to(ROOT)), structures=int(X.shape[1]), days=int(len(X)))
    k4 = [c for c in X.columns if c.startswith("7D_K4_W")]
    sh = sharpe_cols(X)
    res["sharpe_7D_K4_by_weekday"] = {c: round(float(sh[c]), 2) for c in k4}
    res["D1_weekday_7D_K4"] = noise_spread(X[k4])
    res["D1_all_147"] = noise_spread(X, reps=500)
    res["D2_rank_persistence"] = rank_persistence(X)

    E = X.mean(axis=1)  # family average
    ctx = market_context(E.index)
    df = pd.concat([E.rename("E"), ctx], axis=1).dropna(subset=["mkt"])
    res["corr_family_vs_alt_market"] = float(df.E.corr(df.mkt))
    res["D3_btc_trend"] = bucket_stats(df.E, df.btc_above_prev.map({True: "BTC>SMA200", False: "BTC<SMA200"}))
    res["D3_dispersion_tercile"] = bucket_stats(df.E, pd.qcut(df.disp_prev, 3, labels=["low", "mid", "high"]))
    res["D3_year"] = bucket_stats(df.E, df.index.year)
    state = np.where(df.mkt30_prev < -0.15, "after_fall", np.where(df.mkt30_prev > 0.15, "after_rise", "normal"))
    day = np.where(df.mkt > 0.03, "up_day", np.where(df.mkt < -0.03, "down_day", "flat"))
    res["D4_state_x_day"] = bucket_stats(df.E, pd.Series([f"{a}|{b}" for a, b in zip(state, day)], index=df.index))
    worst = df.E.nsmallest(10)
    res["D4_worst_days"] = [dict(day=str(d.date()), family_pct=round(v * 100, 2), alt_mkt_pct=round(float(df.mkt[d]) * 100, 2),
                                 alt_mkt_prev30_pct=round(float(df.mkt30_prev[d]) * 100, 1) if pd.notna(df.mkt30_prev[d]) else None)
                            for d, v in worst.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diag.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(main(), indent=1, default=lambda v: round(float(v), 3)))
