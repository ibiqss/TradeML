"""Single research core (2026-10-19 audit). New studies import this instead of re-implementing periods, costs, statistics and sleeves.

Why: 316 tools carried 37 copies of the period dates, ~40 cost constants (5 / 10 / 20 bps per side) and 60 Sharpe-like helpers; bugs fixed in
one copy never reached the others. This module is the one tested place (tests/test_research_core.py, tests/test_money_path_causality.py).

Contents
- Periods: SEL0, HALF, SEL1, END, L3 (selection 2022-03 -> 2025-10, halves split 2024-01, test = last 11 months, last 3 months).
- Costs: real Binance fee profiles (analysis/reports/real_cost_20261018); use_costs(profile) sets the research engines' constants.
- Statistics: sharpe, perf, periods, tstat_clustered, nw_ols, holm.
- Nulls: same_month_random (timing null that keeps coin, month and side).
- Overfitting (2026-10-30, Bailey & Lopez de Prado; cross-checked against pypbo in tests): psr, expected_max, dsr, min_trl, pbo_cscv,
  cpcv_select (skfolio CombinatorialPurgedCV paths of a pick-the-best rule).
- Sleeves: crowd (threshold 0.5 = BASE, 0.75 = F1), trend_long, k2c4 — daily net returns at their natural size, cached per process.
- Portfolio: equal_risk weights, combine, contribution (standalone + correlation + Sharpe change when added to each sleeve and to the portfolio),
  which the 2026-10-19 lesson requires before any idea is rejected (memory: feedback-portfolio-contribution).
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# ------------------------------------------------------------------ periods
SEL0 = pd.Timestamp("2022-03-01", tz="UTC")
HALF = pd.Timestamp("2024-01-01", tz="UTC")
SEL1 = pd.Timestamp("2025-11-01", tz="UTC")
END = pd.Timestamp("2026-10-14", tz="UTC")
L3 = END - pd.Timedelta(days=92)
PERIODS = (("selection", SEL0, SEL1), ("half1", SEL0, HALF), ("half2", HALF, SEL1), ("test", SEL1, END), ("last3m", L3, END))

# ------------------------------------------------------------------ costs
# maker / fallback are per side (crowd_economics limit-order model; fallback = taker fee + half spread, the measured 60-min slippage is
# added on top by the engine); k2c4_round_trip is entry + exit; taker_side is for any other market order.
COST_PROFILES = {
    "OLD": dict(maker=0.0002, fallback=0.0006, k2c4_round_trip=0.002, taker_side=0.0010),
    "REAL_USDT": dict(maker=0.0002, fallback=0.00055, k2c4_round_trip=0.0011, taker_side=0.00055),
    "REAL_USDT_BNB": dict(maker=0.00018, fallback=0.0005, k2c4_round_trip=0.001, taker_side=0.0005),
    "USDC_PROMO_BNB": dict(maker=0.0, fallback=0.00041, k2c4_round_trip=0.00082, taker_side=0.00041),
}
DEFAULT_COSTS = "REAL_USDT_BNB"


def use_costs(profile=DEFAULT_COSTS):
    """Set the cost constants of the research engines (crowd_economics, k2c4_core) and return the profile."""
    import crowd_economics as ce
    import k2c4_core as core
    p = COST_PROFILES[profile]
    ce.MAKER, ce.FALLBACK, core.COST = p["maker"], p["fallback"], p["k2c4_round_trip"]
    return dict(p, name=profile)


# ------------------------------------------------------------------ statistics
def sharpe(x, ann=365):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * math.sqrt(ann)) if len(x) > 20 and x.std() > 0 else float("nan")


def perf(x, ann=365):
    """Simple-return series -> total, Sharpe, max drawdown, Calmar (on compounded equity), worst day, worst month."""
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return dict(days=0)
    eq = (1 + x).cumprod()
    path = np.r_[1.0, eq.to_numpy()]  # the starting capital is the first peak: a loss on day one is a drawdown
    dd = float((path / np.maximum.accumulate(path) - 1).min())
    yrs = len(x) / ann
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 and eq.iloc[-1] > 0 else float("nan")
    out = dict(days=int(len(x)), total_pct=round(float((eq.iloc[-1] - 1) * 100), 2), sharpe=round(sharpe(x, ann), 2), max_dd_pct=round(dd * 100, 2),
               calmar=round(cagr / abs(dd), 2) if dd < 0 and np.isfinite(cagr) else None, worst_day_pct=round(float(x.min() * 100), 2))
    if isinstance(x.index, pd.DatetimeIndex):
        idx = x.index.tz_convert(None) if x.index.tz is not None else x.index
        mon = pd.Series(x.to_numpy(), index=idx).groupby(idx.to_period("M")).apply(lambda r: (1 + r).prod() - 1)
        out["worst_month_pct"] = round(float(mon.min() * 100), 2)
    return out


def periods(x, ann=365):
    x = pd.Series(x)
    return {name: perf(x[(x.index >= a) & (x.index < b)], ann) for name, a, b in PERIODS}


def tstat_clustered(values, times, freq="D"):
    """t of the mean with errors clustered by calendar period (default day): overlapping same-day trades are not independent."""
    v = pd.Series(np.asarray(values, float), index=pd.DatetimeIndex(times))
    n = len(v)
    if n < 3:
        return float("nan")
    e = (v - v.mean()).groupby(v.index.floor(freq)).sum()
    se = math.sqrt(float((e ** 2).sum())) / n
    return float(v.mean() / se) if se > 0 else float("nan")


def nw_ols(y, X, lags):
    """OLS with Newey-West (Bartlett) standard errors. Returns (coefficients incl. intercept, t-values)."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = X * (y - X @ b)[:, None]
    S = u.T @ u
    for L in range(1, lags + 1):
        G = u[L:].T @ u[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = XtX @ S @ XtX
    return b, b / np.sqrt(np.diag(V))


def holm(pvals):
    """Holm step-down adjusted p-values for a dict {name: p}."""
    order = sorted(pvals, key=pvals.get)
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def same_month_random(trades, net_fn, candidates_by_month, reps=300, seed=20261019):
    """Timing null: for each trade draw a random decision index of the same coin, calendar month and side; return the mean nets of `reps` draws.
    trades: iterable of dicts with coin, t (Timestamp), side; net_fn(coin, index, side) -> net or nan; candidates_by_month[coin][Period] -> indices."""
    rng = np.random.default_rng(seed)
    trades = list(trades)
    means = []
    for _ in range(reps):
        vals = []
        for q in trades:
            per = pd.Timestamp(q["t"]).tz_convert(None).to_period("M") if pd.Timestamp(q["t"]).tz is not None else pd.Timestamp(q["t"]).to_period("M")
            cand = candidates_by_month[q["coin"]].get(per)
            if cand is None or len(cand) == 0:
                continue
            v = net_fn(q["coin"], int(rng.choice(cand)), q["side"])
            if np.isfinite(v):
                vals.append(v)
        means.append(float(np.mean(vals)) if vals else float("nan"))
    return np.array(means)


# ------------------------------------------------------------------ sleeves (natural size, daily net returns, cached)
@lru_cache(maxsize=1)
def lab():
    import crowd_stack_robust as sr
    return sr.Lab()


def crowd(threshold=0.75, profile=DEFAULT_COSTS):
    """CROWD_MA200 P3 book (maker model): threshold 0.5 = BASE, 0.75 = F1 (the paper leg F)."""
    return _crowd(threshold, profile).copy()


def crowd_targets(symbol, threshold=0.75):
    """Canonical pre-allocation daily targets, including the warm-up history."""
    context = lab()
    active = context.fr[symbol]["z24"].reindex(context.days).abs() >= threshold
    return context.w[symbol].fillna(0.0).where(active, 0.0)


@lru_cache(maxsize=8)
def _crowd(threshold, profile):
    import crowd_context_all as ca
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    use_costs(profile)
    L = lab()
    parts = []
    for s in ca.REF:
        f = L.fr[s]
        w = crowd_targets(s, threshold)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=L.days), "maker", L.wins.get(s))
        parts.append(s20.win(n, sr.START, sr.END))
    return pd.concat(parts, axis=1).fillna(0).sum(axis=1)


def trend_long(profile=DEFAULT_COSTS):
    return _trend(profile).copy()


@lru_cache(maxsize=4)
def _trend(profile):
    import crowd_context_all as ca
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    use_costs(profile)
    L = lab()
    parts = []
    for s in ca.REF:
        f = L.fr[s]
        c = f["close"].reindex(L.days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        w = (f["tsmom"].reindex(L.days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=L.days), "maker", L.wins.get(s))
        parts.append(s20.win(n, sr.START, sr.END))
    return pd.concat(parts, axis=1).fillna(0).sum(axis=1)


def k2c4(profile=DEFAULT_COSTS):
    """K2C4 daily MTM (F = 0.25 per trade) and the trade list."""
    s, tr = _k2c4(profile)
    return s.copy(), list(tr)


@lru_cache(maxsize=4)
def _k2c4(profile):
    import crowd_stack_robust as sr
    import k2c4_core as core
    import k2c4_reeval as kr
    use_costs(profile)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr = [t for t in core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)[0] if t["status"] != "PENDING"]
    return kr.daily_mtm(tr, data), tuple(tr)


def sleeves(profile=DEFAULT_COSTS):
    """DataFrame of the production sleeves: CROWD_F1, K2C4, TREND_LONG (daily, aligned, zero-filled)."""
    c = crowd(0.75, profile)
    X = pd.DataFrame(dict(CROWD_F1=c, K2C4=k2c4(profile)[0], TREND_LONG=trend_long(profile)))
    return X.reindex(c.index).fillna(0.0)


# ------------------------------------------------------------------ portfolio
def equal_risk(X, mask):
    """Inverse-volatility weights (sum 1) estimated on rows where mask is True."""
    w = {c: 1 / X.loc[mask, c].std() for c in X}
    tot = sum(w.values())
    return {c: v / tot for c, v in w.items()}


def combine(X, cols, mask, scale_to=None):
    w = equal_risk(X[list(cols)], mask)
    P = sum(X[c] * w[c] for c in cols)
    if scale_to is not None:
        P = P * (scale_to[mask].std() / P[mask].std())
    return P


def contribution(candidate, X=None, mask=None, test_mask=None):
    """Standalone periods, correlation with every sleeve, and Sharpe (selection / test) of each sleeve and of the full portfolio with and
    without the candidate added at equal risk. Report this for every idea before rejecting it."""
    if X is None:
        X = sleeves()
    cand = pd.Series(candidate).reindex(X.index).fillna(0.0)
    if mask is None:
        mask = X.index < SEL1
    if test_mask is None:
        test_mask = (X.index >= SEL1) & (X.index < END)
    Y = X.assign(CAND=cand)
    out = dict(standalone=periods(cand), corr={c: round(float(cand[mask].corr(X.loc[mask, c])), 2) for c in X}, add={})
    bases = [(c,) for c in X] + [tuple(X.columns)]
    for base in bases:
        B = combine(Y, base, mask)
        P = combine(Y, base + ("CAND",), mask, scale_to=B)
        out["add"]["+".join(base)] = dict(base=(round(sharpe(B[mask]), 2), round(sharpe(B[test_mask]), 2)),
                                          with_candidate=(round(sharpe(P[mask]), 2), round(sharpe(P[test_mask]), 2)))
    return out


# ------------------------------------------------------------------ overfitting (Bailey & Lopez de Prado), per-observation Sharpe
def _moments(x):
    x = pd.Series(x).dropna()
    return len(x), float(x.mean() / x.std()), float(x.skew()), float(x.kurtosis() + 3)  # kurtosis: non-excess


def psr(x, target=0.0):
    """Probabilistic Sharpe ratio of a daily series against a per-observation target Sharpe."""
    T, sr, sk, ku = _moments(x)
    from scipy.stats import norm
    return float(norm.cdf((sr - target) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + sr ** 2 * (ku - 1) / 4)))


def expected_max(N):
    """E[max] of N iid standard normals (large-N approximation)."""
    from scipy.stats import norm
    return float((1 - np.euler_gamma) * norm.ppf(1 - 1 / N) + np.euler_gamma * norm.ppf(1 - np.exp(-1) / N))


def dsr(x, n_trials, trial_sharpe_std):
    """Deflated Sharpe: PSR against the Sharpe the best of n_trials skill-less trials would show. trial_sharpe_std is per observation."""
    return psr(x, target=trial_sharpe_std * expected_max(n_trials))


def min_trl(sharpe_obs, skew=0.0, kurt=3.0, target=0.0, prob=0.95):
    """Observations needed for P(true Sharpe > target) >= prob given a per-observation Sharpe and return moments."""
    from scipy.stats import norm
    return float(1 + (1 - skew * sharpe_obs + sharpe_obs ** 2 * (kurt - 1) / 4) * (norm.ppf(prob) / (sharpe_obs - target)) ** 2)


def pbo_cscv(M, S=16):
    """Probability of backtest overfitting by combinatorially symmetric cross-validation. M: T x N returns of N candidate configurations.
    Splits rows into S blocks; for every half / half combination picks the best in-sample configuration and records the relative rank of its
    out-of-sample Sharpe. Returns dict(pbo, logits, n_splits)."""
    import itertools
    M = np.asarray(M, float)
    blocks = np.array_split(np.arange(len(M)), S)
    sr = lambda A: A.mean(axis=0) / A.std(axis=0, ddof=1)
    logits = []
    for J in itertools.combinations(range(S), S // 2):
        tr = np.concatenate([blocks[j] for j in J])
        te = np.concatenate([blocks[j] for j in range(S) if j not in J])
        best = int(np.argmax(sr(M[tr])))
        oos = sr(M[te])
        w = (np.sum(oos < oos[best]) + 0.5 * (np.sum(oos == oos[best]) - 1) + 1) / (M.shape[1] + 1)  # relative rank in (0, 1)
        logits.append(math.log(w / (1 - w)))
    logits = np.array(logits)
    return dict(pbo=float(np.mean(logits <= 0)), logits=logits, n_splits=len(logits))


def cpcv_select(M, n_folds=10, n_test_folds=2, purged_size=0, embargo_size=1, ann=365):
    """Combinatorial purged CV of a selection rule (skfolio CombinatorialPurgedCV): in every split the configuration (column of the T x N
    daily-return matrix M) with the best train Sharpe is picked and its returns on the test folds are written into the recombined path the
    fold belongs to. Returns the annual Sharpe of each out-of-sample path and how often each configuration was picked.
    (A fixed strategy without selection has identical paths; CPCV measures the selection, not the strategy.)"""
    from skfolio.model_selection import CombinatorialPurgedCV
    M = np.asarray(M, float)
    cv = CombinatorialPurgedCV(n_folds=n_folds, n_test_folds=n_test_folds, purged_size=purged_size, embargo_size=embargo_size)
    pid = cv.get_path_ids()
    paths = np.full((cv.n_test_paths, len(M)), np.nan)
    picks = np.zeros(M.shape[1], int)
    for s, (train, tests) in enumerate(cv.split(M)):
        tr = M[train]
        best = int(np.argmax(tr.mean(axis=0) / tr.std(axis=0, ddof=1)))
        picks[best] += 1
        for k, t in enumerate(tests):
            paths[pid[s][k], t] = M[t, best]
    sh = np.array([np.nanmean(r) / np.nanstd(r, ddof=1) * math.sqrt(ann) for r in paths])
    return dict(path_sharpes=sh, picks=picks)
