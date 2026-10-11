"""Controls v3 statistics: sequential random-null decision and MTM bootstrap.

Pure, deterministic functions shared by the control executor and the gate
validator (docs/PIPELINE_SPEED_ARCHITECTURE_20261011.md, phase 1):

* ``sequential_decision`` — the v2 random-setup null run in preregistered
  batches; stop PASS/FAIL once a one-sided Clopper-Pearson bound on the
  exceedance rate clears the threshold, else continue to ``max_runs`` where
  the v2 p90 rule decides. Each look uses confidence 1 - (1 - confidence)/K
  for K preregistered looks (Bonferroni), so repeated looks cannot inflate the
  family-wise false-stop rate above 1 - confidence.
* ``bootstrap_risk`` — stationary bootstrap (Politis-Romano) of the baseline
  control's daily MTM wallet returns: p95 max drawdown, p05 terminal equity.
  This is a RISK estimate of the realized return stream, not a price-path
  robustness test (rules are not re-run on synthetic markets).
"""
from __future__ import annotations

import functools
import hashlib
import math

import numpy as np

SCHEMA = "registered_rule_controls_v3"
SOURCE = "research/validation/rule_controls_v3.py"
SEQUENTIAL_METHOD = "clopper_pearson_batch_bonferroni_v2"
BOOTSTRAP_METHOD = "stationary_bootstrap_daily_mtm_v1"


def _log_binom_pmf(i, n, p):
    if p <= 0.0:
        return 0.0 if i == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if i == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p))


def binomial_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    terms = [_log_binom_pmf(i, n, p) for i in range(k + 1)]
    peak = max(terms)
    if peak == -math.inf:
        return 0.0
    return min(1.0, math.exp(peak) * math.fsum(math.exp(t - peak) for t in terms))


def _bisect(function, low, high, iterations=200):
    """Root of a monotone decreasing ``function`` (value - target) on [low, high]."""
    for _ in range(iterations):
        middle = (low + high) / 2
        if function(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


@functools.lru_cache(maxsize=4096)
def clopper_pearson(k, n, confidence):
    """One-sided exact bounds: (lower, upper) each at ``confidence``."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or n < 1 or not 0.5 < confidence < 1:
        raise ValueError("Clopper-Pearson bounds require 0 <= k <= n, n >= 1, 0.5 < confidence < 1")
    alpha = 1 - confidence
    upper = 1.0 if k == n else _bisect(lambda p: binomial_cdf(k, n, p) - alpha, k / n, 1.0)
    # P(X >= k) grows with p: bisect its negation so the helper sees a decreasing function.
    lower = 0.0 if k == 0 else _bisect(lambda p: alpha - (1 - binomial_cdf(k - 1, n, p)), 0.0, k / n)
    return lower, upper


def sequential_settings(*, max_runs=1000, batch_runs=30, threshold=0.10, confidence=0.975):
    if type(max_runs) is not int or type(batch_runs) is not int or not 1 <= batch_runs <= max_runs <= 1000:
        raise ValueError("sequential controls require 1 <= batch_runs <= max_runs <= 1000")
    if threshold != 0.10 or confidence != 0.975:
        raise ValueError("sequential controls are locked to the v2 p90 threshold at 97.5% one-sided confidence")
    return dict(method=SEQUENTIAL_METHOD, max_runs=max_runs, batch_runs=batch_runs, threshold=threshold, confidence=confidence)


def boundaries(settings):
    """Run counts at which the stopping rule is evaluated (batch ends, then max_runs)."""
    points = list(range(settings["batch_runs"], settings["max_runs"], settings["batch_runs"]))
    return points + [settings["max_runs"]]


def look_confidence(settings):
    """Per-look one-sided confidence: the family-wise error is split over all preregistered looks."""
    return 1 - (1 - settings["confidence"]) / len(boundaries(settings))


def decide(baseline_equity, random_equities, settings):
    """Decision after exactly len(random_equities) runs (must be a boundary)."""
    n = len(random_equities)
    if n not in boundaries(settings):
        raise ValueError("sequential decision only at a preregistered batch boundary")
    k = sum(1 for value in random_equities if value >= baseline_equity)
    lower, upper = clopper_pearson(k, n, look_confidence(settings))
    if upper < settings["threshold"]:
        status, reason = "PASS", "exceedance_upper_bound_below_threshold"
    elif lower > settings["threshold"]:
        status, reason = "FAIL", "exceedance_lower_bound_above_threshold"
    elif n == settings["max_runs"]:
        # Same rule as v2 with the full roster: baseline must beat the p90.
        p90 = float(np.quantile(random_equities, .9))
        status, reason = ("PASS" if baseline_equity > p90 else "FAIL"), "max_runs_p90_rule"
    else:
        status, reason = "CONTINUE", "bounds_straddle_threshold"
    return dict(runs=n, exceedances=k, lower=lower, upper=upper, status=status, reason=reason)


def sequential_decision(baseline_equity, random_equities, settings):
    """Replay the rule over run-index order; the roster must end exactly at the first terminal boundary."""
    trace = []
    for point in boundaries(settings):
        if point > len(random_equities):
            break
        step = decide(baseline_equity, random_equities[:point], settings)
        trace.append(step)
        if step["status"] != "CONTINUE":
            if point != len(random_equities):
                raise ValueError("random control roster continued past its sequential stopping point")
            return dict(step, trace=trace)
    raise ValueError("random control roster stopped before a terminal sequential boundary")


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def bootstrap_settings(*, runs=10000, mean_block_days=7):
    if type(runs) is not int or not 1000 <= runs <= 100000 or type(mean_block_days) is not int or not 1 <= mean_block_days <= 60:
        raise ValueError("bootstrap requires 1000..100000 paths and a 1..60 day mean block")
    return dict(method=BOOTSTRAP_METHOD, runs=runs, mean_block_days=mean_block_days)


def bootstrap_risk(daily_returns, initial_equity, settings, seed):
    """Stationary bootstrap paths of the daily wallet returns (wrap-around blocks)."""
    returns = np.asarray(daily_returns, dtype=float)
    if returns.ndim != 1 or len(returns) < 30 or not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("bootstrap requires >= 30 finite daily wallet returns above -100%")
    days, runs = len(returns), settings["runs"]
    rng = np.random.Generator(np.random.PCG64(_seed(seed, settings["method"], days)))
    restart = rng.random((runs, days)) < 1.0 / settings["mean_block_days"]
    restart[:, 0] = True
    starts = rng.integers(0, days, size=(runs, days))
    # Position = start of the current block + days since that block started.
    block_start = np.where(restart, starts, 0)
    block_origin = np.where(restart, np.arange(days), 0)
    np.maximum.accumulate(block_origin, axis=1, out=block_origin)
    chosen = np.take_along_axis(block_start, block_origin, axis=1)
    index = (chosen + (np.arange(days) - block_origin)) % days
    equity = initial_equity * np.cumprod(1 + returns[index], axis=1)
    peaks = np.maximum.accumulate(np.concatenate([np.full((runs, 1), float(initial_equity)), equity], axis=1), axis=1)[:, 1:]
    drawdown = 100 * (peaks - equity) / peaks
    max_dd = drawdown.max(axis=1)
    return dict(method=settings["method"], runs=runs, days=days, mean_block_days=settings["mean_block_days"],
                p95_drawdown_pct=float(np.quantile(max_dd, .95)), p05_terminal_equity_usdt=float(np.quantile(equity[:, -1], .05)),
                median_terminal_equity_usdt=float(np.median(equity[:, -1])))
