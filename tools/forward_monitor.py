"""Forward performance against the backtest: does the live or paper record contradict what research expected?

A short forward record cannot prove a Sharpe (analysis/reports/overfit_20261030: roughly 340 days for Sharpe 1.5). These tests answer the narrower question of whether the record is outside what the backtest allows, and they trigger a review, not a verdict.
Usage: python tools/forward_monitor.py OUT.json --backtest FILE.parquet --column COL --forward lots.json --path legs.F.200.days
       Forward input: a JSON list of {"time", "net_pct"} rows (at --path) or a parquet/CSV with a date index and one net column in fractions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK, DRAWS, CUSUM_K, CUSUM_H = 10, 5000, 0.5, 5.0
LOW_TAIL, DD_TAIL = 0.05, 0.05
MIN_FORWARD = 20


def block_paths(x, n, draws, rng, block=BLOCK):
    """Stationary-block bootstrap paths of length n from the backtest series."""
    v = np.asarray(x, float)
    out, m = np.zeros((draws, n)), len(v)
    for d in range(draws):
        i = rng.integers(m)
        for t in range(n):
            out[d, t] = v[i]
            i = rng.integers(m) if rng.random() < 1 / block else (i + 1) % m
    return out


def max_drawdowns(paths):
    eq = np.c_[np.ones(len(paths)), np.cumprod(1 + paths, axis=1)]
    return (eq / np.maximum.accumulate(eq, axis=1) - 1).min(axis=1)


def cusum_lower(z, k=CUSUM_K):
    """One-sided lower CUSUM of standardised daily results; large values mean a persistent shortfall."""
    s, out = 0.0, []
    for v in z:
        s = max(0.0, s - v - k)
        out.append(s)
    return np.array(out)


def underwater_days(x):
    eq = np.r_[1.0, np.cumprod(1 + np.asarray(x, float))]
    peak, run, best = eq[0], 0, 0
    for v in eq[1:]:
        run = 0 if v >= peak else run + 1
        peak = max(peak, v)
        best = max(best, run)
    return best


def compare(backtest, forward, seed=20261109, draws=DRAWS):
    """Percentile of the forward record inside the backtest distribution and review triggers."""
    b_, f = pd.Series(backtest).dropna().to_numpy(float), pd.Series(forward).dropna().to_numpy(float)
    n = len(f)
    if n < MIN_FORWARD:
        return dict(status="TOO_SHORT", days=n, min_days=MIN_FORWARD)
    paths = block_paths(b_, n, draws, np.random.default_rng(seed))
    tot, sim_tot = float(np.prod(1 + f) - 1), np.prod(1 + paths, axis=1) - 1
    dd, sim_dd = float(max_drawdowns(f[None, :])[0]), max_drawdowns(paths)
    z = (f - b_.mean()) / b_.std()
    cs = cusum_lower(z)
    p_total, p_dd = float(np.mean(sim_tot <= tot)), float(np.mean(sim_dd <= dd))
    worst = float(max_drawdowns(b_[None, :])[0])
    triggers = [name for name, on in (("RETURN_BELOW_BACKTEST", p_total <= LOW_TAIL), ("DRAWDOWN_BEYOND_BACKTEST_RANGE", p_dd <= DD_TAIL), ("CUSUM_ALARM", cs.max() >= CUSUM_H), ("DD_DEEPER_THAN_FULL_BACKTEST", dd < worst), ("UNDERWATER_LONGER_THAN_BACKTEST", underwater_days(f) > underwater_days(b_))) if on]
    return dict(status="REVIEW" if triggers else "CONSISTENT", days=n, forward_total_pct=round(tot * 100, 2), percentile_total=round(p_total, 3), forward_max_dd_pct=round(dd * 100, 2), percentile_dd=round(p_dd, 3), backtest_max_dd_pct=round(worst * 100, 2), cusum_max=round(float(cs.max()), 2), cusum_threshold=CUSUM_H, forward_underwater_days=underwater_days(f), backtest_underwater_days=underwater_days(b_), expected_total_median_pct=round(float(np.median(sim_tot)) * 100, 2), triggers=triggers)


def load_forward(path, key=None):
    p = Path(path)
    if p.suffix == ".json":
        node = json.loads(p.read_text(encoding="utf-8"))
        for k in (key or "").split("."):
            if k:
                node = node[k]
        return pd.Series({x["time"]: x["net_pct"] / 100 for x in node}).sort_index()
    d = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, index_col=0, parse_dates=True)
    return d.iloc[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--backtest", required=True)
    ap.add_argument("--column", required=True)
    ap.add_argument("--forward", required=True)
    ap.add_argument("--path", default="")
    a = ap.parse_args()
    r = compare(pd.read_parquet(a.backtest)[a.column], load_forward(a.forward, a.path))
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
