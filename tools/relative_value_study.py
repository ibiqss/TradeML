"""EXPLORATION: market-neutral relative value among BTC/ETH/SOL (not a registered run, not evidence).

Fixed before running (textbook specifications, no search):
1. cross-sectional: each UTC day close rank the 3 coins by their L-day return; long the top, short the
   bottom, equal notional (dollar neutral), held one day. momentum L in (7, 14, 28); reversal L in (1, 3)
   (long the bottom, short the top).
2. pairs: spread = log(A) - beta*log(B), beta = OLS of log prices over the trailing 60 days (past only);
   z = (spread - trailing 60d mean) / trailing 60d std. Enter against the spread when |z| > 2 at a close,
   exit when |z| < 0.5 or after 20 days; legs dollar neutral (1 unit A against beta-hedged B notional 1).
Costs: 10 bps per side on each leg's turnover. Funding ignored (both legs perpetual; the net carry of a
neutral pair is second order but not zero). Evaluation 2022-03-01 .. 2026-10-08; halves reported.

Usage: python tools/relative_value_study.py OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261008"
SYMBOLS = ("BTC", "ETH", "SOL")
DATA_START, EVAL_START, END = "2022-01-01", "2022-03-01", "2026-10-08"
COST = 10.0 / 1e4
PAIRS = (("ETH", "BTC"), ("SOL", "ETH"), ("SOL", "BTC"))


def closes():
    out = {}
    for s in SYMBOLS:
        h = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet")
        h.index = pd.to_datetime(h["timestamp"], utc=True)
        h = h.sort_index()
        h = h[(h.index >= pd.Timestamp(DATA_START, tz="UTC")) & (h.index < pd.Timestamp(END, tz="UTC"))]
        out[s] = h["close"].astype(float).resample("1D").last()
    return pd.DataFrame(out).dropna()


def summary(r):
    r = r[r.index >= pd.Timestamp(EVAL_START, tz="UTC")].fillna(0.0)
    equity = (1 + r).cumprod()
    half = r.index[len(r) // 2]
    sd = r.std(ddof=1)
    return dict(annual_pct=float(r.mean() * 365 * 100), sharpe=float(r.mean() / sd * math.sqrt(365)) if sd > 0 else None,
                t=float(r.mean() / (sd / math.sqrt(len(r)))) if sd > 0 else None,
                max_dd_pct=float((equity / equity.cummax() - 1).min() * 100),
                half1_annual_pct=float(r[r.index < half].mean() * 365 * 100), half2_annual_pct=float(r[r.index >= half].mean() * 365 * 100),
                days_in_market=float((r != 0).mean()))


def cross_sectional(px, lookback, reversal):
    ret = px.pct_change()
    score = px / px.shift(lookback) - 1
    if reversal:
        score = -score
    weights = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    ranks = score.rank(axis=1)
    weights[ranks.eq(3)] = 0.5
    weights[ranks.eq(1)] = -0.5
    weights = weights.where(score.notna().all(axis=1), 0.0, axis=0) if False else weights.where(score.notna(), 0.0)
    held = weights.shift(1)
    gross = (held * ret).sum(axis=1)
    cost = held.diff().abs().sum(axis=1) * COST
    return gross - cost


def pairs(px, a, b):
    la, lb = np.log(px[a]), np.log(px[b])
    ra, rb = px[a].pct_change(), px[b].pct_change()
    beta = la.rolling(60).cov(lb) / lb.rolling(60).var()
    spread = la - beta * lb
    z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
    position = np.zeros(len(px))  # +1: long A / short B (spread too low), -1: short A / long B
    age = 0
    hedge = np.zeros(len(px))
    for i in range(len(px)):
        prev = position[i - 1] if i else 0.0
        current, zi = prev, z.iat[i]
        if prev != 0:
            age += 1
            if (not np.isfinite(zi)) or abs(zi) < 0.5 or age >= 20:
                current = 0.0
        if current == 0 and np.isfinite(zi) and abs(zi) > 2:
            current, age = -np.sign(zi), 0
        position[i] = current
        hedge[i] = beta.iat[i] if np.isfinite(beta.iat[i]) else 0.0
    held = pd.Series(position, index=px.index).shift(1)
    hedge_held = pd.Series(hedge, index=px.index).shift(1)
    # leg notionals: A = held, B = -held * hedge (normalized so gross is 1 + |hedge|)
    scale = 1 + hedge_held.abs()
    wa, wb = held / scale, -held * hedge_held / scale
    gross = wa * ra + wb * rb
    cost = (wa.diff().abs() + wb.diff().abs()) * COST
    return (gross - cost).fillna(0.0), float((np.diff(position) != 0).sum() / 2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    px = closes()
    results = {}
    for L in (7, 14, 28):
        results[f"xs_momentum_{L}d"] = summary(cross_sectional(px, L, reversal=False))
    for L in (1, 3):
        results[f"xs_reversal_{L}d"] = summary(cross_sectional(px, L, reversal=True))
    for a, b in PAIRS:
        series, trades = pairs(px, a, b)
        results[f"pairs_{a}_{b}"] = dict(summary(series), round_trips=trades)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relative_value_study.json").write_text(json.dumps(dict(schema_version="relative_value_study_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        window=dict(evaluation_start=EVAL_START, end_exclusive=END), cost_bps_per_side=COST * 1e4, results=results), indent=1), encoding="utf-8")
    lines = ["| strateji | yıllık % | Sharpe | t | maks. DD % | 1. yarı % | 2. yarı % | piyasada gün |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['annual_pct']:.1f} | {r['sharpe']:.2f} | {r['t']:.2f} | {r['max_dd_pct']:.1f} | "
                     f"{r['half1_annual_pct']:.1f} | {r['half2_annual_pct']:.1f} | {100 * r['days_in_market']:.0f}% |")
    (out / "relative_value_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
